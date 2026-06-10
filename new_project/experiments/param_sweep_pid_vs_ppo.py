"""
Перебор параметров мышцы / LIF: где PID не держит, а PPO (после обучения) — держит.

Запуск из new_project/:
  python experiments/param_sweep_pid_vs_ppo.py --quick
  python experiments/param_sweep_pid_vs_ppo.py --quick --resume
  python experiments/param_sweep_pid_vs_ppo.py --full   # дольше, больше сетка
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parent
FIG = EXP_DIR / "figures"
for p in (ROOT, EXP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from classic_controllers import DiscretePIDController  # noqa: E402
from checklist_runner_phase3 import eval_classic  # noqa: E402
from environment import DEFAULT_CURRENT_LEVELS, MusclePoleEnvWithData, RewardConfig  # noqa: E402
from run_experiments import rollout_env  # noqa: E402
from train_balance_policy import (  # noqa: E402
    TIGHT_ORIGIN_ANGLE_SCALE,
    TIGHT_ORIGIN_DRIFT_COEF,
    TIGHT_ORIGIN_SURVIVAL_DEG,
    TIGHT_ORIGIN_UPRIGHT_MAX_DEG,
    TIGHT_ORIGIN_VEL_DRIFT_COEF_HIGH,
    TRAIN_PLOT_WINDOW,
    VELOCITY_PENALTY_VERY_STRONG,
    _reset,
    eval_policy,
    save_training_csv,
    train_ppo,
)
from ppo_checkpoint import save_ppo_agent  # noqa: E402

LIF_PRESETS = {
    "default": dict(tau_m=10.0, V_th=-56.0, V_reset=-75.0, g_L=4.0, E_L=-75.0, tref=2.0),
    "fast": dict(tau_m=5.0, V_th=-56.0, V_reset=-75.0, g_L=4.0, E_L=-75.0, tref=1.0),
    "slow": dict(tau_m=20.0, V_th=-56.0, V_reset=-75.0, g_L=4.0, E_L=-75.0, tref=4.0),
    "high_Vth": dict(tau_m=10.0, V_th=-50.0, V_reset=-75.0, g_L=4.0, E_L=-75.0, tref=2.0),
    "low_Vth": dict(tau_m=10.0, V_th=-62.0, V_reset=-75.0, g_L=4.0, E_L=-75.0, tref=2.0),
    "leaky_fast": dict(tau_m=5.0, V_th=-50.0, V_reset=-75.0, g_L=6.0, E_L=-75.0, tref=1.0),
}

# N=100 в конце: при слабой мышце и PID, и PPO падают — неинформативно для «PPO wins».
QUICK_GRID = dict(
    muscle_parameter_set=["set1", "set2", "set3"],
    muscle_N=[10_000, 1000, 100, 50_000],
    muscle_w=[25.5, 10.0, 50.0, 2.0, 0.5],
    lif_preset=["default", "fast", "slow", "high_Vth", "low_Vth", "leaky_fast"],
)

FULL_GRID = dict(
    muscle_parameter_set=["set1", "set2", "set3"],
    muscle_N=[100, 500, 1000, 5000, 10_000, 50_000],
    muscle_w=[0.5, 1.0, 2.0, 5.0, 10.0, 25.5, 50.0],
    lif_preset=list(LIF_PRESETS.keys()),
)


def _cfg_id(cfg: dict) -> str:
    raw = json.dumps(cfg, sort_keys=True, ensure_ascii=False)
    return hashlib.md5(raw.encode()).hexdigest()[:10]


def _iter_configs(grid: dict):
    keys = list(grid.keys())
    for vals in itertools.product(*(grid[k] for k in keys)):
        cfg = dict(zip(keys, vals))
        cfg["lif_params"] = LIF_PRESETS[str(cfg["lif_preset"])]
        yield cfg


def _reward_config(mode: str) -> RewardConfig:
    if mode == "phase3":
        return RewardConfig(
            angle_scale=1.8,
            velocity_penalty_coef=0.0008,
            effort_penalty_coef=0.0004,
            survival_bonus=0.12,
            survival_deg=6.0,
            upright_bonus_per_step=0.015,
            termination_penalty=-2.0,
        )
    # balance: tight origin + сильный штраф по скорости (как train_balance_policy)
    return RewardConfig(
        angle_scale=TIGHT_ORIGIN_ANGLE_SCALE,
        velocity_penalty_coef=VELOCITY_PENALTY_VERY_STRONG,
        effort_penalty_coef=0.0004,
        survival_bonus=0.12,
        survival_deg=TIGHT_ORIGIN_SURVIVAL_DEG,
        upright_bonus_per_step=0.015,
        termination_penalty=-2.0,
        center_on_reset=True,
        origin_drift_penalty_coef=TIGHT_ORIGIN_DRIFT_COEF,
        origin_velocity_drift_coef=TIGHT_ORIGIN_VEL_DRIFT_COEF_HIGH,
        upright_bonus_max_deg=TIGHT_ORIGIN_UPRIGHT_MAX_DEG,
    )


def _make_env(
    cfg: dict,
    theta_deg: float,
    *,
    include_neuron_state: bool = False,
    reward_mode: str = "balance",
) -> MusclePoleEnvWithData:
    reward = _reward_config(reward_mode)
    return MusclePoleEnvWithData(
        render_mode=None,
        include_muscle_state=True,
        include_muscle_internal=False,
        include_neuron_state=include_neuron_state,
        current_levels=DEFAULT_CURRENT_LEVELS,
        action_layout="alternate",
        muscle_parameter_set=str(cfg["muscle_parameter_set"]),
        muscle_N=int(cfg["muscle_N"]),
        muscle_w=float(cfg["muscle_w"]),
        lif_params=dict(cfg["lif_params"]),
        theta_threshold_deg=float(theta_deg),
        reward_config=reward,
    )


def _rollout_quality(env, controller, seed: int, max_steps: int) -> dict:
    roll = rollout_env(controller, env, max_steps=max_steps, seed=seed)
    th = np.degrees(roll["theta"])
    wd = np.degrees(roll["theta_dot"])
    return {
        "length": int(roll["length"]),
        "theta_std_deg": float(np.std(th)),
        "max_abs_theta_deg": float(np.max(np.abs(th))),
        "max_abs_theta_dot_deg_s": float(np.max(np.abs(wd))),
    }


def _eval_pid_only(
    cfg: dict,
    *,
    theta_deg: float,
    eval_seeds: list[int],
    eval_max_steps: int,
    include_neuron_state: bool = False,
    reward_mode: str = "balance",
) -> dict:
    env = _make_env(
        cfg, theta_deg, include_neuron_state=include_neuron_state, reward_mode=reward_mode
    )
    pid = DiscretePIDController()
    pid_m = eval_classic(env, pid, eval_seeds, max_steps=eval_max_steps)
    per_seed = [_rollout_quality(env, pid, sd, eval_max_steps) for sd in eval_seeds]
    pid_m["quality_per_seed"] = per_seed
    pid_m["mean_max_abs_theta_deg"] = float(np.mean([q["max_abs_theta_deg"] for q in per_seed]))
    env.close()
    return pid_m


def _run_one(
    cfg: dict,
    *,
    theta_deg: float,
    train_steps: int,
    train_max_ep: int,
    eval_seeds: list[int],
    eval_max_steps: int,
    pid_fail_thr: int,
    ppo_win_thr: int,
    ppo_margin: int,
    out_dir: Path,
    skip_pid: bool = False,
    pid_metrics: dict | None = None,
    include_neuron_state: bool = False,
    reward_mode: str = "balance",
) -> dict:
    cid = _cfg_id(cfg)
    row = {
        "config_id": cid,
        "muscle_parameter_set": cfg["muscle_parameter_set"],
        "muscle_N": int(cfg["muscle_N"]),
        "muscle_w": float(cfg["muscle_w"]),
        "lif_preset": cfg["lif_preset"],
        "lif_params": cfg["lif_params"],
        "theta_threshold_deg": float(theta_deg),
    }

    if pid_metrics is not None:
        pid_m = pid_metrics
    elif skip_pid:
        pid_m = {"mean_len": float("nan"), "std_len": 0.0, "lengths_per_seed": []}
    else:
        pid_m = _eval_pid_only(
            cfg,
            theta_deg=theta_deg,
            eval_seeds=eval_seeds,
            eval_max_steps=eval_max_steps,
            include_neuron_state=include_neuron_state,
            reward_mode=reward_mode,
        )
    row["pid"] = pid_m
    row["include_neuron_state"] = bool(include_neuron_state)
    row["reward_mode"] = reward_mode

    env = _make_env(
        cfg, theta_deg, include_neuron_state=include_neuron_state, reward_mode=reward_mode
    )
    agent, history = train_ppo(env, steps=train_steps, train_seed=0, max_episode_steps=train_max_ep)
    run_path = out_dir / cid
    (run_path / "models").mkdir(parents=True, exist_ok=True)
    save_ppo_agent(agent, run_path / "models" / "ppo_balance.pt")
    csv_tmp = save_training_csv(history, f"training_{cid}", window=TRAIN_PLOT_WINDOW)
    hist_dst = run_path / "training_history.csv"
    if csv_tmp.is_file():
        hist_dst.write_bytes(csv_tmp.read_bytes())
  # history summary
    row["train_n_episodes"] = int(history.get("n_episodes", 0))
    row["train_last20_mean_len"] = float(np.mean(history["ep_len"][-20:])) if history["ep_len"] else 0.0

    ppo_m = eval_policy(env, agent, eval_seeds, max_steps=eval_max_steps)
    ppo_q = []
    agent.network.eval()
    for sd in eval_seeds:
        obs = _reset(env, sd)
        thetas, wds = [], []
        for _ in range(eval_max_steps):
            with torch.no_grad():
                ns = agent.normalize_state(obs)
                st = torch.FloatTensor(ns).unsqueeze(0)
                probs, _ = agent.network(st)
                a = int(torch.argmax(probs).item())
            obs, _, term, trunc, _ = env.step(a)
            thetas.append(float(env.state[0]))
            wds.append(float(env.state[1]))
            if term or trunc:
                break
        th = np.degrees(np.array(thetas))
        wd = np.degrees(np.array(wds))
        ppo_q.append(
            {
                "length": len(thetas),
                "theta_std_deg": float(np.std(th)),
                "max_abs_theta_deg": float(np.max(np.abs(th))),
                "max_abs_theta_dot_deg_s": float(np.max(np.abs(wd))),
            }
        )
    ppo_m["quality_per_seed"] = ppo_q
    ppo_m["mean_max_abs_theta_deg"] = float(np.mean([q["max_abs_theta_deg"] for q in ppo_q]))
    env.close()
    row["ppo"] = ppo_m

    pid_len = float(pid_m["mean_len"])
    ppo_len = float(ppo_m["mean_len"])
    row["pid_fail"] = bool(pid_len < pid_fail_thr)
    row["ppo_ok"] = bool(ppo_len >= ppo_win_thr)
    row["ppo_beats_pid"] = bool(ppo_len >= pid_len + ppo_margin)
    row["ppo_wins"] = bool(row["pid_fail"] and row["ppo_ok"] and row["ppo_beats_pid"])
    return row


def _plot_summary(rows: list[dict], out_png: Path) -> None:
    wins = [r for r in rows if r.get("ppo_wins")]
    if not wins:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "Нет конфигов с pid_fail & ppo_ok", ha="center", va="center")
        ax.axis("off")
        fig.savefig(out_png, dpi=150)
        plt.close(fig)
        return

    labels = [
        f"{r['muscle_parameter_set']}\nN={r['muscle_N']} w={r['muscle_w']}\n{r['lif_preset']}"
        for r in wins
    ]
    pid_lens = [r["pid"]["mean_len"] for r in wins]
    ppo_lens = [r["ppo"]["mean_len"] for r in wins]
    x = np.arange(len(wins))
    w = 0.35
    fig, ax = plt.subplots(figsize=(max(10, len(wins) * 0.55), 5))
    ax.bar(x - w / 2, pid_lens, w, label="PID", color="#4a90d9")
    ax.bar(x + w / 2, ppo_lens, w, label="PPO", color="#2ca02c")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=55, ha="right", fontsize=7)
    ax.set_ylabel("mean_len eval")
    ax.set_title("PID не справился, PPO справился")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="меньшая сетка, 25k train")
    ap.add_argument("--full", action="store_true", help="полная сетка, 50k train")
    ap.add_argument(
        "--pid-screen-only",
        action="store_true",
        help="только оценка PID по сетке (быстро), без PPO",
    )
    ap.add_argument(
        "--ppo-on-pid-fail-only",
        action="store_true",
        help="обучать PPO только если PID mean_len < pid-fail-below",
    )
    ap.add_argument(
        "--ppo-margin",
        type=int,
        default=200,
        help="ppo_wins требует PPO mean_len >= PID + margin",
    )
    ap.add_argument("--theta-deg", type=float, default=24.0)
    ap.add_argument(
        "--reward-mode",
        choices=("balance", "phase3"),
        default="balance",
        help="balance=tight origin; phase3=мягче, как §8",
    )
    ap.add_argument("--train-steps", type=int, default=None)
    ap.add_argument("--eval-seeds", type=int, default=8)
    ap.add_argument("--eval-max-steps", type=int, default=2000)
    ap.add_argument("--pid-fail-below", type=int, default=300, help="PID mean_len < → fail")
    ap.add_argument("--ppo-win-above", type=int, default=1500, help="PPO mean_len >= → ok")
    ap.add_argument("--resume", action="store_true", help="продолжить последний или --resume-dir")
    ap.add_argument("--resume-dir", type=Path, default=None)
    ap.add_argument("--max-configs", type=int, default=0, help="0 = все")
    ap.add_argument("--filter-w", type=float, nargs="*", default=None, help="только эти muscle_w")
    ap.add_argument("--filter-n", type=int, nargs="*", default=None, help="только эти muscle_N")
    ap.add_argument("--filter-set", type=str, nargs="*", default=None, help="только set1/set2/...")
    ap.add_argument("--filter-lif", type=str, nargs="*", default=None, help="только эти lif_preset")
    ap.add_argument(
        "--include-neuron-state",
        action="store_true",
        help="добавить состояние LIF в наблюдение PPO",
    )
    args = ap.parse_args()

    grid = FULL_GRID if args.full else QUICK_GRID
    train_steps = int(args.train_steps or (50_000 if args.full else 25_000))
    eval_seeds = list(range(int(args.eval_seeds)))

    if args.resume_dir is not None:
        out_dir = Path(args.resume_dir)
    elif args.resume:
        cands = sorted((EXP_DIR / "runs").glob("param_sweep_pid_ppo_*"), key=lambda p: p.stat().st_mtime)
        out_dir = cands[-1] if cands else EXP_DIR / "runs" / f"param_sweep_pid_ppo_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    else:
        out_dir = EXP_DIR / "runs" / f"param_sweep_pid_ppo_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "sweep_results.json"

    done_ids: set[str] = set()
    rows: list[dict] = []
    if results_path.is_file():
        prev = json.loads(results_path.read_text(encoding="utf-8"))
        rows = list(prev.get("rows", []))
        done_ids = {r["config_id"] for r in rows if "error" not in r or not r.get("error")}

    configs = list(_iter_configs(grid))
    if args.filter_w:
        configs = [c for c in configs if float(c["muscle_w"]) in args.filter_w]
    if args.filter_n:
        configs = [c for c in configs if int(c["muscle_N"]) in args.filter_n]
    if args.filter_set:
        allowed = {str(s) for s in args.filter_set}
        configs = [c for c in configs if str(c["muscle_parameter_set"]) in allowed]
    if args.filter_lif:
        allowed_l = {str(s) for s in args.filter_lif}
        configs = [c for c in configs if str(c["lif_preset"]) in allowed_l]
    if args.max_configs > 0:
        configs = configs[: int(args.max_configs)]

    print(
        f"Сетка: {len(configs)} конфигов, train_steps={train_steps}, "
        f"theta={args.theta_deg}, reward={args.reward_mode}",
        flush=True,
    )
    print(
        f"PID fail if mean_len < {args.pid_fail_below}, PPO ok if >= {args.ppo_win_above}, "
        f"margin={args.ppo_margin}",
        flush=True,
    )

    pid_screen: dict[str, dict] = {}
    screen_path = out_dir / "pid_screen.json"
    if screen_path.is_file():
        pid_screen = {r["config_id"]: r["pid"] for r in json.loads(screen_path.read_text(encoding="utf-8"))}

    for i, cfg in enumerate(configs):
        cid = _cfg_id(cfg)
        if cid in done_ids:
            continue
        print(
            f"[{i+1}/{len(configs)}] set={cfg['muscle_parameter_set']} "
            f"N={cfg['muscle_N']} w={cfg['muscle_w']} lif={cfg['lif_preset']}",
            flush=True,
        )
        try:
            if args.pid_screen_only:
                pid_m = _eval_pid_only(
                    cfg,
                    theta_deg=float(args.theta_deg),
                    eval_seeds=eval_seeds,
                    eval_max_steps=int(args.eval_max_steps),
                    include_neuron_state=bool(args.include_neuron_state),
                    reward_mode=str(args.reward_mode),
                )
                row = {
                    "config_id": cid,
                    "muscle_parameter_set": cfg["muscle_parameter_set"],
                    "muscle_N": int(cfg["muscle_N"]),
                    "muscle_w": float(cfg["muscle_w"]),
                    "lif_preset": cfg["lif_preset"],
                    "lif_params": cfg["lif_params"],
                    "theta_threshold_deg": float(args.theta_deg),
                    "pid": pid_m,
                    "pid_fail": bool(pid_m["mean_len"] < int(args.pid_fail_below)),
                }
                pid_screen[cid] = pid_m
                screen_path.write_text(
                    json.dumps(list(pid_screen.items()), indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                rows.append(row)
                print(f"  PID={pid_m['mean_len']:.0f}  pid_fail={row['pid_fail']}", flush=True)
                continue

            pid_m = pid_screen.get(cid)
            if pid_m is None and not args.ppo_on_pid_fail_only:
                pid_m = _eval_pid_only(
                    cfg,
                    theta_deg=float(args.theta_deg),
                    eval_seeds=eval_seeds,
                    eval_max_steps=int(args.eval_max_steps),
                    include_neuron_state=bool(args.include_neuron_state),
                    reward_mode=str(args.reward_mode),
                )
            elif pid_m is None:
                pid_m = _eval_pid_only(
                    cfg,
                    theta_deg=float(args.theta_deg),
                    eval_seeds=eval_seeds,
                    eval_max_steps=int(args.eval_max_steps),
                    include_neuron_state=bool(args.include_neuron_state),
                    reward_mode=str(args.reward_mode),
                )

            if args.ppo_on_pid_fail_only and float(pid_m["mean_len"]) >= int(args.pid_fail_below):
                print(f"  skip PPO: PID ok ({pid_m['mean_len']:.0f})", flush=True)
                continue

            row = _run_one(
                cfg,
                theta_deg=float(args.theta_deg),
                train_steps=train_steps,
                train_max_ep=2000,
                eval_seeds=eval_seeds,
                eval_max_steps=int(args.eval_max_steps),
                pid_fail_thr=int(args.pid_fail_below),
                ppo_win_thr=int(args.ppo_win_above),
                ppo_margin=int(args.ppo_margin),
                out_dir=out_dir,
                skip_pid=pid_m is not None and cid in pid_screen,
                pid_metrics=pid_m,
                include_neuron_state=bool(args.include_neuron_state),
                reward_mode=str(args.reward_mode),
            )
            rows.append(row)
            print(
                f"  PID={row['pid']['mean_len']:.0f}  PPO={row['ppo']['mean_len']:.0f}  "
                f"ppo_wins={row['ppo_wins']}",
                flush=True,
            )
        except Exception as e:
            rows.append({"config_id": cid, "error": str(e), **{k: cfg[k] for k in cfg if k != "lif_params"}})
            print(f"  ERROR: {e}", flush=True)

        payload = {
            "grid": grid,
            "train_steps": train_steps,
            "theta_threshold_deg": args.theta_deg,
            "pid_fail_below": args.pid_fail_below,
            "ppo_win_above": args.ppo_win_above,
            "ppo_margin": args.ppo_margin,
            "pid_screen_only": bool(args.pid_screen_only),
            "ppo_on_pid_fail_only": bool(args.ppo_on_pid_fail_only),
            "reward_mode": str(args.reward_mode),
            "rows": rows,
        }
        results_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    wins = [r for r in rows if r.get("ppo_wins")]
    if args.pid_screen_only:
        n_fail = sum(1 for r in rows if r.get("pid_fail"))
        print(f"\nPID-screen готово: {len(rows)} конфигов, pid_fail={n_fail}", flush=True)
        print("Дальше: --resume --ppo-on-pid-fail-only --train-steps 50000", flush=True)
        print("JSON:", results_path, flush=True)
        return

    print(f"\nГотово. Всего {len(rows)} конфигов, PPO wins (PID fail & PPO ok): {len(wins)}", flush=True)
    for r in wins[:15]:
        print(
            f"  set={r['muscle_parameter_set']} N={r['muscle_N']} w={r['muscle_w']} "
            f"lif={r['lif_preset']}  PID={r['pid']['mean_len']:.0f} PPO={r['ppo']['mean_len']:.0f}"
        )

    fig_path = FIG / "36_param_sweep_pid_fail_ppo_ok.png"
    _plot_summary(wins, fig_path)
    (out_dir / "figures").mkdir(exist_ok=True)
    (out_dir / "figures" / fig_path.name).write_bytes(fig_path.read_bytes())
    print("JSON:", results_path)
    print("Figure:", fig_path)


if __name__ == "__main__":
    main()
