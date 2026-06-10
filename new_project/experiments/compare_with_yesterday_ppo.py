"""
Дообучение PPO "как вчера" (пайплайн train_balance_policy/train_ppo) и
сравнение с текущими политиками из 42_rl_methods_cross_eval.csv.

Запуск из new_project/:
  python experiments/compare_with_yesterday_ppo.py
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parent
FIG = EXP_DIR / "figures"
FIG_DATA = EXP_DIR / "figure_data"
for p in (ROOT, EXP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from param_sweep_pid_vs_ppo import LIF_PRESETS, _cfg_id, _make_env  # noqa: E402
from ppo_checkpoint import freeze_running_stats  # noqa: E402
from train_balance_policy import eval_policy, train_ppo  # noqa: E402

PREFIX = "43"
SWEEP = EXP_DIR / "runs" / "param_sweep_pid_ppo_20260603_011505"
BASE_CSV = FIG_DATA / "42_rl_methods_cross_eval.csv"
BASE_SUMMARY = FIG_DATA / "42_rl_methods_summary.json"
DEFAULT_PPO_WINS_CONFIG_ID = "730e8ecd20"  # set1|N10000|w2.0|fast


def _row_to_cfg(row: dict) -> dict:
    preset = str(row["lif_preset"])
    return {
        "muscle_parameter_set": str(row["muscle_parameter_set"]),
        "muscle_N": int(row["muscle_N"]),
        "muscle_w": float(row["muscle_w"]),
        "lif_preset": preset,
        "lif_params": dict(row.get("lif_params") or LIF_PRESETS[preset]),
    }


def _row_id(row: dict) -> str:
    cfg = _row_to_cfg(row)
    return row.get("config_id") or _cfg_id(cfg)


def _label(row: dict) -> str:
    return f"{row['muscle_parameter_set']}|N{row['muscle_N']}|w{row['muscle_w']}|{row['lif_preset']}"


def _read_rows() -> list[dict]:
    data = json.loads((SWEEP / "sweep_results.json").read_text(encoding="utf-8"))
    return [r for r in data.get("rows", []) if not r.get("error") and "pid" in r and "ppo" in r]


def _pick_row_by_config_id(rows: list[dict], config_id: str) -> dict | None:
    cid = str(config_id).strip().lower()
    for r in rows:
        if str(_row_id(r)).lower() == cid:
            return r
    return None


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _plot_summary(rows: list[dict], out_path: Path) -> list[dict]:
    methods = list(dict.fromkeys(r["method"] for r in rows))
    aggr = []
    for m in methods:
        sub = [r for r in rows if r["method"] == m]
        vals = [float(r["eval_mean_len"]) for r in sub]
        aggr.append(
            {
                "method": m,
                "mean_len": float(np.mean(vals)),
                "std_len": float(np.std(vals)),
                "median_len": float(np.median(vals)),
                "success_800_rate": float(np.mean([v >= 800.0 for v in vals])),
            }
        )
    aggr.sort(key=lambda x: x["mean_len"], reverse=True)

    x = np.arange(len(aggr))
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.bar(x, [a["mean_len"] for a in aggr], yerr=[a["std_len"] for a in aggr], capsize=4, color="#2ca02c")
    ax.set_xticks(x)
    ax.set_xticklabels([a["method"] for a in aggr])
    ax.set_ylabel("mean_len across targets")
    ax.set_title("Current RL methods vs PPO (yesterday pipeline)")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return aggr


def _plot_heatmap(rows: list[dict], out_path: Path, max_steps: int) -> None:
    methods = list(dict.fromkeys(r["method"] for r in rows))
    targets = list(dict.fromkeys(r["target_label"] for r in rows))
    mat = np.full((len(methods), len(targets)), np.nan, dtype=float)
    for r in rows:
        i = methods.index(r["method"])
        j = targets.index(r["target_label"])
        mat[i, j] = float(r["eval_mean_len"])
    fig, ax = plt.subplots(figsize=(max(12, 0.45 * len(targets)), 4.8))
    im = ax.imshow(mat, aspect="auto", cmap="viridis", vmin=0.0, vmax=float(max_steps))
    ax.set_yticks(np.arange(len(methods)))
    ax.set_yticklabels(methods)
    ax.set_xticks(np.arange(len(targets)))
    ax.set_xticklabels(targets, rotation=65, ha="right", fontsize=7)
    ax.set_xlabel("Target config")
    ax.set_ylabel("Method")
    ax.set_title("Transfer heatmap")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("mean_len")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_train_curve(ep_returns: list[float], out_path: Path) -> float:
    gain = 0.0
    if len(ep_returns) >= 40:
        gain = float(np.mean(ep_returns[-20:]) - np.mean(ep_returns[:20]))
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(ep_returns, alpha=0.35, lw=1.0, label="episode return")
    w = 15
    if len(ep_returns) >= w:
        mv = np.convolve(ep_returns, np.ones(w) / w, mode="valid")
        ax.plot(np.arange(w - 1, len(ep_returns)), mv, lw=2.0, label=f"MA{w}")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Return")
    ax.set_title(f"PPO yesterday pipeline (gain={gain:.2f})")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return gain


def _write_report(path: Path, source_label: str, train_steps: int, gain: float, aggr: list[dict], seeds: list[int], max_steps: int) -> None:
    lines = [
        "# 43. PPO вчерашний пайплайн vs текущие политики",
        "",
        "## Протокол",
        "",
        f"- Source конфиг: `{source_label}`",
        f"- Train steps (PPO вчерашний пайплайн): `{train_steps}`",
        f"- Eval seeds: `{seeds}`",
        f"- Eval max_steps: `{max_steps}`",
        "",
        "## Графики",
        "",
        "![PPO yesterday training curve](figures/43_ppo_yesterday_training_curve.png)",
        "",
        "![Summary](figures/43_rl_methods_plus_yesterday_summary.png)",
        "",
        "![Heatmap](figures/43_rl_methods_plus_yesterday_heatmap.png)",
        "",
        f"Train gain PPO yesterday (last20-first20): **{gain:.2f}**",
        "",
        "## Таблица (агрегировано по target)",
        "",
        "| Method | mean_len | median_len | success@800 |",
        "|---|---:|---:|---:|",
    ]
    for a in aggr:
        lines.append(
            f"| {a['method']} | {a['mean_len']:.1f} | {a['median_len']:.1f} | {100*a['success_800_rate']:.1f}% |"
        )
    lines.extend(
        [
            "",
            "## Артефакты",
            "",
            "- CSV: `figure_data/43_rl_methods_plus_yesterday_cross_eval.csv`",
            "- JSON: `figure_data/43_rl_methods_plus_yesterday_summary.json`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-steps", type=int, default=35000)
    ap.add_argument("--eval-max-steps", type=int, default=1200)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument(
        "--source-config-id",
        type=str,
        default=DEFAULT_PPO_WINS_CONFIG_ID,
        help="config_id train-source из sweep (по умолчанию откат к рабочему PPO>wins).",
    )
    args = ap.parse_args()

    rows = _read_rows()
    src = _pick_row_by_config_id(rows, str(args.source_config_id))
    if src is None:
        raise SystemExit(f"Source row not found in sweep by config_id: {args.source_config_id}")
    source_label = _label(src)

    base_rows = _read_csv(BASE_CSV)
    cfg = _row_to_cfg(src)
    theta_deg = float(src.get("theta_threshold_deg", 24.0))
    reward_mode = str(src.get("reward_mode", "phase3"))

    print(f"Train source for yesterday PPO: {source_label}", flush=True)
    env = _make_env(cfg, theta_deg, reward_mode=reward_mode)
    agent, history = train_ppo(env, steps=int(args.train_steps), train_seed=0, max_episode_steps=2000)
    freeze_running_stats(agent)
    env.close()

    gains = _plot_train_curve(history.get("ep_return", []), FIG / f"{PREFIX}_ppo_yesterday_training_curve.png")

    y_rows = []
    for i, tgt in enumerate(rows):
        tcfg = _row_to_cfg(tgt)
        ttheta = float(tgt.get("theta_threshold_deg", 24.0))
        trm = str(tgt.get("reward_mode", "phase3"))
        env = _make_env(tcfg, ttheta, reward_mode=trm)
        met = eval_policy(env, agent, list(args.seeds), max_steps=int(args.eval_max_steps))
        env.close()
        y_rows.append(
            {
                "method": "PPO_yesterday_pipeline",
                "train_source": source_label,
                "target_label": _label(tgt),
                "target_config_id": _row_id(tgt),
                "target_pid_mean_len": float(tgt["pid"]["mean_len"]),
                "target_own_ppo_mean_len": float(tgt["ppo"]["mean_len"]),
                "eval_mean_len": float(met["mean_len"]),
                "eval_std_len": float(met["std_len"]),
                "eval_min_len": int(met["min_len"]),
                "eval_max_len": int(met["max_len"]),
                "train_return_gain": float(gains),
            }
        )
        if (i + 1) % 10 == 0 or i + 1 == len(rows):
            print(f"  eval {i+1}/{len(rows)}", flush=True)

    common = {"PPO", "A2C", "REINFORCE", "DQN"}
    merged = [r for r in base_rows if r.get("method") in common] + y_rows
    for r in merged:
        for k in ("eval_mean_len", "eval_std_len"):
            r[k] = float(r[k])
        for k in ("eval_min_len", "eval_max_len"):
            r[k] = int(float(r[k]))
        if "target_own_ppo_mean_len" in r and r["target_own_ppo_mean_len"] != "":
            r["target_own_ppo_mean_len"] = float(r["target_own_ppo_mean_len"])
        if "target_pid_mean_len" in r and r["target_pid_mean_len"] != "":
            r["target_pid_mean_len"] = float(r["target_pid_mean_len"])
        if "train_return_gain" in r and r["train_return_gain"] != "":
            r["train_return_gain"] = float(r["train_return_gain"])

    out_csv = FIG_DATA / f"{PREFIX}_rl_methods_plus_yesterday_cross_eval.csv"
    _write_csv(out_csv, merged)

    aggr = _plot_summary(merged, FIG / f"{PREFIX}_rl_methods_plus_yesterday_summary.png")
    _plot_heatmap(merged, FIG / f"{PREFIX}_rl_methods_plus_yesterday_heatmap.png", int(args.eval_max_steps))

    out_json = FIG_DATA / f"{PREFIX}_rl_methods_plus_yesterday_summary.json"
    out_json.write_text(
        json.dumps(
            {
                "source_label": source_label,
                "train_steps": int(args.train_steps),
                "eval_max_steps": int(args.eval_max_steps),
                "seeds": list(args.seeds),
                "train_return_gain": float(gains),
                "method_summary": aggr,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    report_path = EXP_DIR / "RL_YESTERDAY_PPO_COMPARISON_REPORT.md"
    _write_report(
        path=report_path,
        source_label=source_label,
        train_steps=int(args.train_steps),
        gain=float(gains),
        aggr=aggr,
        seeds=list(args.seeds),
        max_steps=int(args.eval_max_steps),
    )

    print("Saved:")
    print(" ", FIG / f"{PREFIX}_ppo_yesterday_training_curve.png")
    print(" ", FIG / f"{PREFIX}_rl_methods_plus_yesterday_summary.png")
    print(" ", FIG / f"{PREFIX}_rl_methods_plus_yesterday_heatmap.png")
    print(" ", out_csv)
    print(" ", out_json)
    print(" ", report_path)


if __name__ == "__main__":
    main()
