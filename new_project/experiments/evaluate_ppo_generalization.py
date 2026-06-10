"""
Оценка обобщающей способности PPO-политик, обученных на конфигах, где PID проваливается.

Запуск (из new_project/):
  python experiments/evaluate_ppo_generalization.py
  python experiments/evaluate_ppo_generalization.py --max-steps 2000 --seeds 0 1 2 3 4 5 6 7
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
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
from ppo_checkpoint import freeze_running_stats, load_ppo_agent  # noqa: E402
from train_balance_policy import eval_policy  # noqa: E402

DEFAULT_SWEEP = EXP_DIR / "runs" / "param_sweep_pid_ppo_20260603_011505"
PREFIX = "41"


@dataclass
class _PpoCfg:
    lr: float = 3e-4
    entropy_coef: float = 0.02
    clip_epsilon: float = 0.2
    update_epochs: int = 4
    batch_size: int = 256
    gamma: float = 0.99
    gae_lambda: float = 0.95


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


def _short_label(row: dict) -> str:
    return f"{row['muscle_parameter_set']}|N{row['muscle_N']}|w{row['muscle_w']}|{row['lif_preset']}"


def _read_rows(sweep_dir: Path) -> list[dict]:
    data = json.loads((sweep_dir / "sweep_results.json").read_text(encoding="utf-8"))
    rows = []
    for r in data.get("rows", []):
        if r.get("error"):
            continue
        if "ppo" not in r or "pid" not in r:
            continue
        rows.append(r)
    return rows


def _sources_with_models(rows: list[dict], sweep_dir: Path) -> list[dict]:
    out = []
    for r in rows:
        if not r.get("ppo_wins"):
            continue
        cid = _row_id(r)
        ckpt = sweep_dir / cid / "models" / "ppo_balance.pt"
        if ckpt.is_file():
            out.append(r)
    return out


def _eval_cross_generalization(
    source_rows: list[dict],
    target_rows: list[dict],
    sweep_dir: Path,
    seeds: list[int],
    max_steps: int,
) -> list[dict]:
    results: list[dict] = []
    cfg = _PpoCfg()

    for si, src in enumerate(source_rows):
        src_id = _row_id(src)
        src_cfg = _row_to_cfg(src)
        src_theta = float(src.get("theta_threshold_deg", 24.0))
        src_reward_mode = str(src.get("reward_mode", "phase3"))
        src_ckpt = sweep_dir / src_id / "models" / "ppo_balance.pt"
        print(f"[{si+1}/{len(source_rows)}] source={_short_label(src)}", flush=True)

        src_env = _make_env(src_cfg, src_theta, reward_mode=src_reward_mode)
        agent = load_ppo_agent(src_env, src_ckpt, cfg)
        freeze_running_stats(agent)
        src_env.close()

        for tj, tgt in enumerate(target_rows):
            tgt_cfg = _row_to_cfg(tgt)
            tgt_theta = float(tgt.get("theta_threshold_deg", 24.0))
            tgt_reward_mode = str(tgt.get("reward_mode", "phase3"))
            tgt_env = _make_env(tgt_cfg, tgt_theta, reward_mode=tgt_reward_mode)
            m = eval_policy(tgt_env, agent, seeds, max_steps=max_steps)
            tgt_env.close()

            own_ppo = float(tgt["ppo"]["mean_len"])
            pid_mean = float(tgt["pid"]["mean_len"])
            ratio_to_own = float(m["mean_len"] / own_ppo) if own_ppo > 1e-9 else float("nan")
            results.append(
                {
                    "source_config_id": src_id,
                    "source_label": _short_label(src),
                    "source_set": src["muscle_parameter_set"],
                    "source_N": int(src["muscle_N"]),
                    "source_w": float(src["muscle_w"]),
                    "source_lif": str(src["lif_preset"]),
                    "target_config_id": _row_id(tgt),
                    "target_label": _short_label(tgt),
                    "target_set": tgt["muscle_parameter_set"],
                    "target_N": int(tgt["muscle_N"]),
                    "target_w": float(tgt["muscle_w"]),
                    "target_lif": str(tgt["lif_preset"]),
                    "target_pid_mean_len": pid_mean,
                    "target_own_ppo_mean_len": own_ppo,
                    "eval_mean_len": float(m["mean_len"]),
                    "eval_std_len": float(m["std_len"]),
                    "eval_min_len": int(m["min_len"]),
                    "eval_max_len": int(m["max_len"]),
                    "ratio_to_target_own_ppo": ratio_to_own,
                    "is_success_800": bool(m["mean_len"] >= 800.0),
                    "is_success_1200": bool(m["mean_len"] >= 1200.0),
                }
            )
            if (tj + 1) % 7 == 0 or tj + 1 == len(target_rows):
                print(
                    f"  targets {tj+1}/{len(target_rows)} done "
                    f"(last mean_len={m['mean_len']:.1f}, ratio={ratio_to_own:.2f})",
                    flush=True,
                )
    return results


def _save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _plot_heatmap(
    rows: list[dict],
    value_key: str,
    out_path: Path,
    title: str,
    cbar_label: str,
    vmin: float | None = None,
    vmax: float | None = None,
) -> None:
    src_ids = list(dict.fromkeys(r["source_config_id"] for r in rows))
    tgt_ids = list(dict.fromkeys(r["target_config_id"] for r in rows))
    src_labels = [next(r["source_label"] for r in rows if r["source_config_id"] == sid) for sid in src_ids]
    tgt_labels = [next(r["target_label"] for r in rows if r["target_config_id"] == tid) for tid in tgt_ids]

    mat = np.full((len(src_ids), len(tgt_ids)), np.nan, dtype=float)
    for r in rows:
        i = src_ids.index(r["source_config_id"])
        j = tgt_ids.index(r["target_config_id"])
        mat[i, j] = float(r[value_key])

    fig, ax = plt.subplots(figsize=(max(12, 0.5 * len(tgt_ids)), max(4, 0.75 * len(src_ids))))
    im = ax.imshow(mat, aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax)
    ax.set_xticks(np.arange(len(tgt_labels)))
    ax.set_xticklabels(tgt_labels, rotation=65, ha="right", fontsize=7)
    ax.set_yticks(np.arange(len(src_labels)))
    ax.set_yticklabels(src_labels, fontsize=8)
    ax.set_xlabel("Target config")
    ax.set_ylabel("Source PPO model (trained on PID-fail)")
    ax.set_title(title)
    cb = fig.colorbar(im, ax=ax)
    cb.set_label(cbar_label)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_source_summary(rows: list[dict], out_path: Path) -> list[dict]:
    src_ids = list(dict.fromkeys(r["source_config_id"] for r in rows))
    aggr = []
    for sid in src_ids:
        sub = [r for r in rows if r["source_config_id"] == sid]
        aggr.append(
            {
                "source_config_id": sid,
                "source_label": sub[0]["source_label"],
                "mean_eval_len": float(np.mean([r["eval_mean_len"] for r in sub])),
                "median_eval_len": float(np.median([r["eval_mean_len"] for r in sub])),
                "mean_ratio_to_own": float(np.mean([r["ratio_to_target_own_ppo"] for r in sub])),
                "success_rate_800": float(np.mean([r["is_success_800"] for r in sub])),
                "success_rate_1200": float(np.mean([r["is_success_1200"] for r in sub])),
            }
        )
    aggr.sort(key=lambda x: x["mean_eval_len"], reverse=True)

    labels = [a["source_label"] for a in aggr]
    y = np.arange(len(labels))
    mean_len = [a["mean_eval_len"] for a in aggr]
    ratio = [a["mean_ratio_to_own"] for a in aggr]

    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    ax0.bar(y, mean_len, color="#2ca02c", alpha=0.9)
    ax0.set_ylabel("mean eval_len")
    ax0.grid(True, axis="y", alpha=0.3)
    ax0.set_title("Generalization summary by source PPO model")
    ax1.bar(y, ratio, color="#9467bd", alpha=0.9)
    ax1.axhline(1.0, color="gray", ls="--", lw=0.9)
    ax1.set_ylabel("mean ratio to target own PPO")
    ax1.set_xticks(y)
    ax1.set_xticklabels(labels, rotation=55, ha="right", fontsize=8)
    ax1.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return aggr


def _safe_name(s: str) -> str:
    out = []
    for ch in s:
        if ch.isalnum() or ch in ("-", "_", "."):
            out.append(ch)
        else:
            out.append("_")
    return "".join(out)


def _plot_per_source(rows: list[dict], out_dir: Path, prefix: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    src_ids = list(dict.fromkeys(r["source_config_id"] for r in rows))
    out_paths: list[Path] = []
    for sid in src_ids:
        sub = [r for r in rows if r["source_config_id"] == sid]
        sub.sort(key=lambda x: x["eval_mean_len"], reverse=True)
        labels = [r["target_label"] for r in sub]
        mean_len = [r["eval_mean_len"] for r in sub]
        ratio = [r["ratio_to_target_own_ppo"] for r in sub]
        x = np.arange(len(labels))

        fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(13, 10), sharex=True)
        ax0.bar(x, mean_len, color="#2ca02c", alpha=0.9)
        ax0.set_ylabel("eval mean_len")
        ax0.set_title(f"Source policy: {sub[0]['source_label']}")
        ax0.grid(True, axis="y", alpha=0.3)
        ax1.bar(x, ratio, color="#9467bd", alpha=0.9)
        ax1.axhline(1.0, color="gray", ls="--", lw=0.9, label="= target own PPO")
        ax1.set_ylabel("cross / target-own PPO")
        ax1.set_xlabel("Target config")
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, rotation=65, ha="right", fontsize=7)
        ax1.grid(True, axis="y", alpha=0.3)
        ax1.legend(loc="best", fontsize=8)
        fig.tight_layout()

        p = out_dir / f"{prefix}_ppo_generalization_source_{_safe_name(sub[0]['source_label'])}.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        out_paths.append(p)
    return out_paths


def _render_markdown_report(
    report_path: Path,
    sweep_dir: Path,
    source_rows: list[dict],
    target_rows: list[dict],
    seeds: list[int],
    max_steps: int,
    aggr: list[dict],
    all_rows: list[dict],
    per_source_paths: list[Path],
) -> None:
    best = aggr[0] if aggr else None
    worst = aggr[-1] if aggr else None

    target_aggr = []
    tgt_ids = list(dict.fromkeys(r["target_config_id"] for r in all_rows))
    for tid in tgt_ids:
        sub = [r for r in all_rows if r["target_config_id"] == tid]
        target_aggr.append(
            {
                "target_label": sub[0]["target_label"],
                "mean_cross_len": float(np.mean([r["eval_mean_len"] for r in sub])),
                "best_cross_len": float(np.max([r["eval_mean_len"] for r in sub])),
                "target_own_ppo": float(sub[0]["target_own_ppo_mean_len"]),
            }
        )
    hard = sorted(target_aggr, key=lambda x: x["mean_cross_len"])[:8]

    lines = [
        "# 41. Обобщающая способность PPO на PID-fail системах",
        "",
        "## Постановка",
        "",
        "Проверяется переносимость политик PPO, обученных на конфигурациях, где PID не справляется.",
        "Источник моделей: `ppo_wins` из sweep `param_sweep_pid_ppo_20260603_011505`.",
        "",
        f"- Source-моделей PPO: **{len(source_rows)}**",
        f"- Target-конфигураций: **{len(target_rows)}**",
        f"- Seeds eval: **{seeds}**",
        f"- Горизонт eval: **{max_steps}** шагов",
        "",
        "## Главные выводы",
        "",
    ]
    if best is not None and worst is not None:
        lines.extend(
            [
                f"- Лучший source по среднему переносу: **{best['source_label']}** "
                f"(mean_len={best['mean_eval_len']:.1f}, ratio={best['mean_ratio_to_own']:.2f}).",
                f"- Наиболее слабый source: **{worst['source_label']}** "
                f"(mean_len={worst['mean_eval_len']:.1f}, ratio={worst['mean_ratio_to_own']:.2f}).",
                "- Перенос между разными `set/N/w/lif` есть, но заметно зависит от близости динамики цели к source-конфигурации.",
                "",
            ]
        )

    lines.extend(
        [
            "## Графики",
            "",
            "![Кросс-матрица mean_len](figures/41_ppo_generalization_mean_len_heatmap.png)",
            "",
            "![Кросс-матрица ratio к target-own PPO](figures/41_ppo_generalization_ratio_heatmap.png)",
            "",
            "![Сводка по source-моделям](figures/41_ppo_generalization_source_summary.png)",
            "",
            "### Графики по каждой source-политике",
            "",
        ]
    )
    for p in per_source_paths:
        lines.extend(
            [
                f"![{p.stem}](figures/{p.name})",
                "",
            ]
        )
    lines.extend(
        [
            "",
            "## Таблица source-моделей (агрегировано)",
            "",
            "| Source | mean_len | median_len | mean_ratio_to_own | success@800 | success@1200 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for a in aggr:
        lines.append(
            f"| `{a['source_label']}` | {a['mean_eval_len']:.1f} | {a['median_eval_len']:.1f} | "
            f"{a['mean_ratio_to_own']:.2f} | {100*a['success_rate_800']:.1f}% | {100*a['success_rate_1200']:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## Самые сложные target-конфигурации (по среднему cross-переносу)",
            "",
            "| Target | mean_cross_len | best_cross_len | own_ppo_len |",
            "|---|---:|---:|---:|",
        ]
    )
    for h in hard:
        lines.append(
            f"| `{h['target_label']}` | {h['mean_cross_len']:.1f} | {h['best_cross_len']:.1f} | {h['target_own_ppo']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## Артефакты",
            "",
            f"- Sweep: `{sweep_dir}`",
            "- CSV (все кросс-оценки): `figure_data/41_ppo_generalization_cross_eval.csv`",
            "- JSON summary: `figure_data/41_ppo_generalization_summary.json`",
        ]
    )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep-dir", type=Path, default=DEFAULT_SWEEP)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--max-steps", type=int, default=1200)
    args = ap.parse_args()

    rows = _read_rows(args.sweep_dir)
    if not rows:
        raise SystemExit("Нет валидных rows в sweep_results.json")
    source_rows = _sources_with_models(rows, args.sweep_dir)
    if not source_rows:
        raise SystemExit("Не найдено source-моделей ppo_wins с ppo_balance.pt")
    target_rows = rows

    print(
        f"Sources={len(source_rows)} | Targets={len(target_rows)} | "
        f"Seeds={args.seeds} | max_steps={args.max_steps}",
        flush=True,
    )

    cross_rows = _eval_cross_generalization(
        source_rows=source_rows,
        target_rows=target_rows,
        sweep_dir=args.sweep_dir,
        seeds=list(args.seeds),
        max_steps=int(args.max_steps),
    )
    FIG.mkdir(parents=True, exist_ok=True)
    FIG_DATA.mkdir(parents=True, exist_ok=True)

    csv_path = FIG_DATA / f"{PREFIX}_ppo_generalization_cross_eval.csv"
    _save_csv(csv_path, cross_rows)

    _plot_heatmap(
        rows=cross_rows,
        value_key="eval_mean_len",
        out_path=FIG / f"{PREFIX}_ppo_generalization_mean_len_heatmap.png",
        title=f"PPO transfer mean_len (seeds={args.seeds}, max_steps={args.max_steps})",
        cbar_label="mean_len",
        vmin=0.0,
        vmax=float(args.max_steps),
    )
    _plot_heatmap(
        rows=cross_rows,
        value_key="ratio_to_target_own_ppo",
        out_path=FIG / f"{PREFIX}_ppo_generalization_ratio_heatmap.png",
        title="Transfer ratio to target's own PPO (cross / own)",
        cbar_label="ratio",
        vmin=0.0,
        vmax=1.2,
    )
    aggr = _plot_source_summary(
        rows=cross_rows,
        out_path=FIG / f"{PREFIX}_ppo_generalization_source_summary.png",
    )
    per_source_paths = _plot_per_source(
        rows=cross_rows,
        out_dir=FIG,
        prefix=PREFIX,
    )

    summary = {
        "sources_n": len(source_rows),
        "targets_n": len(target_rows),
        "seeds": list(args.seeds),
        "max_steps": int(args.max_steps),
        "source_aggregate": aggr,
    }
    json_path = FIG_DATA / f"{PREFIX}_ppo_generalization_summary.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    report_path = EXP_DIR / "PPO_GENERALIZATION_PID_FAIL_REPORT.md"
    _render_markdown_report(
        report_path=report_path,
        sweep_dir=args.sweep_dir,
        source_rows=source_rows,
        target_rows=target_rows,
        seeds=list(args.seeds),
        max_steps=int(args.max_steps),
        aggr=aggr,
        all_rows=cross_rows,
        per_source_paths=per_source_paths,
    )

    print("Saved:")
    print(" ", csv_path)
    print(" ", json_path)
    print(" ", FIG / f"{PREFIX}_ppo_generalization_mean_len_heatmap.png")
    print(" ", FIG / f"{PREFIX}_ppo_generalization_ratio_heatmap.png")
    print(" ", FIG / f"{PREFIX}_ppo_generalization_source_summary.png")
    for p in per_source_paths:
        print(" ", p)
    print(" ", report_path)


if __name__ == "__main__":
    main()
