"""Разбор pid_screen / sweep_results после --pid-screen-only."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

p = Path(sys.argv[1]) if len(sys.argv) > 1 else sorted(
    (Path(__file__).parent / "runs").glob("param_sweep_pid_ppo_*")
)[-1] / "sweep_results.json"
data = json.loads(p.read_text(encoding="utf-8"))
rows = data["rows"]
fail = [r for r in rows if r.get("pid_fail")]
ok = [r for r in rows if not r.get("pid_fail")]
print(f"file={p.name} rows={len(rows)} pid_fail={len(fail)} pid_ok={len(ok)}")

# PID ок при w>=10 и N>=1000
for w_thr in (10.0, 25.5):
    sub = [r for r in ok if r["muscle_w"] >= w_thr and r["muscle_N"] >= 1000]
    print(f"  PID ok & w>={w_thr} & N>=1000: {len(sub)}")

# Пограничные провалы (80 < len < 300)
border = [r for r in fail if 80 <= r["pid"]["mean_len"] < 300]
border.sort(key=lambda r: -r["pid"]["mean_len"])
print(f"\nПограничные pid_fail (80..300 шагов): {len(border)}")
for r in border[:20]:
    print(
        f"  {r['muscle_parameter_set']} N={r['muscle_N']} w={r['muscle_w']} "
        f"lif={r['lif_preset']} PID={r['pid']['mean_len']:.0f}"
    )

# Полный провал (~73)
hard = [r for r in fail if r["pid"]["mean_len"] < 80]
print(f"\nЖёсткий провал PID (<80): {len(hard)} (PPO тоже ~70-80 в наших тестах)")

# set2/set3 slow anomalies
for r in fail:
    if r["lif_preset"] == "slow" and r["muscle_w"] >= 10 and r["muscle_N"] >= 1000:
        if r["pid"]["mean_len"] < 300:
            print(
                f"  anomaly: {r['muscle_parameter_set']} N={r['muscle_N']} w={r['muscle_w']} "
                f"PID={r['pid']['mean_len']:.0f}"
            )
