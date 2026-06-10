"""Обучение PPO на конфигах с низким w, где PID не держит (см. param_sweep --pid-screen-only)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parent
ROOT = EXP.parent


def main():
    cmd = [
        sys.executable,
        "-u",
        str(EXP / "param_sweep_pid_vs_ppo.py"),
        "--quick",
        "--filter-w",
        "0.5",
        "2.0",
        "--filter-n",
        "10000",
        "1000",
        "50000",
        "--train-steps",
        "80000",
        "--eval-seeds",
        "8",
        "--theta-deg",
        "24",
        "--pid-fail-below",
        "300",
        "--ppo-win-above",
        "800",
        "--ppo-margin",
        "150",
    ]
    print(" ".join(cmd), flush=True)
    raise SystemExit(subprocess.call(cmd, cwd=str(ROOT))


if __name__ == "__main__":
    main()
