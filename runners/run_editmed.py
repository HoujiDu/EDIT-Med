#!/usr/bin/env python
"""Explicit EDIT-Med launcher for the clean project."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENTRY = PROJECT_ROOT / "methods/editmed/editmed_run.py"
CONFIG = PROJECT_ROOT / "methods/editmed/config.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--experiment", default="main")
    parser.add_argument("--seed", type=int, default=1203)
    parser.add_argument("--device", default=None)
    args, unknown = parser.parse_known_args()
    command = [
        sys.executable, str(ENTRY), "train",
        "--config", str(CONFIG),
        "--dataset", args.dataset,
        "--experiments", args.experiment,
        "--seeds", str(args.seed),
    ]
    if args.device:
        command += ["--device", args.device]
    command += unknown
    print("RUN:", " ".join(command))
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


if __name__ == "__main__":
    main()
