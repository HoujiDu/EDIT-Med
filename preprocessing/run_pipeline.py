#!/usr/bin/env python
"""Unicode-safe launcher for checking, building, auditing, and summarizing data."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BUILDER = Path(__file__).resolve().with_name("build_four_datasets.py")
SUMMARIZER = Path(__file__).resolve().with_name("summarize_processed.py")


def run(command: list[str]) -> None:
    print("\nRUN:", " ".join(repr(item) for item in command), flush=True)
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=["check", "build", "audit", "all"],
        nargs="?",
        default="all",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/preprocessing.json",
    )
    parser.add_argument("--sources", default="mimiciii,mimiciv")
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output_root = Path(config["paths"]["output_root"])
    python = sys.executable

    if args.command in {"check", "all"}:
        run([python, str(BUILDER), "check", "--config", str(config_path)])
    if args.command in {"build", "all"}:
        run([
            python,
            str(BUILDER),
            "build",
            "--config",
            str(config_path),
            "--sources",
            args.sources,
        ])
    if args.command in {"audit", "all"}:
        run([python, str(BUILDER), "audit", "--root", str(output_root)])
        if set(item.strip() for item in args.sources.split(",")) == {"mimiciii", "mimiciv"}:
            run([python, str(BUILDER), "crosscheck", "--root", str(output_root)])
        run([python, str(SUMMARIZER), "--root", str(output_root)])

    print("\nSUCCESS")
    print("OUTPUT_ROOT:", output_root)


if __name__ == "__main__":
    main()
