"""Command-line entry points: check, build, audit, crosscheck."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .config import load_config
from .io_utils import log, save_json
from .resources import load_resources
from .audit import audit_dataset, crosscheck_outputs
from .export import build_registry, build_source, resource_check

def command_check(config_path: Path) -> None:
    config = load_config(config_path)
    report = resource_check(config)
    output_root = Path(config.paths.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    save_json(output_root / "resource_check.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if report["errors"]:
        raise SystemExit(2)


def command_build(config_path: Path, sources_option: str) -> None:
    start = time.time()
    config = load_config(config_path)
    check = resource_check(config)
    if check["errors"]:
        raise RuntimeError("Resource check failed:\n" + "\n".join(check["errors"]))

    sources = [
        item.strip().lower()
        for item in sources_option.split(",")
        if item.strip()
    ]
    unknown = set(sources).difference({"mimiciii", "mimiciv"})
    if unknown:
        raise ValueError(f"Unknown sources: {sorted(unknown)}")

    resources = load_resources(config)
    outputs = []
    for source in sources:
        outputs.extend(build_source(config, config_path, resources, source))

    output_root = Path(config.paths.output_root)
    registry = build_registry(output_root)
    crosscheck = crosscheck_outputs(output_root) if len(sources) == 2 else None

    log(
        f"Completed {len(outputs)} datasets in {(time.time() - start) / 60:.1f} min. "
        f"Registry: {registry}"
    )
    if crosscheck is not None:
        log(f"Four-dataset cross-check passed={crosscheck['passed']}")
    for output in outputs:
        print(output)


def command_audit(root: Path) -> None:
    results = {}
    for directory in sorted(root.iterdir()):
        if not directory.is_dir() or not (directory / "records_final.pkl").exists():
            continue
        result = audit_dataset(directory)
        save_json(directory / "audit_report.json", result)
        results[directory.name] = result
    save_json(root / "audit_all.json", results)
    print(json.dumps(results, indent=2, ensure_ascii=False))


def command_crosscheck(root: Path) -> None:
    result = crosscheck_outputs(root)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if not result["passed"]:
        raise SystemExit(2)


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    check_parser = subparsers.add_parser("check")
    check_parser.add_argument("--config", required=True, type=Path)

    build_parser = subparsers.add_parser("build")
    build_parser.add_argument("--config", required=True, type=Path)
    build_parser.add_argument(
        "--sources",
        default="mimiciii,mimiciv",
        help="mimiciii,mimiciv or one source",
    )

    audit_parser = subparsers.add_parser("audit")
    audit_parser.add_argument("--root", required=True, type=Path)

    crosscheck_parser = subparsers.add_parser("crosscheck")
    crosscheck_parser.add_argument("--root", required=True, type=Path)

    args = parser.parse_args()
    if args.command == "check":
        command_check(args.config.resolve())
    elif args.command == "build":
        command_build(args.config.resolve(), args.sources)
    elif args.command == "audit":
        command_audit(args.root.resolve())
    elif args.command == "crosscheck":
        command_crosscheck(args.root.resolve())
    else:
        raise AssertionError(args.command)
