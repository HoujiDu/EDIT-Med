#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import traceback
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = SCRIPT_DIR.parents[1]
for path in (Path.cwd(), REPOSITORY_ROOT, SCRIPT_DIR):
    value = str(path.resolve())
    if value not in sys.path:
        sys.path.insert(0, value)

import editmed_cohort_core as core



SUPPORTED_DATASETS = (
    "mimiciii_atc3",
    "mimiciii_atc4",
    "mimiciv22_atc3",
    "mimiciv22_atc4",
)

EXPERIMENT_ALIASES = {
    "main": "editmed_cohort",
    "cohort": "editmed_cohort",
    "contextual": "contextual_editor",
    "no_set": "editmed_without_set_overlap",
    "no_ranking": "editmed_without_directional_ranking",
    "no_cardinality": "editmed_without_cardinality_consistency",
    "minimal_shrinkage": "cohort_evidence_minimal_shrinkage",
}


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, default=str)


def resolve_path(raw: str | Path, *, config_path: Path | None = None) -> Path:
    """Resolve config-relative paths consistently, independent of current cwd."""
    path = Path(raw).expanduser()
    if path.is_absolute():
        return path.resolve()
    if config_path is not None:
        return (config_path.parent / path).resolve()
    return (Path.cwd() / path).resolve()


def sha256_file(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(block_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def processed_data_manifest(processed_dir: Path, dataset: str) -> dict[str, Any]:
    names = core.mrdtr_processed_filenames(dataset)
    files: dict[str, Any] = {}
    for key, name in names.items():
        path = processed_dir / name
        if path.exists():
            files[key] = {
                "path": str(path.resolve()),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        else:
            files[key] = {"path": str(path.resolve()), "missing": True}
    split_path = processed_dir / "split_manifest.json"
    files["split"] = (
        {
            "path": str(split_path.resolve()),
            "size_bytes": split_path.stat().st_size,
            "sha256": sha256_file(split_path),
        }
        if split_path.exists()
        else {"path": str(split_path.resolve()), "missing": True}
    )
    return {
        "dataset": dataset,
        "processed_dir": str(processed_dir.resolve()),
        "created_at": datetime.now().isoformat(),
        "files": files,
    }


def load_manifest_split(processed_dir: Path, patient_count: int) -> dict[str, list[int]]:
    path = processed_dir / "split_manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing fixed split manifest: {path}")
    payload = read_json(path)
    required = ("train_indices", "validation_indices", "test_indices")
    missing = [key for key in required if key not in payload]
    if missing:
        raise KeyError(f"{path} missing keys: {missing}")
    split = {
        "train": [int(value) for value in payload["train_indices"]],
        "validation": [int(value) for value in payload["validation_indices"]],
        "test": [int(value) for value in payload["test_indices"]],
    }
    merged = split["train"] + split["validation"] + split["test"]
    if len(merged) != patient_count or len(set(merged)) != patient_count:
        raise ValueError(
            "split_manifest.json must contain every patient exactly once: "
            f"patient_count={patient_count}, entries={len(merged)}, unique={len(set(merged))}"
        )
    if min(merged, default=0) < 0 or max(merged, default=-1) >= patient_count:
        raise ValueError("split_manifest.json contains an out-of-range patient index")
    return split


def parse_csv_ints(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_experiments(value: str) -> list[str]:
    registry = core.experiment_registry()
    output: list[str] = []
    for raw in value.split(","):
        name = raw.strip()
        if not name:
            continue
        name = EXPERIMENT_ALIASES.get(name, name)
        if name not in registry:
            raise KeyError(f"Unknown experiment {raw!r}. Available: {sorted(registry)}")
        output.append(name)
    return output


def make_cyclic_kfold_split(
    patient_count: int,
    fold_index: int,
    n_folds: int,
    split_seed: int,
) -> dict[str, list[int]]:
    if n_folds < 3:
        raise ValueError("n_folds must be at least 3")
    if not 0 <= fold_index < n_folds:
        raise ValueError(f"fold_index must be in [0, {n_folds - 1}]")
    ids = np.arange(patient_count, dtype=np.int64)
    rng = np.random.RandomState(split_seed)
    rng.shuffle(ids)
    partitions = [part.astype(np.int64).tolist() for part in np.array_split(ids, n_folds)]
    test = partitions[fold_index]
    validation = partitions[(fold_index + 1) % n_folds]
    train = [
        patient_id
        for index, partition in enumerate(partitions)
        if index not in {fold_index, (fold_index + 1) % n_folds}
        for patient_id in partition
    ]
    return {"train": train, "validation": validation, "test": test}


def build_training_config(
    config_data: dict[str, Any],
    dataset_data: dict[str, Any],
    experiment: core.ExperimentDefinition,
    output_dir: Path,
) -> core.TrainingConfig:
    config = core.TrainingConfig()
    merged: dict[str, Any] = {}
    merged.update(config_data.get("training", {}))
    merged.update(dataset_data.get("training", {}))
    merged.update(experiment.training_overrides)
    merged["output_dir"] = str(output_dir)
    return core.apply_overrides(config, merged)


def save_protocol_split(path: Path, protocol: str, split: dict[str, list[int]], **metadata: Any) -> None:
    write_json(
        path,
        {
            "protocol": protocol,
            "train": split["train"],
            "validation": split["validation"],
            "test": split["test"],
            "counts": {key: len(value) for key, value in split.items()},
            **metadata,
        },
    )


def aggregate_summaries(output_root: Path) -> Path:
    rows: list[dict[str, Any]] = []
    for path in sorted(output_root.rglob("test_summary.json")):
        try:
            row = read_json(path)
        except Exception:
            continue
        row["summary_path"] = str(path)
        parts = path.relative_to(output_root).parts
        if len(parts) >= 5:
            row.setdefault("dataset", parts[0])
            row.setdefault("protocol", parts[1])
            row.setdefault("experiment_dir", parts[2])
            row.setdefault("fold", parts[3])
        rows.append(row)
    output_root.mkdir(parents=True, exist_ok=True)
    csv_path = output_root / "all_results_summary.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False, encoding="utf-8-sig")
    write_json(output_root / "all_results_summary.json", rows)
    if rows:
        frame = pd.DataFrame(rows)
        metrics = [name for name in ("test_ja", "test_prauc", "test_f1", "test_ddi") if name in frame.columns]
        group_columns = [name for name in ("dataset", "protocol", "experiment") if name in frame.columns]
        if group_columns and metrics:
            grouped = frame.groupby(group_columns, dropna=False)[metrics].agg(["mean", "std", "count"])
            grouped.columns = ["_".join(column) for column in grouped.columns]
            grouped.reset_index().to_csv(
                output_root / "aggregate_mean_std.csv",
                index=False,
                encoding="utf-8-sig",
            )
    return csv_path


def run_single(
    *,
    bundle: core.CanonicalBundle,
    ddi: torch.Tensor | None,
    config_data: dict[str, Any],
    dataset_data: dict[str, Any],
    dataset: str,
    protocol: str,
    fold_label: str,
    split: dict[str, list[int]],
    experiment_name: str,
    seed: int,
    output_root: Path,
    force: bool,
    resume: bool,
) -> dict[str, Any] | None:
    registry = core.experiment_registry()
    experiment = registry[experiment_name]
    experiment_root = output_root / dataset / protocol / experiment_name / fold_label
    seed_dir = experiment_root / f"seed_{seed}"
    if force and seed_dir.exists():
        shutil.rmtree(seed_dir)
    if (seed_dir / "completed.marker").exists():
        print(f"[skip] completed: {seed_dir}")
        return read_json(seed_dir / "test_summary.json")

    experiment_root.mkdir(parents=True, exist_ok=True)
    save_protocol_split(
        experiment_root / "split.json",
        protocol,
        split,
        dataset=dataset,
        fold=fold_label,
    )
    training_config = build_training_config(
        config_data,
        dataset_data,
        experiment,
        experiment_root,
    )
    try:
        result = core.train_fold_experiment(
            bundle=bundle,
            train_patient_ids=split["train"],
            validation_patient_ids=split["validation"],
            test_patient_ids=split["test"],
            variant=experiment.variant,
            seed=seed,
            config=training_config,
            ddi_adjacency=ddi,
            resume=resume,
        )
        summary = dict(result["summary"])
        processed_dir = Path(bundle.metadata["processed_dir"])
        split_payload = read_json(processed_dir / "split_manifest.json")
        summary.update(
            {
                "dataset": dataset,
                "protocol": protocol,
                "fold": fold_label,
                "cohort_identity_sha256": split_payload.get("cohort_identity_sha256"),
                "split_manifest_sha256": sha256_file(processed_dir / "split_manifest.json"),
            }
        )
        write_json(seed_dir / "test_summary.json", summary)
        return summary
    except Exception as exc:
        seed_dir.mkdir(parents=True, exist_ok=True)
        write_json(
            seed_dir / "failure.json",
            {
                "failed_at": datetime.now().isoformat(),
                "exception_type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            },
        )
        raise


def load_dataset(config_path: Path, dataset: str) -> tuple[dict[str, Any], dict[str, Any], Path, core.CanonicalBundle, torch.Tensor | None, Path]:
    config_data = read_json(config_path)
    datasets = config_data.get("datasets", {})
    if dataset not in datasets:
        raise KeyError(f"Dataset {dataset!r} is not configured. Available: {sorted(datasets)}")
    dataset_data = datasets[dataset]
    processed_dir = resolve_path(dataset_data["processed_dir"], config_path=config_path)
    bundle = core.load_mrdtr_processed_bundle(processed_dir, dataset)
    ddi = core.load_ddi_tensor(bundle)
    output_root = resolve_path(config_data.get("output_root", "outputs_editmed_cohort"), config_path=config_path)
    dataset_root = output_root / dataset
    dataset_root.mkdir(parents=True, exist_ok=True)
    manifest_path = dataset_root / "processed_data_manifest.json"
    if not manifest_path.exists():
        write_json(manifest_path, processed_data_manifest(processed_dir, dataset))
    write_json(
        dataset_root / "dataset_summary.json",
        {
            "dataset_name": bundle.dataset_name,
            "patient_count": len(bundle.patients),
            "vocabulary_sizes": bundle.vocabulary_sizes,
            "metadata": bundle.metadata,
            "ddi_path": bundle.ddi_path,
        },
    )
    return config_data, dataset_data, processed_dir, bundle, ddi, output_root


def command_train(args: argparse.Namespace) -> None:
    config_path = resolve_path(args.config)
    config_data, dataset_data, processed_dir, bundle, ddi, output_root = load_dataset(config_path, args.dataset)
    experiments = parse_experiments(args.experiments)
    seeds = parse_csv_ints(args.seeds)
    split = load_manifest_split(processed_dir, len(bundle.patients))
    for experiment in experiments:
        for seed in seeds:
            run_single(
                bundle=bundle,
                ddi=ddi,
                config_data=config_data,
                dataset_data=dataset_data,
                dataset=args.dataset,
                protocol="dataset_manifest",
                fold_label="fixed_split",
                split=split,
                experiment_name=experiment,
                seed=seed,
                output_root=output_root,
                force=args.force,
                resume=args.resume,
            )
    print(f"[summary] {aggregate_summaries(output_root)}")


def command_kfold(args: argparse.Namespace) -> None:
    config_path = resolve_path(args.config)
    config_data, dataset_data, _, bundle, ddi, output_root = load_dataset(config_path, args.dataset)
    experiments = parse_experiments(args.experiments)
    seeds = parse_csv_ints(args.seeds)
    if args.folds.strip().lower() == "all":
        folds = list(range(args.n_folds))
    else:
        folds = parse_csv_ints(args.folds)
    for fold in folds:
        split = make_cyclic_kfold_split(len(bundle.patients), fold, args.n_folds, args.split_seed)
        for experiment in experiments:
            for seed in seeds:
                run_single(
                    bundle=bundle,
                    ddi=ddi,
                    config_data=config_data,
                    dataset_data=dataset_data,
                    dataset=args.dataset,
                    protocol=f"patient_{args.n_folds}fold_cyclic",
                    fold_label=f"fold_{fold:02d}",
                    split=split,
                    experiment_name=experiment,
                    seed=seed,
                    output_root=output_root,
                    force=args.force,
                    resume=args.resume,
                )
        aggregate_summaries(output_root)
    print(f"[summary] {aggregate_summaries(output_root)}")


def synthetic_bundle() -> core.CanonicalBundle:
    rng = np.random.RandomState(1203)
    patients: list[core.CanonicalPatient] = []
    for patient_id in range(9):
        visits: list[core.CanonicalVisit] = []
        medication = set(rng.choice(8, size=3, replace=False).tolist())
        timestamp = 0.0
        for visit_id in range(3):
            if visit_id:
                medication.discard(int(rng.randint(0, 8)))
                medication.add(int(rng.randint(0, 8)))
            timestamp += float(rng.randint(10, 90))
            visits.append(
                core.CanonicalVisit(
                    admission_id=f"{patient_id}:{visit_id}",
                    diagnoses=sorted(set(rng.choice(8, size=3, replace=False).tolist())),
                    procedures=sorted(set(rng.choice(6, size=2, replace=False).tolist())),
                    medications=sorted(medication),
                    timestamp=str(timestamp),
                    gap_days=None if visit_id == 0 else float(timestamp - float(visits[-1].timestamp)),
                )
            )
        patients.append(core.CanonicalPatient(patient_id=str(patient_id), visits=visits))
    return core.CanonicalBundle(
        dataset_name="synthetic_smoke",
        patients=patients,
        vocab={
            "diag": [f"D{i}" for i in range(8)],
            "proc": [f"P{i}" for i in range(6)],
            "med": [f"M{i}" for i in range(8)],
        },
        metadata={"synthetic": True},
        ddi_path=None,
    )


def command_smoke(args: argparse.Namespace) -> None:
    torch.set_num_threads(1)
    output_root = resolve_path(args.output)
    if output_root.exists():
        shutil.rmtree(output_root)
    bundle = synthetic_bundle()
    split = core.mrdtr_official_split(len(bundle.patients))
    config = core.TrainingConfig(
        output_dir=str(output_root / "editmed_cohort"),
        device="cpu",
        batch_size=4,
        eval_batch_size=4,
        epochs=1,
        early_stopping_patience=1,
        # The model skips checkpoint selection until cohort warm-up ends.
        # Disable warm-up only for this one-epoch synthetic smoke test.
        cohort_warmup_epochs=0,
        embedding_dim=8,
        attention_heads=1,
        dropout=0.0,
        use_mixed_precision=False,
        calibration_scale_steps=3,
        calibration_bias_steps=3,
        calibration_refinement_rounds=1,
        bootstrap_repetitions=2,
        save_full_prediction_cache=True,
        cohort_top_pairs_per_relation=3,
    )
    variant = core.experiment_registry()["editmed_cohort"].variant
    core.train_fold_experiment(
        bundle=bundle,
        train_patient_ids=split["train"],
        validation_patient_ids=split["validation"],
        test_patient_ids=split["test"],
        variant=variant,
        seed=1203,
        config=config,
        ddi_adjacency=torch.zeros((8, 8), dtype=torch.float32),
        resume=False,
    )
    print(f"[smoke] passed: {output_root}")


def command_summarize(args: argparse.Namespace) -> None:
    output_root = resolve_path(args.output_root)
    print(aggregate_summaries(output_root))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="EDIT-Med training, evaluation, and synthetic smoke test")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="Run the fixed dataset split manifest")
    train.add_argument("--dataset", choices=SUPPORTED_DATASETS, required=True)
    train.add_argument("--config", default=str(SCRIPT_DIR / "config.json"))
    train.add_argument("--experiments", default="main")
    train.add_argument("--seeds", default="1203")
    train.add_argument("--force", action="store_true")
    train.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    train.set_defaults(function=command_train)

    # Cross-validation is intentionally disabled in the final protocol.
    # Uncertainty is estimated with the shared 10 x 80% patient bootstrap.

    smoke = subparsers.add_parser("smoke", help="Run a one-epoch synthetic integration test")
    smoke.add_argument("--output", default=str(SCRIPT_DIR / "_smoke_output"))
    smoke.set_defaults(function=command_smoke)

    summarize = subparsers.add_parser("summarize", help="Aggregate all completed test summaries")
    summarize.add_argument("--output-root", default="outputs_editmed_cohort")
    summarize.set_defaults(function=command_summarize)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
