"""Exporting the four benchmark datasets and their registry."""
from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from benchmark_vocab import Voc

from .config import Config
from .io_utils import (
    create_zip,
    file_identity,
    log,
    prepare_dir,
    save_json,
    save_pickle,
    sha256,
)
from .resources import Resources
from .extraction import extract_source
from .cohort import (
    SharedCohort,
    build_records,
    build_shared_cohort,
    cohort_identity_hash,
    make_split,
)
from .graphs import build_ddi_matrices, build_ehr_graph
from .audit import audit_dataset, records_statistics

def export_dataset(
    *,
    config: Config,
    config_path: Path,
    source_short_name: str,
    source_paths: Mapping[str, Path],
    cohort: SharedCohort,
    level: str,
    vocab: dict[str, Voc],
    records: list[list[list[Any]]],
    patient_ids: list[int],
    admission_ids: list[list[int]],
    split: dict[str, list[int]],
) -> Path:
    dataset_name = f"{source_short_name}_{level}"
    output_dir = Path(config.paths.output_root) / dataset_name
    prepare_dir(output_dir)

    medication_size = len(vocab["med_voc"].idx2word)
    train_binary, train_counts = build_ehr_graph(
        records, medication_size, split["train_indices"]
    )
    full_binary, full_counts = build_ehr_graph(
        records, medication_size, list(range(len(records)))
    )

    # Public MR-DTR MIMIC-III preprocessing creates float64 weighted counts;
    # MIMIC-IV stores both a binary graph and a weighted count graph.
    train_counts_official = train_counts.astype(np.float64)
    full_counts_official = full_counts.astype(np.float64)

    ddi_matrices, ddi_report = build_ddi_matrices(
        records=records,
        med_voc=vocab["med_voc"],
        level=level,
        drug_atc_path=Path(config.paths.drug_atc),
        drug_ddi_path=Path(config.paths.drug_ddi),
        official_tail_k=config.output.official_ddi_tail_k,
    )

    save_pickle(output_dir / "records_final.pkl", records)
    save_pickle(output_dir / "voc_final.pkl", vocab)

    # Explicit DDI semantics.
    save_pickle(output_dir / "ddi_A_final.pkl", ddi_matrices["official_tail"])
    save_pickle(output_dir / "ddi_all.pkl", ddi_matrices["all"])
    save_pickle(
        output_dir / "ddi_common_head40_audit.pkl",
        ddi_matrices["common_head"],
    )

    # Explicit graph semantics; no caller has to infer meaning from a legacy name.
    save_pickle(output_dir / "ehr_binary_train.pkl", train_binary)
    save_pickle(output_dir / "ehr_weighted_train.pkl", train_counts_official)
    save_pickle(output_dir / "ehr_binary_full.pkl", full_binary)
    save_pickle(output_dir / "ehr_weighted_full.pkl", full_counts_official)

    if source_short_name == "mimiciii":
        primary_ehr = full_counts_official
        primary_semantics = "weighted full-cohort medication co-occurrence counts"
    elif source_short_name == "mimiciv22":
        primary_ehr = full_binary
        primary_semantics = "binary full-cohort medication co-occurrence graph"
    else:
        raise ValueError(source_short_name)

    save_pickle(output_dir / "ehr_adj_final.pkl", primary_ehr)
    save_pickle(output_dir / "ehr_adj_num_final.pkl", full_counts_official)

    if config.output.save_source_ids:
        save_pickle(output_dir / "patient_ids.pkl", patient_ids)
        save_pickle(output_dir / "admission_ids.pkl", admission_ids)

    split_manifest = {
        "dataset_name": dataset_name,
        "source_dataset": cohort.source_name,
        "task_policy": config.output.task_policy,
        "split_protocol": config.output.split_protocol,
        "cross_validation": False,
        "patient_order": (
            "subject IDs sorted, deterministically shuffled once with split seed, "
            "then contiguous 4:1:1 split; official contiguous loaders see the same split"
        ),
        "cohort_identity_sha256": cohort_identity_hash(patient_ids, admission_ids),
        **split,
    }
    seed = (
        config.mimiciii.split_seed
        if source_short_name == "mimiciii"
        else config.mimiciv.split_seed
    )
    split_manifest["seed"] = int(seed)
    if config.output.build_tenfold_assignment:
        raise ValueError("Final protocol forbids tenfold assignment")
    save_json(output_dir / "split_manifest.json", split_manifest)

    resource_semantics = {
        "dataset_name": dataset_name,
        "records_final.pkl": "shared patient longitudinal records; final-only task",
        "voc_final.pkl": "shared diagnosis/procedure/medication vocabulary",
        "ddi_A_final.pkl": (
            "official sparse DDI: Side Effect Name counts sorted descending, "
            f"tail {config.output.official_ddi_tail_k} types selected"
        ),
        "ddi_all.pkl": "all mapped DDI rows; audit and supplemental evaluation only",
        "ddi_common_head40_audit.pkl": (
            "most frequent DDI types; audit only; never use as primary training DDI"
        ),
        "ehr_binary_train.pkl": "binary medication graph from training patients only",
        "ehr_weighted_train.pkl": "weighted medication graph from training patients only",
        "ehr_binary_full.pkl": "binary medication graph from the full fixed cohort",
        "ehr_weighted_full.pkl": "weighted medication graph from the full fixed cohort",
        "ehr_adj_final.pkl": primary_semantics + "; public MR-DTR legacy alias",
        "ehr_adj_num_final.pkl": (
            "weighted full-cohort medication co-occurrence counts; public legacy alias"
        ),
        "official_implementation_note": (
            "full-cohort graph aliases intentionally reproduce public MR-DTR preprocessing; "
            "strict train-only alternatives remain available under explicit names"
        ),
    }
    save_json(output_dir / "resource_semantics.json", resource_semantics)

    if source_short_name == "mimiciv22" and config.output.create_mimiciv_legacy_aliases:
        shutil.copy2(output_dir / "records_final.pkl", output_dir / "records_final_4.pkl")
        shutil.copy2(output_dir / "voc_final.pkl", output_dir / "voc_final_4.pkl")
        shutil.copy2(output_dir / "ddi_A_final.pkl", output_dir / "ddi_A_final_4.pkl")
        shutil.copy2(output_dir / "ehr_adj_final.pkl", output_dir / "ehr_adj_final_4.pkl")
        shutil.copy2(
            output_dir / "ehr_adj_num_final.pkl",
            output_dir / "ehr_adj_num_final_4.pkl",
        )

    shutil.copy2(
        Path(__file__).resolve().parents[1] / "benchmark_vocab.py",
        output_dir / "benchmark_vocab.py",
    )
    shutil.copy2(config_path, output_dir / "processing_config.json")

    statistics = records_statistics(records, vocab)
    raw_identity = {
        name: file_identity(path, config.output.hash_raw_mimic_files)
        for name, path in source_paths.items()
    }
    graph_report = {
        "primary_legacy_alias_semantics": primary_semantics,
        "train_binary": {
            "undirected_edges": int(np.triu(train_binary > 0, k=1).sum()),
            "density": float(
                np.triu(train_binary > 0, k=1).sum()
                / max(medication_size * (medication_size - 1) / 2, 1)
            ),
        },
        "train_weighted": {
            "maximum": float(train_counts_official.max(initial=0)),
            "sum": float(train_counts_official.sum()),
            "nonzero": int(np.count_nonzero(train_counts_official)),
        },
        "full_binary": {
            "undirected_edges": int(np.triu(full_binary > 0, k=1).sum()),
            "density": float(
                np.triu(full_binary > 0, k=1).sum()
                / max(medication_size * (medication_size - 1) / 2, 1)
            ),
        },
        "full_weighted": {
            "maximum": float(full_counts_official.max(initial=0)),
            "sum": float(full_counts_official.sum()),
            "nonzero": int(np.count_nonzero(full_counts_official)),
        },
    }
    report = {
        "dataset_name": dataset_name,
        "source_dataset": cohort.source_name,
        "medication_level": level,
        "task_policy": config.output.task_policy,
        "same_source_cohort_across_atc_levels": True,
        "cohort_identity_sha256": split_manifest["cohort_identity_sha256"],
        "statistics": statistics,
        "shared_cohort_processing": cohort.report,
        "ddi": ddi_report,
        "ehr_graph": graph_report,
        "resource_semantics": resource_semantics,
        "raw_file_identity": raw_identity,
    }
    save_json(output_dir / "processing_report.json", report)

    dataset_contract = {
        "dataset_name": dataset_name,
        "task": "final visit prescription prediction",
        "information_boundary": "D_1:T, P_1:T, M_1:T-1 -> M_T",
        "patient_level_split": True,
        "split_seed": int(seed),
        "cross_validation": False,
        "bootstrap": {
            "repetitions": 10,
            "sample_fraction": 0.8,
            "with_replacement": True,
            "seed": 1203,
        },
        "primary_metrics": [
            "jaccard", "prauc", "precision", "recall", "f1", "ddi_rate"
        ],
        "cohort_identity_sha256": split_manifest["cohort_identity_sha256"],
    }
    save_json(output_dir / "dataset_contract.json", dataset_contract)

    audit = audit_dataset(
        output_dir,
        primary_ddi_max_density=config.output.primary_ddi_max_density,
    )
    save_json(output_dir / "audit_report.json", audit)

    artifacts = {}
    for artifact_path in sorted(output_dir.iterdir()):
        if artifact_path.is_file():
            artifacts[artifact_path.name] = {
                "bytes": artifact_path.stat().st_size,
                "sha256": sha256(artifact_path),
            }
    save_json(output_dir / "artifact_manifest.json", artifacts)

    if config.output.create_upload_zip:
        zip_path = create_zip(output_dir)
        log(
            f"{dataset_name}: created {zip_path.name} "
            f"({zip_path.stat().st_size / 1024**2:.1f} MiB)"
        )
    return output_dir


def build_source(
    config: Config,
    config_path: Path,
    resources: Resources,
    source: str,
) -> list[Path]:
    (
        admissions,
        diagnoses,
        procedures,
        medications_atc3,
        medications_atc4,
        extraction_report,
        source_paths,
        policy,
        source_name,
        short_name,
    ) = extract_source(config, resources, source)

    cohort = build_shared_cohort(
        admissions=admissions,
        diagnoses=diagnoses,
        procedures=procedures,
        medications_atc3=medications_atc3,
        medications_atc4=medications_atc4,
        policy=policy,
        source_name=source_name,
        extraction_report=extraction_report,
    )

    output_root = Path(config.paths.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    save_json(
        output_root / f"{short_name}_shared_cohort.json",
        {
            "source_dataset": source_name,
            "same_patients_visits_for_atc3_atc4": True,
            "report": cohort.report,
        },
    )

    split = make_split(len(cohort.patients))
    outputs = []
    expected_hash = None

    for level in ["atc3", "atc4"]:
        vocab, records, patient_ids, admission_ids = build_records(
            cohort,
            level=level,
            split_seed=policy.split_seed,
        )
        identity = cohort_identity_hash(patient_ids, admission_ids)
        if expected_hash is None:
            expected_hash = identity
        elif identity != expected_hash:
            raise RuntimeError(
                f"{source_name}: ATC3 and ATC4 cohort identity mismatch"
            )

        outputs.append(
            export_dataset(
                config=config,
                config_path=config_path,
                source_short_name=short_name,
                source_paths=source_paths,
                cohort=cohort,
                level=level,
                vocab=vocab,
                records=records,
                patient_ids=patient_ids,
                admission_ids=admission_ids,
                split=split,
            )
        )
    return outputs


# =============================================================================
# Cross-check and CLI
# =============================================================================

def resource_check(config: Config) -> dict[str, Any]:
    items = {
        "mimiciii_root": Path(config.paths.mimiciii_root),
        "mimiciv_root": Path(config.paths.mimiciv_root),
        "ndc_to_rxnorm": Path(config.paths.ndc_to_rxnorm),
        "rxnorm_to_atc": Path(config.paths.rxnorm_to_atc),
        "structure_atc3": Path(config.paths.structure_atc3),
        "structure_atc4": Path(config.paths.structure_atc4),
        "drug_atc": Path(config.paths.drug_atc),
        "drug_ddi": Path(config.paths.drug_ddi),
    }
    report = {"items": {}, "errors": []}
    for name, path in items.items():
        item = {
            "path": str(path),
            "exists": path.exists(),
            "is_file": path.is_file(),
            "is_dir": path.is_dir(),
        }
        if path.is_file():
            item["bytes"] = path.stat().st_size
            item["sha256"] = sha256(path)
        report["items"][name] = item
        if not path.exists():
            report["errors"].append(f"Missing {name}: {path}")
    return report


def build_registry(output_root: Path) -> Path:
    datasets = []
    for directory in sorted(output_root.iterdir()):
        if not directory.is_dir():
            continue
        report_path = directory / "processing_report.json"
        if not report_path.exists():
            continue
        report = json.loads(report_path.read_text(encoding="utf-8"))
        datasets.append(
            {
                "dataset_name": report["dataset_name"],
                "source_dataset": report["source_dataset"],
                "medication_level": report["medication_level"],
                "patient_count": report["statistics"]["patient_count"],
                "visit_count": report["statistics"]["visit_count"],
                "vocabulary_sizes": report["statistics"]["vocabulary_sizes"],
                "cohort_identity_sha256": report["cohort_identity_sha256"],
                "directory": directory.name,
            }
        )
    path = output_root / "dataset_registry.json"
    save_json(
        path,
        {"generated_at": datetime.now().isoformat(), "datasets": datasets},
    )
    return path
