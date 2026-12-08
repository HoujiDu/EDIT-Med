"""Dataset statistics, audits, and cross-dataset consistency checks."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from typing import Sequence

from benchmark_vocab import Voc

from .io_utils import describe, load_pickle, save_json
from .codes import ordered_words

def records_statistics(
    records: Sequence[Sequence[Sequence[Any]]],
    vocab: Mapping[str, Voc],
) -> dict[str, Any]:
    visit_counts: list[int] = []
    diagnosis_counts: list[int] = []
    procedure_counts: list[int] = []
    medication_counts: list[int] = []
    final_medication_counts: list[int] = []
    gap_days: list[int] = []
    keep_counts: list[int] = []
    add_counts: list[int] = []
    remove_counts: list[int] = []
    no_change_count = 0
    transition_count = 0

    for patient in records:
        visit_counts.append(len(patient))
        final_medication_counts.append(len(patient[-1][2]))
        for visit in patient:
            diagnosis_counts.append(len(visit[0]))
            procedure_counts.append(len(visit[1]))
            medication_counts.append(len(visit[2]))
        for previous, current in zip(patient[:-1], patient[1:]):
            previous_med = set(previous[2])
            current_med = set(current[2])
            keep = len(previous_med & current_med)
            add = len(current_med - previous_med)
            remove = len(previous_med - current_med)
            keep_counts.append(keep)
            add_counts.append(add)
            remove_counts.append(remove)
            gap_days.append(max(int(current[3]) - int(previous[3]), 0))
            transition_count += 1
            no_change_count += int(add == 0 and remove == 0)

    return {
        "patient_count": len(records),
        "visit_count": sum(visit_counts),
        "final_only_example_count": len(records),
        "vocabulary_sizes": {
            "diagnosis": len(vocab["diag_voc"].idx2word),
            "procedure": len(vocab["pro_voc"].idx2word),
            "medication": len(vocab["med_voc"].idx2word),
        },
        "visits_per_patient": describe(visit_counts),
        "diagnoses_per_visit": describe(diagnosis_counts),
        "procedures_per_visit": describe(procedure_counts),
        "medications_per_visit": describe(medication_counts),
        "final_visit_medications": describe(final_medication_counts),
        "adjacent_gap_days": describe(gap_days),
        "adjacent_keep_count": describe(keep_counts),
        "adjacent_add_count": describe(add_counts),
        "adjacent_remove_count": describe(remove_counts),
        "adjacent_transition_count": transition_count,
        "adjacent_no_change_count": no_change_count,
        "adjacent_no_change_rate": no_change_count / max(transition_count, 1),
    }


# =============================================================================
# Export and validation
# =============================================================================

def audit_dataset(directory: Path, primary_ddi_max_density: float = 0.30) -> dict[str, Any]:
    records = load_pickle(directory / "records_final.pkl")
    vocab = load_pickle(directory / "voc_final.pkl")
    ddi = np.asarray(load_pickle(directory / "ddi_A_final.pkl"))
    ehr_primary = np.asarray(load_pickle(directory / "ehr_adj_final.pkl"))
    ehr_weighted = np.asarray(load_pickle(directory / "ehr_adj_num_final.pkl"))

    diag_size = len(vocab["diag_voc"].idx2word)
    proc_size = len(vocab["pro_voc"].idx2word)
    med_size = len(vocab["med_voc"].idx2word)
    errors: list[str] = []
    warnings: list[str] = []

    required_explicit = [
        "ehr_binary_train.pkl",
        "ehr_weighted_train.pkl",
        "ehr_binary_full.pkl",
        "ehr_weighted_full.pkl",
        "ddi_all.pkl",
        "ddi_common_head40_audit.pkl",
        "resource_semantics.json",
        "split_manifest.json",
    ]
    for name in required_explicit:
        if not (directory / name).exists():
            errors.append(f"missing explicit resource: {name}")

    for patient_index, patient in enumerate(records):
        if len(patient) < 2:
            errors.append(f"patient {patient_index} has fewer than 2 visits")
        previous_time = -1
        for visit_index, visit in enumerate(patient):
            if len(visit) != 4:
                errors.append(f"patient {patient_index} visit {visit_index} length != 4")
                continue
            diagnoses, procedures, medications, timestamp = visit
            if not diagnoses or not procedures or not medications:
                errors.append(f"patient {patient_index} visit {visit_index} has empty modality")
            if len(diagnoses) != len(set(diagnoses)):
                errors.append("duplicate diagnosis IDs within visit")
            if len(procedures) != len(set(procedures)):
                errors.append("duplicate procedure IDs within visit")
            if len(medications) != len(set(medications)):
                errors.append("duplicate medication IDs within visit")
            if any(int(value) < 0 or int(value) >= diag_size for value in diagnoses):
                errors.append("diagnosis ID out of range")
            if any(int(value) < 0 or int(value) >= proc_size for value in procedures):
                errors.append("procedure ID out of range")
            if any(int(value) < 0 or int(value) >= med_size for value in medications):
                errors.append("medication ID out of range")
            if int(timestamp) < previous_time:
                errors.append("non-monotonic patient time")
            previous_time = int(timestamp)

    expected_shape = (med_size, med_size)
    for name, matrix in [
        ("ddi_A_final.pkl", ddi),
        ("ehr_adj_final.pkl", ehr_primary),
        ("ehr_adj_num_final.pkl", ehr_weighted),
    ]:
        if matrix.shape != expected_shape:
            errors.append(f"{name} shape {matrix.shape} != {expected_shape}")
        if not np.array_equal(matrix, matrix.T):
            errors.append(f"{name} is not symmetric")
        if not np.isfinite(matrix).all():
            errors.append(f"{name} contains non-finite values")

    possible_edges = med_size * (med_size - 1) // 2
    ddi_edges = int(np.triu(ddi > 0, k=1).sum())
    ddi_density = ddi_edges / max(possible_edges, 1)
    if ddi_density > float(primary_ddi_max_density):
        errors.append(
            f"primary DDI density {ddi_density:.4f} exceeds configured maximum "
            f"{float(primary_ddi_max_density):.4f}; likely dense all-DDI was mislabeled"
        )

    is_mimiciii = directory.name.startswith("mimiciii")
    is_mimiciv = directory.name.startswith("mimiciv")
    if is_mimiciii:
        if float(ehr_primary.max(initial=0)) <= 1.0:
            errors.append("MIMIC-III primary EHR graph must be weighted full-cohort counts")
        if not np.array_equal(ehr_primary, ehr_weighted):
            errors.append("MIMIC-III primary and weighted EHR aliases differ")
    elif is_mimiciv:
        unique_primary = set(np.unique(ehr_primary).tolist())
        if not unique_primary.issubset({0, 1}):
            errors.append("MIMIC-IV primary EHR graph must be binary")
        if float(ehr_weighted.max(initial=0)) <= 1.0:
            warnings.append("MIMIC-IV weighted graph has max <= 1; synthetic data may be tiny")

    split_payload = json.loads((directory / "split_manifest.json").read_text(encoding="utf-8"))
    all_indices = (
        split_payload.get("train_indices", [])
        + split_payload.get("test_indices", [])
        + split_payload.get("validation_indices", [])
    )
    if sorted(all_indices) != list(range(len(records))):
        errors.append("split manifest does not cover every patient exactly once")
    if "tenfold_assignment" in split_payload:
        errors.append("tenfold_assignment exists although final protocol disables cross-validation")

    medication_words = ordered_words(vocab["med_voc"])
    result = {
        "passed": not errors,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "first_errors": errors[:30],
        "warnings": warnings[:30],
        "patient_count": len(records),
        "visit_count": sum(len(patient) for patient in records),
        "vocabulary_sizes": [diag_size, proc_size, med_size],
        "medication_code_length_distribution": dict(
            sorted(Counter(map(len, medication_words)).items())
        ),
        "ddi_shape": list(ddi.shape),
        "ddi_undirected_edges": ddi_edges,
        "ddi_density": ddi_density,
        "ehr_primary_shape": list(ehr_primary.shape),
        "ehr_primary_dtype": str(ehr_primary.dtype),
        "ehr_primary_max": float(ehr_primary.max(initial=0)),
        "ehr_weighted_max": float(ehr_weighted.max(initial=0)),
    }
    if errors:
        raise RuntimeError(
            f"Audit failed for {directory}:\n"
            + "\n".join(f"- {error}" for error in errors[:30])
        )
    return result


def crosscheck_outputs(output_root: Path) -> dict[str, Any]:
    expected = [
        "mimiciii_atc3",
        "mimiciii_atc4",
        "mimiciv22_atc3",
        "mimiciv22_atc4",
    ]
    reports = {}
    failures = []

    for name in expected:
        report_path = output_root / name / "processing_report.json"
        split_path = output_root / name / "split_manifest.json"
        audit_path = output_root / name / "audit_report.json"
        if not report_path.exists() or not split_path.exists() or not audit_path.exists():
            failures.append(f"Missing generated dataset or report: {name}")
            continue
        reports[name] = {
            "report": json.loads(report_path.read_text(encoding="utf-8")),
            "split": json.loads(split_path.read_text(encoding="utf-8")),
            "audit": json.loads(audit_path.read_text(encoding="utf-8")),
        }
        if not reports[name]["audit"].get("passed", False):
            failures.append(f"Audit did not pass: {name}")

    for left, right in [
        ("mimiciii_atc3", "mimiciii_atc4"),
        ("mimiciv22_atc3", "mimiciv22_atc4"),
    ]:
        if left not in reports or right not in reports:
            continue
        if (
            reports[left]["report"]["cohort_identity_sha256"]
            != reports[right]["report"]["cohort_identity_sha256"]
        ):
            failures.append(f"Cohort mismatch: {left} vs {right}")
        for key in ["train_indices", "test_indices", "validation_indices"]:
            if reports[left]["split"][key] != reports[right]["split"][key]:
                failures.append(f"Split mismatch ({key}): {left} vs {right}")

    result = {
        "passed": not failures,
        "failures": failures,
        "datasets": {
            name: {
                "statistics": value["report"]["statistics"],
                "cohort_identity_sha256": value["report"][
                    "cohort_identity_sha256"
                ],
            }
            for name, value in reports.items()
        },
    }
    save_json(output_root / "four_dataset_crosscheck.json", result)
    return result
