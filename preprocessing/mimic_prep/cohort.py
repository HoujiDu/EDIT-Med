"""Shared patient cohort, visit records, and the fixed patient-level split."""
from __future__ import annotations

import hashlib
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Mapping

import numpy as np
from typing import Sequence

from benchmark_vocab import Voc

from .config import DatasetPolicy
from .io_utils import describe
from .codes import rank_tokens, stable_patient_subset
from .extraction import Admission, VisitCandidate

@dataclass
class SharedCohort:
    source_name: str
    patients: dict[int, list[VisitCandidate]]
    diagnosis_words: list[str]
    procedure_words: list[str]
    medication_words_atc3: list[str]
    medication_words_atc4: list[str]
    report: dict[str, Any]


# =============================================================================
# Shared-cohort construction
# =============================================================================

def build_shared_cohort(
    *,
    admissions: Sequence[Admission],
    diagnoses: Mapping[int, set[str]],
    procedures: Mapping[int, set[str]],
    medications_atc3: Mapping[int, set[str]],
    medications_atc4: Mapping[int, set[str]],
    policy: DatasetPolicy,
    source_name: str,
    extraction_report: dict[str, Any],
) -> SharedCohort:
    stage: dict[str, Any] = {}
    preliminary: list[VisitCandidate] = []
    missing_diag = 0
    missing_proc = 0
    missing_atc3 = 0
    missing_atc4 = 0

    for admission in admissions:
        diag = set(diagnoses.get(admission.hadm_id, set()))
        proc = set(procedures.get(admission.hadm_id, set()))
        meds3 = set(medications_atc3.get(admission.hadm_id, set()))
        meds4 = set(medications_atc4.get(admission.hadm_id, set()))

        if policy.require_diagnosis and not diag:
            missing_diag += 1
            continue
        if policy.require_procedure and not proc:
            missing_proc += 1
            continue
        if policy.require_atc3_medication and not meds3:
            missing_atc3 += 1
            continue
        if policy.require_atc4_medication and not meds4:
            missing_atc4 += 1
            continue

        preliminary.append(
            VisitCandidate(
                subject_id=admission.subject_id,
                hadm_id=admission.hadm_id,
                admittime=admission.admittime,
                diagnoses=diag,
                procedures=proc,
                medications_atc3=meds3,
                medications_atc4=meds4,
            )
        )

    stage.update(
        {
            "candidate_admissions": len(admissions),
            "removed_missing_diagnosis": missing_diag,
            "removed_missing_procedure_after_prior_filters": missing_proc,
            "removed_missing_atc3_after_prior_filters": missing_atc3,
            "removed_missing_atc4_after_prior_filters": missing_atc4,
            "preliminary_complete_visits": len(preliminary),
        }
    )
    if not preliminary:
        raise RuntimeError(f"{source_name}: no complete visits survived")

    diag_frequency = Counter()
    proc_frequency = Counter()
    med3_frequency = Counter()
    med4_frequency = Counter()
    for visit in preliminary:
        diag_frequency.update(visit.diagnoses)
        proc_frequency.update(visit.procedures)
        med3_frequency.update(visit.medications_atc3)
        med4_frequency.update(visit.medications_atc4)

    diagnosis_words = rank_tokens(
        diag_frequency,
        top_k=policy.diagnosis_top_k,
        minimum_frequency=policy.diagnosis_min_visit_frequency,
    )
    procedure_words = rank_tokens(
        proc_frequency,
        top_k=policy.procedure_top_k,
        minimum_frequency=policy.procedure_min_visit_frequency,
    )
    medication_words_atc3 = rank_tokens(
        med3_frequency,
        top_k=0,
        minimum_frequency=policy.medication_min_visit_frequency_atc3,
    )
    medication_words_atc4 = rank_tokens(
        med4_frequency,
        top_k=0,
        minimum_frequency=policy.medication_min_visit_frequency_atc4,
    )

    allowed_diag = set(diagnosis_words)
    allowed_proc = set(procedure_words)
    allowed_med3 = set(medication_words_atc3)
    allowed_med4 = set(medication_words_atc4)
    stage["selected_vocab_before_patient_filter"] = {
        "diagnosis": len(allowed_diag),
        "procedure": len(allowed_proc),
        "atc3": len(allowed_med3),
        "atc4": len(allowed_med4),
    }

    filtered: list[VisitCandidate] = []
    removed_after_vocab = 0
    for visit in preliminary:
        diag = visit.diagnoses & allowed_diag
        proc = visit.procedures & allowed_proc
        meds3 = visit.medications_atc3 & allowed_med3
        meds4 = visit.medications_atc4 & allowed_med4
        if (
            (policy.require_diagnosis and not diag)
            or (policy.require_procedure and not proc)
            or (policy.require_atc3_medication and not meds3)
            or (policy.require_atc4_medication and not meds4)
        ):
            removed_after_vocab += 1
            continue
        filtered.append(
            VisitCandidate(
                subject_id=visit.subject_id,
                hadm_id=visit.hadm_id,
                admittime=visit.admittime,
                diagnoses=diag,
                procedures=proc,
                medications_atc3=meds3,
                medications_atc4=meds4,
            )
        )
    stage["visits_removed_after_vocabulary_filter"] = removed_after_vocab
    stage["visits_after_vocabulary_filter"] = len(filtered)

    by_patient: dict[int, list[VisitCandidate]] = defaultdict(list)
    for visit in filtered:
        by_patient[visit.subject_id].append(visit)

    retained: dict[int, list[VisitCandidate]] = {}
    removed_short_patients = 0
    removed_short_visits = 0
    truncated_patients = 0
    truncated_visits = 0
    pre_truncation_visit_counts: list[int] = []

    for subject_id, visits in by_patient.items():
        visits = sorted(visits, key=lambda item: (item.admittime, item.hadm_id))
        pre_truncation_visit_counts.append(len(visits))
        if len(visits) < int(policy.minimum_valid_visits):
            removed_short_patients += 1
            removed_short_visits += len(visits)
            continue
        if (
            policy.maximum_visits_per_patient is not None
            and len(visits) > int(policy.maximum_visits_per_patient)
        ):
            truncated_patients += 1
            truncated_visits += len(visits) - int(policy.maximum_visits_per_patient)
            visits = visits[-int(policy.maximum_visits_per_patient) :]
        retained[subject_id] = visits

    selected_patient_ids = stable_patient_subset(
        list(retained),
        policy.maximum_patients,
        policy.patient_subset_seed,
    )
    excluded_by_cap = len(retained) - len(selected_patient_ids)
    retained = {
        subject_id: retained[subject_id]
        for subject_id in selected_patient_ids
    }

    # Final vocabulary cleanup after every patient/history filter.
    final_diag_frequency = Counter()
    final_proc_frequency = Counter()
    final_med3_frequency = Counter()
    final_med4_frequency = Counter()
    for visits in retained.values():
        for visit in visits:
            final_diag_frequency.update(visit.diagnoses)
            final_proc_frequency.update(visit.procedures)
            final_med3_frequency.update(visit.medications_atc3)
            final_med4_frequency.update(visit.medications_atc4)

    final_diag_words = rank_tokens(
        final_diag_frequency, top_k=policy.diagnosis_top_k, minimum_frequency=1
    )
    final_proc_words = rank_tokens(
        final_proc_frequency, top_k=policy.procedure_top_k, minimum_frequency=1
    )
    final_med3_words = rank_tokens(
        final_med3_frequency, top_k=0, minimum_frequency=1
    )
    final_med4_words = rank_tokens(
        final_med4_frequency, top_k=0, minimum_frequency=1
    )

    stage.update(
        {
            "patients_removed_for_insufficient_final_visits": removed_short_patients,
            "visits_removed_with_short_patients": removed_short_visits,
            "pre_truncation_visits_per_patient": describe(
                pre_truncation_visit_counts
            ),
            "maximum_visits_per_patient": policy.maximum_visits_per_patient,
            "patients_truncated": truncated_patients,
            "visits_removed_by_history_truncation": truncated_visits,
            "maximum_patients": policy.maximum_patients,
            "patients_excluded_by_deterministic_cap": excluded_by_cap,
            "final_patients": len(retained),
            "final_visits": sum(len(visits) for visits in retained.values()),
            "final_vocabulary_sizes": {
                "diagnosis": len(final_diag_words),
                "procedure": len(final_proc_words),
                "atc3": len(final_med3_words),
                "atc4": len(final_med4_words),
            },
        }
    )

    return SharedCohort(
        source_name=source_name,
        patients=retained,
        diagnosis_words=final_diag_words,
        procedure_words=final_proc_words,
        medication_words_atc3=final_med3_words,
        medication_words_atc4=final_med4_words,
        report={
            "source_dataset": source_name,
            "policy": asdict(policy),
            "extraction": extraction_report,
            "stages": stage,
            "same_patients_visits_for_atc3_atc4": True,
        },
    )


# =============================================================================
# Records, split, graph, and DDI
# =============================================================================

def build_records(
    cohort: SharedCohort,
    *,
    level: str,
    split_seed: int,
) -> tuple[
    dict[str, Voc],
    list[list[list[Any]]],
    list[int],
    list[list[int]],
]:
    diag_voc, proc_voc, med_voc = Voc(), Voc(), Voc()
    diag_voc.add_sentence(cohort.diagnosis_words)
    proc_voc.add_sentence(cohort.procedure_words)
    med_words = (
        cohort.medication_words_atc3
        if level == "atc3"
        else cohort.medication_words_atc4
    )
    med_voc.add_sentence(med_words)

    patient_ids = sorted(cohort.patients)
    rng = random.Random(int(split_seed))
    rng.shuffle(patient_ids)

    records: list[list[list[Any]]] = []
    admission_ids: list[list[int]] = []
    for subject_id in patient_ids:
        visits = cohort.patients[subject_id]
        first_time = visits[0].admittime
        patient_record: list[list[Any]] = []
        patient_hadm: list[int] = []

        for visit in visits:
            medication_codes = (
                visit.medications_atc3
                if level == "atc3"
                else visit.medications_atc4
            )
            patient_record.append(
                [
                    sorted(diag_voc.word2idx[token] for token in visit.diagnoses),
                    sorted(proc_voc.word2idx[token] for token in visit.procedures),
                    sorted(med_voc.word2idx[token] for token in medication_codes),
                    max(int((visit.admittime - first_time).days), 0),
                ]
            )
            patient_hadm.append(visit.hadm_id)

        records.append(patient_record)
        admission_ids.append(patient_hadm)

    return (
        {"diag_voc": diag_voc, "pro_voc": proc_voc, "med_voc": med_voc},
        records,
        patient_ids,
        admission_ids,
    )


def make_split(patient_count: int) -> dict[str, list[int]]:
    """Contiguous 4:1:1 split after the patient order was shuffled once."""
    train_end = int(patient_count * 2 / 3)
    remaining = patient_count - train_end
    test_count = int(remaining / 2)
    test_end = train_end + test_count
    return {
        "train_indices": list(range(0, train_end)),
        "test_indices": list(range(train_end, test_end)),
        "validation_indices": list(range(test_end, patient_count)),
    }


def make_tenfold(patient_count: int, seed: int) -> list[int]:
    indices = np.arange(patient_count, dtype=np.int64)
    rng = np.random.RandomState(int(seed))
    rng.shuffle(indices)
    assignment = np.empty(patient_count, dtype=np.int64)
    for position, patient_index in enumerate(indices):
        assignment[int(patient_index)] = position % 10
    return assignment.tolist()


def cohort_identity_hash(
    patient_ids: Sequence[int],
    admission_ids: Sequence[Sequence[int]],
) -> str:
    digest = hashlib.sha256()
    for patient_id, hadm_ids in zip(patient_ids, admission_ids):
        digest.update(f"P:{int(patient_id)}\n".encode("utf-8"))
        for hadm_id in hadm_ids:
            digest.update(f"V:{int(hadm_id)}\n".encode("utf-8"))
    return digest.hexdigest()
