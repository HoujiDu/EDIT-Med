"""Reading admissions, diagnoses, procedures, and prescriptions from MIMIC-III/IV."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .config import Config, DatasetPolicy
from .io_utils import find_table, log
from .codes import atc3, atc4, ndc_variants, normalize_icd
from .resources import Resources, map_ndc_to_full_atc

# =============================================================================
# Source extraction
# =============================================================================

@dataclass
class Admission:
    subject_id: int
    hadm_id: int
    admittime: pd.Timestamp
    dischtime: pd.Timestamp | None


@dataclass
class VisitCandidate:
    subject_id: int
    hadm_id: int
    admittime: pd.Timestamp
    diagnoses: set[str]
    procedures: set[str]
    medications_atc3: set[str]
    medications_atc4: set[str]


def _extract_admissions_mimiciii(
    path: Path,
    policy: DatasetPolicy,
) -> tuple[list[Admission], set[int], dict[str, Any]]:
    frame = pd.read_csv(
        path,
        usecols=lambda column: str(column).upper()
        in {"SUBJECT_ID", "HADM_ID", "ADMITTIME", "DISCHTIME"},
        low_memory=False,
    )
    frame.columns = [str(column).upper() for column in frame.columns]
    frame["ADMITTIME"] = pd.to_datetime(frame["ADMITTIME"], errors="coerce")
    if "DISCHTIME" in frame.columns:
        frame["DISCHTIME"] = pd.to_datetime(frame["DISCHTIME"], errors="coerce")
    else:
        frame["DISCHTIME"] = pd.NaT

    raw_rows = len(frame)
    frame = frame.dropna(subset=["SUBJECT_ID", "HADM_ID", "ADMITTIME"])
    frame = frame.drop_duplicates(subset=["HADM_ID"], keep="first")

    if policy.remove_nonpositive_length_of_stay:
        valid = frame["DISCHTIME"].isna() | (
            frame["DISCHTIME"] >= frame["ADMITTIME"]
        )
        removed_bad_los = int((~valid).sum())
        frame = frame[valid].copy()
    else:
        removed_bad_los = 0

    counts = frame.groupby("SUBJECT_ID")["HADM_ID"].nunique()
    repeated_subjects = set(
        counts[
            counts >= int(policy.minimum_raw_admissions)
        ].index.astype(int).tolist()
    )
    frame = frame[frame["SUBJECT_ID"].isin(repeated_subjects)].copy()
    frame = frame.sort_values(
        ["SUBJECT_ID", "ADMITTIME", "HADM_ID"],
        kind="mergesort",
    )

    admissions = [
        Admission(
            subject_id=int(row.SUBJECT_ID),
            hadm_id=int(row.HADM_ID),
            admittime=pd.Timestamp(row.ADMITTIME),
            dischtime=None if pd.isna(row.DISCHTIME) else pd.Timestamp(row.DISCHTIME),
        )
        for row in frame.itertuples(index=False)
    ]
    eligible_hadm = {admission.hadm_id for admission in admissions}
    return admissions, eligible_hadm, {
        "raw_rows": raw_rows,
        "rows_after_cleaning_and_repeated_admission_prefilter": len(frame),
        "subjects_after_repeated_admission_prefilter": len(repeated_subjects),
        "minimum_raw_admissions": int(policy.minimum_raw_admissions),
        "removed_nonpositive_length_of_stay": removed_bad_los,
        "adult_only": False,
    }


def _extract_admissions_mimiciv(
    admissions_path: Path,
    patients_path: Path,
    policy: DatasetPolicy,
) -> tuple[list[Admission], set[int], dict[str, Any]]:
    frame = pd.read_csv(
        admissions_path,
        usecols=["subject_id", "hadm_id", "admittime", "dischtime"],
        dtype={"subject_id": "int64", "hadm_id": "int64"},
        low_memory=False,
    )
    frame["admittime"] = pd.to_datetime(frame["admittime"], errors="coerce")
    frame["dischtime"] = pd.to_datetime(frame["dischtime"], errors="coerce")
    raw_rows = len(frame)
    frame = frame.dropna(subset=["subject_id", "hadm_id", "admittime"])
    frame = frame.drop_duplicates(subset=["hadm_id"], keep="first")

    if policy.remove_nonpositive_length_of_stay:
        valid = frame["dischtime"].isna() | (
            frame["dischtime"] >= frame["admittime"]
        )
        removed_bad_los = int((~valid).sum())
        frame = frame[valid].copy()
    else:
        removed_bad_los = 0

    adult_removed = 0
    if policy.adult_only:
        patients = pd.read_csv(
            patients_path,
            usecols=["subject_id", "anchor_age", "anchor_year"],
            dtype={
                "subject_id": "int64",
                "anchor_age": "float64",
                "anchor_year": "float64",
            },
            low_memory=False,
        )
        frame = frame.merge(patients, on="subject_id", how="inner")
        estimated_age = (
            frame["anchor_age"]
            + frame["admittime"].dt.year
            - frame["anchor_year"]
        )
        keep = estimated_age >= int(policy.minimum_age)
        adult_removed = int((~keep).sum())
        frame = frame.loc[
            keep,
            ["subject_id", "hadm_id", "admittime", "dischtime"],
        ].copy()

    counts = frame.groupby("subject_id")["hadm_id"].nunique()
    repeated_subjects = set(
        counts[
            counts >= int(policy.minimum_raw_admissions)
        ].index.astype(int).tolist()
    )
    frame = frame[frame["subject_id"].isin(repeated_subjects)].copy()
    frame = frame.sort_values(
        ["subject_id", "admittime", "hadm_id"],
        kind="mergesort",
    )

    admissions = [
        Admission(
            subject_id=int(row.subject_id),
            hadm_id=int(row.hadm_id),
            admittime=pd.Timestamp(row.admittime),
            dischtime=None if pd.isna(row.dischtime) else pd.Timestamp(row.dischtime),
        )
        for row in frame.itertuples(index=False)
    ]
    eligible_hadm = {admission.hadm_id for admission in admissions}
    return admissions, eligible_hadm, {
        "raw_rows": raw_rows,
        "rows_after_cleaning_and_repeated_admission_prefilter": len(frame),
        "subjects_after_repeated_admission_prefilter": len(repeated_subjects),
        "minimum_raw_admissions": int(policy.minimum_raw_admissions),
        "removed_nonpositive_length_of_stay": removed_bad_los,
        "adult_only": bool(policy.adult_only),
        "minimum_age": int(policy.minimum_age),
        "adult_filter_removed_admissions": adult_removed,
    }


def _extract_icd_mimiciii(
    path: Path,
    eligible_hadm: set[int],
    modality: str,
) -> tuple[dict[int, set[str]], dict[str, Any]]:
    frame = pd.read_csv(
        path,
        usecols=lambda column: str(column).upper() in {"HADM_ID", "ICD9_CODE"},
        dtype={"ICD9_CODE": "string"},
        low_memory=False,
    )
    frame.columns = [str(column).upper() for column in frame.columns]
    raw_rows = len(frame)
    frame = frame.dropna(subset=["HADM_ID", "ICD9_CODE"])
    frame = frame[frame["HADM_ID"].astype("int64").isin(eligible_hadm)]

    prefix = "D9:" if modality == "diagnosis" else "P9:"
    result: dict[int, set[str]] = defaultdict(set)
    invalid = 0
    for hadm, raw_code in zip(frame["HADM_ID"], frame["ICD9_CODE"]):
        code = normalize_icd(raw_code)
        if code is None:
            invalid += 1
            continue
        result[int(hadm)].add(prefix + code)

    return dict(result), {
        "raw_rows": raw_rows,
        "rows_in_eligible_admissions": len(frame),
        "admissions_with_codes": len(result),
        "invalid_codes": invalid,
        "version_policy": "ICD-9 with explicit D9:/P9: prefix",
    }


def _extract_icd_mimiciv(
    path: Path,
    eligible_hadm: set[int],
    modality: str,
    chunksize: int,
) -> tuple[dict[int, set[str]], dict[str, Any]]:
    result: dict[int, set[str]] = defaultdict(set)
    raw_rows = 0
    retained_rows = 0
    invalid = 0
    versions: Counter[int] = Counter()

    for chunk_index, chunk in enumerate(
        pd.read_csv(
            path,
            usecols=["hadm_id", "icd_code", "icd_version"],
            dtype={
                "hadm_id": "Int64",
                "icd_code": "string",
                "icd_version": "Int64",
            },
            chunksize=int(chunksize),
            low_memory=False,
        ),
        start=1,
    ):
        raw_rows += len(chunk)
        chunk = chunk.dropna(subset=["hadm_id", "icd_code", "icd_version"])
        chunk = chunk[chunk["hadm_id"].astype("int64").isin(eligible_hadm)]
        for hadm, raw_code, raw_version in zip(
            chunk["hadm_id"], chunk["icd_code"], chunk["icd_version"]
        ):
            code = normalize_icd(raw_code)
            if code is None:
                invalid += 1
                continue
            version = int(raw_version)
            versions[version] += 1
            prefix = "D" if modality == "diagnosis" else "P"
            result[int(hadm)].add(f"{prefix}{version}:{code}")
            retained_rows += 1

        if chunk_index % 5 == 0:
            log(
                f"[MIMIC-IV] {modality}: scanned {raw_rows:,} rows; "
                f"{len(result):,} admissions aggregated"
            )

    return dict(result), {
        "raw_rows": raw_rows,
        "retained_rows_before_within_visit_deduplication": retained_rows,
        "admissions_with_codes": len(result),
        "invalid_codes": invalid,
        "icd_version_row_counts": dict(sorted(versions.items())),
        "version_policy": "retain ICD-9/10 with explicit D9:/D10:/P9:/P10: prefix",
    }


def _extract_medications(
    path: Path,
    eligible_hadm: set[int],
    resources: Resources,
    chunksize: int,
    *,
    mimiciii: bool,
) -> tuple[
    dict[int, set[str]],
    dict[int, set[str]],
    dict[str, Any],
]:
    usecols = (
        (lambda column: str(column).upper() in {"HADM_ID", "NDC"})
        if mimiciii
        else ["hadm_id", "ndc"]
    )
    dtype = (
        {"NDC": "string"}
        if mimiciii
        else {"hadm_id": "Int64", "ndc": "string"}
    )

    full_by_hadm: dict[int, set[str]] = defaultdict(set)
    atc3_by_hadm: dict[int, set[str]] = defaultdict(set)
    atc4_by_hadm: dict[int, set[str]] = defaultdict(set)
    raw_rows = 0
    eligible_rows = 0
    valid_ndc_rows = 0
    mapped_atc_rows = 0
    atc3_structure_rows = 0
    atc4_structure_rows = 0
    both_structure_rows = 0
    unique_seen: set[str] = set()
    unique_mapped: set[str] = set()
    unique_atc3: set[str] = set()
    unique_atc4: set[str] = set()

    reader = pd.read_csv(
        path,
        usecols=usecols,
        dtype=dtype,
        chunksize=int(chunksize),
        low_memory=False,
    )

    for chunk_index, chunk in enumerate(reader, start=1):
        raw_rows += len(chunk)
        if mimiciii:
            chunk.columns = [str(column).upper() for column in chunk.columns]
            hadm_column, ndc_column = "HADM_ID", "NDC"
        else:
            hadm_column, ndc_column = "hadm_id", "ndc"

        chunk = chunk.dropna(subset=[hadm_column, ndc_column])
        chunk = chunk[
            chunk[hadm_column].astype("int64").isin(eligible_hadm)
        ]
        eligible_rows += len(chunk)

        for hadm, raw_ndc in zip(chunk[hadm_column], chunk[ndc_column]):
            variants = ndc_variants(raw_ndc)
            if not variants:
                continue
            valid_ndc_rows += 1
            unique_seen.add(variants[0])
            full_code, matched_variant = map_ndc_to_full_atc(raw_ndc, resources)
            if full_code is None:
                continue

            mapped_atc_rows += 1
            unique_mapped.add(str(matched_variant))
            full_by_hadm[int(hadm)].add(full_code)

            code3 = atc3(full_code)
            code4 = atc4(full_code)
            allowed3 = resources.structure_atc3.allows(full_code)
            allowed4 = resources.structure_atc4.allows(full_code)

            if allowed3:
                atc3_structure_rows += 1
                atc3_by_hadm[int(hadm)].add(code3)
                unique_atc3.add(code3)
            if allowed4:
                atc4_structure_rows += 1
                atc4_by_hadm[int(hadm)].add(code4)
                unique_atc4.add(code4)
            if allowed3 and allowed4:
                both_structure_rows += 1

        if chunk_index % 5 == 0:
            log(
                f"{'[MIMIC-III]' if mimiciii else '[MIMIC-IV]'} prescriptions: "
                f"scanned {raw_rows:,}; ATC coverage="
                f"{mapped_atc_rows / max(valid_ndc_rows, 1):.2%}; "
                f"ATC3 structure coverage="
                f"{atc3_structure_rows / max(mapped_atc_rows, 1):.2%}; "
                f"ATC4 structure coverage="
                f"{atc4_structure_rows / max(mapped_atc_rows, 1):.2%}"
            )

    report = {
        "raw_rows": raw_rows,
        "rows_in_repeated_admission_prefilter": eligible_rows,
        "rows_with_valid_nonzero_ndc": valid_ndc_rows,
        "rows_mapped_to_full_atc": mapped_atc_rows,
        "full_atc_row_mapping_coverage": mapped_atc_rows
        / max(valid_ndc_rows, 1),
        "rows_covered_by_atc3_structure": atc3_structure_rows,
        "atc3_structure_coverage_among_atc_mapped": atc3_structure_rows
        / max(mapped_atc_rows, 1),
        "rows_covered_by_atc4_structure": atc4_structure_rows,
        "atc4_structure_coverage_among_atc_mapped": atc4_structure_rows
        / max(mapped_atc_rows, 1),
        "rows_covered_by_both_structures": both_structure_rows,
        "unique_ndc_seen": len(unique_seen),
        "unique_ndc_mapped": len(unique_mapped),
        "unique_ndc_mapping_coverage": len(unique_mapped)
        / max(len(unique_seen), 1),
        "admissions_with_full_atc": len(full_by_hadm),
        "admissions_with_atc3": len(atc3_by_hadm),
        "admissions_with_atc4": len(atc4_by_hadm),
        "unique_atc3_after_structure": len(unique_atc3),
        "unique_atc4_after_structure": len(unique_atc4),
    }
    return dict(atc3_by_hadm), dict(atc4_by_hadm), report


def extract_source(
    config: Config,
    resources: Resources,
    source: str,
) -> tuple[
    list[Admission],
    dict[int, set[str]],
    dict[int, set[str]],
    dict[int, set[str]],
    dict[int, set[str]],
    dict[str, Any],
    dict[str, Path],
    DatasetPolicy,
    str,
    str,
]:
    if source == "mimiciii":
        root = Path(config.paths.mimiciii_root)
        paths = {
            "admissions": find_table(root, "ADMISSIONS"),
            "diagnoses": find_table(root, "DIAGNOSES_ICD"),
            "procedures": find_table(root, "PROCEDURES_ICD"),
            "prescriptions": find_table(root, "PRESCRIPTIONS"),
        }
        policy = config.mimiciii
        log(f"[MIMIC-III] Reading admissions: {paths['admissions']}")
        admissions, eligible_hadm, admission_report = _extract_admissions_mimiciii(
            paths["admissions"], policy
        )
        log(f"[MIMIC-III] Reading diagnoses: {paths['diagnoses']}")
        diagnoses, diagnosis_report = _extract_icd_mimiciii(
            paths["diagnoses"], eligible_hadm, "diagnosis"
        )
        log(f"[MIMIC-III] Reading procedures: {paths['procedures']}")
        procedures, procedure_report = _extract_icd_mimiciii(
            paths["procedures"], eligible_hadm, "procedure"
        )
        log(f"[MIMIC-III] Reading prescriptions: {paths['prescriptions']}")
        meds3, meds4, medication_report = _extract_medications(
            paths["prescriptions"],
            eligible_hadm,
            resources,
            policy.chunksize,
            mimiciii=True,
        )
        source_name = "MIMIC-III v1.4"
        short_name = "mimiciii"
    elif source == "mimiciv":
        root = Path(config.paths.mimiciv_root) / "hosp"
        paths = {
            "admissions": find_table(root, "admissions"),
            "patients": find_table(root, "patients"),
            "diagnoses": find_table(root, "diagnoses_icd"),
            "procedures": find_table(root, "procedures_icd"),
            "prescriptions": find_table(root, "prescriptions"),
        }
        policy = config.mimiciv
        log(f"[MIMIC-IV] Reading admissions: {paths['admissions']}")
        admissions, eligible_hadm, admission_report = _extract_admissions_mimiciv(
            paths["admissions"], paths["patients"], policy
        )
        log(f"[MIMIC-IV] Reading diagnoses: {paths['diagnoses']}")
        diagnoses, diagnosis_report = _extract_icd_mimiciv(
            paths["diagnoses"],
            eligible_hadm,
            "diagnosis",
            policy.chunksize,
        )
        log(f"[MIMIC-IV] Reading procedures: {paths['procedures']}")
        procedures, procedure_report = _extract_icd_mimiciv(
            paths["procedures"],
            eligible_hadm,
            "procedure",
            policy.chunksize,
        )
        log(f"[MIMIC-IV] Reading prescriptions: {paths['prescriptions']}")
        meds3, meds4, medication_report = _extract_medications(
            paths["prescriptions"],
            eligible_hadm,
            resources,
            policy.chunksize,
            mimiciii=False,
        )
        source_name = "MIMIC-IV v2.2"
        short_name = "mimiciv22"
    else:
        raise ValueError(source)

    report = {
        "admissions": admission_report,
        "diagnoses": diagnosis_report,
        "procedures": procedure_report,
        "medications": medication_report,
        "resource_identity": resources.report,
    }
    return (
        admissions,
        diagnoses,
        procedures,
        meds3,
        meds4,
        report,
        paths,
        policy,
        source_name,
        short_name,
    )
