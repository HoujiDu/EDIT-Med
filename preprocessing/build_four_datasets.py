#!/usr/bin/env python
"""Build four medication-recommendation datasets from local MIMIC files.

Generated datasets
------------------
- mimiciii_atc3
- mimiciii_atc4
- mimiciv22_atc3
- mimiciv22_atc4

The project creates one immutable patient-level benchmark and also exports
explicit auxiliary-resource variants required by official implementations.
The records, vocabulary, patient order, final-only target, and 4:1:1 split are
shared across methods. Graph aliases reproduce the public MR-DTR preprocessing
semantics, while train-only graph variants are kept under unambiguous names for
strict leakage-controlled analyses.

Important invariants
--------------------
1. For each source dataset, ATC3 and ATC4 use exactly the same patients,
   admissions, physical order, and train/validation/test split.
2. A visit is retained only when diagnosis, procedure, ATC3 medication, and
   ATC4 medication are all non-empty after filtering.
3. DDI ``ddi_A_final.pkl`` follows the public MR-DTR/SafeDrug-compatible code:
   DDI types are sorted by descending frequency and the final 40 types are
   selected.  Dense all-DDI and common-type matrices are audit-only files.
4. EHR resources are exported explicitly as binary/weighted and train/full.
   The legacy ``ehr_adj_final.pkl`` alias is source-specific: weighted full
   graph for MIMIC-III and binary full graph for MIMIC-IV, matching public
   MR-DTR preprocessing.
5. Every filtering stage, resource semantic, source hash, output hash, and
   distributional statistic is recorded.  No cross-validation assignment is
   created in the final protocol.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import pickle
import random
import re
import shutil
import time
import zipfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np
import pandas as pd

try:
    import dill
except ImportError as exc:
    raise SystemExit(
        "Missing dependency 'dill'. Run: python -m pip install -r requirements.txt"
    ) from exc

from benchmark_vocab import Voc


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class Paths:
    mimiciii_root: str
    mimiciv_root: str
    ndc_to_rxnorm: str
    rxnorm_to_atc: str
    structure_atc3: str
    structure_atc4: str
    drug_atc: str
    drug_ddi: str
    output_root: str


@dataclass
class DatasetPolicy:
    minimum_raw_admissions: int = 2
    minimum_valid_visits: int = 2
    diagnosis_top_k: int = 2000
    procedure_top_k: int = 2000
    diagnosis_min_visit_frequency: int = 1
    procedure_min_visit_frequency: int = 1
    medication_min_visit_frequency_atc3: int = 1
    medication_min_visit_frequency_atc4: int = 1
    require_diagnosis: bool = True
    require_procedure: bool = True
    require_atc3_medication: bool = True
    require_atc4_medication: bool = True
    adult_only: bool = False
    minimum_age: int = 18
    remove_nonpositive_length_of_stay: bool = True
    maximum_visits_per_patient: int | None = None
    maximum_patients: int | None = None
    patient_subset_seed: int = 1203
    split_seed: int = 1203
    chunksize: int = 500_000


@dataclass
class OutputPolicy:
    task_policy: str = "final_only"
    split_protocol: str = "patient_random_4_1_1"
    build_tenfold_assignment: bool = False
    create_upload_zip: bool = False
    create_mimiciv_legacy_aliases: bool = True
    save_source_ids: bool = True
    hash_raw_mimic_files: bool = False
    official_ddi_tail_k: int = 40
    primary_ddi_max_density: float = 0.30


@dataclass
class Config:
    paths: Paths
    mimiciii: DatasetPolicy
    mimiciv: DatasetPolicy
    output: OutputPolicy


def load_config(path: Path) -> Config:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return Config(
        paths=Paths(**raw["paths"]),
        mimiciii=DatasetPolicy(**raw.get("mimiciii", {})),
        mimiciv=DatasetPolicy(**raw.get("mimiciv", {})),
        output=OutputPolicy(**raw.get("output", {})),
    )


# =============================================================================
# Generic utilities
# =============================================================================

def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, set):
        return sorted(value)
    raise TypeError(f"Cannot serialize {type(value)!r}")


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, default=json_default),
        encoding="utf-8",
    )


def save_pickle(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        dill.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)


def load_pickle(path: Path) -> Any:
    with path.open("rb") as handle:
        return dill.load(handle)


def sha256(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(block_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def file_identity(path: Path, hash_content: bool) -> dict[str, Any]:
    result = {"path": str(path), "exists": path.exists()}
    if path.exists() and path.is_file():
        stat = path.stat()
        result.update({"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns})
        if hash_content:
            result["sha256"] = sha256(path)
    return result


def prepare_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)


def create_zip(directory: Path) -> Path:
    zip_path = directory.parent / f"{directory.name}_UPLOAD.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(
        zip_path,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=9,
    ) as archive:
        for path in sorted(directory.iterdir()):
            if path.is_file():
                archive.write(path, arcname=f"{directory.name}/{path.name}")
    return zip_path


def find_table(root: Path, stem: str) -> Path:
    candidates = [
        root / stem,
        root / f"{stem}.csv",
        root / f"{stem}.csv.gz",
        root / stem.upper(),
        root / f"{stem.upper()}.csv",
        root / f"{stem.upper()}.csv.gz",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    if root.exists():
        target_names = {candidate.name.lower() for candidate in candidates}
        for item in root.iterdir():
            if item.name.lower() in target_names:
                return item

    raise FileNotFoundError(
        "Could not locate table. Checked:\n"
        + "\n".join(str(candidate) for candidate in candidates)
    )


def choose_column(frame: pd.DataFrame, candidates: Sequence[str]) -> str:
    mapping = {str(column).strip().lower(): column for column in frame.columns}
    for candidate in candidates:
        if candidate.lower() in mapping:
            return mapping[candidate.lower()]
    raise ValueError(
        f"Missing one of {list(candidates)}; available={list(frame.columns)}"
    )


def normalize_icd(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip().upper().replace(".", "")
    if not text or text in {"NAN", "NONE"}:
        return None
    return text


def normalize_atc(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = re.sub(r"[^A-Za-z0-9]", "", str(value)).upper()
    if len(text) < 4:
        return None
    return text


def atc3(code: str) -> str:
    return code[:4]


def atc4(code: str) -> str:
    return code[:5]


def digits_only(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    digits = re.sub(r"\D", "", text)
    if not digits or set(digits) == {"0"}:
        return None
    return digits


def ndc_variants(value: object) -> list[str]:
    digits = digits_only(value)
    if digits is None:
        return []
    variants = [digits]
    if len(digits) < 11:
        variants.append(digits.zfill(11))
    if len(digits) == 11 and digits.startswith("0"):
        variants.append(digits[1:])
    return list(dict.fromkeys(variants))


def rank_tokens(
    counter: Counter[str],
    *,
    top_k: int,
    minimum_frequency: int,
) -> list[str]:
    items = [
        (token, int(count))
        for token, count in counter.items()
        if int(count) >= int(minimum_frequency)
    ]
    items.sort(key=lambda item: (-item[1], item[0]))
    if int(top_k) > 0:
        items = items[: int(top_k)]
    return [token for token, _ in items]


def describe(values: Sequence[int | float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return {
            "mean": 0.0,
            "median": 0.0,
            "p90": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "max": 0,
        }
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "p90": float(np.quantile(array, 0.90)),
        "p95": float(np.quantile(array, 0.95)),
        "p99": float(np.quantile(array, 0.99)),
        "max": int(array.max()),
    }


def stable_patient_subset(
    patient_ids: Sequence[int],
    maximum_patients: int | None,
    seed: int,
) -> list[int]:
    patient_ids = list(patient_ids)
    if maximum_patients is None or len(patient_ids) <= maximum_patients:
        return sorted(patient_ids)
    ranked = sorted(
        patient_ids,
        key=lambda patient_id: hashlib.sha256(
            f"{seed}:{int(patient_id)}".encode("utf-8")
        ).hexdigest(),
    )
    return sorted(ranked[: int(maximum_patients)])


def ordered_words(voc: Voc) -> list[str]:
    return [str(voc.idx2word[index]) for index in range(len(voc.idx2word))]


# =============================================================================
# External resource loading
# =============================================================================

@dataclass
class StructureCoverage:
    target_level: str
    allowed_exact: set[str]
    allowed_parent_atc3: set[str]
    mode: str
    report: dict[str, Any]

    def allows(self, code: str) -> bool:
        if self.target_level == "atc3":
            return atc3(code) in self.allowed_exact
        candidate = atc4(code)
        if self.mode == "exact_atc4":
            return candidate in self.allowed_exact
        if self.mode == "atc3_parent_fallback":
            return atc3(code) in self.allowed_parent_atc3
        raise RuntimeError(self.mode)


@dataclass
class Resources:
    ndc_to_rxnorm: dict[str, str]
    rxnorm_to_atc: dict[str, str]
    structure_atc3: StructureCoverage
    structure_atc4: StructureCoverage
    report: dict[str, Any]


def load_ndc_to_rxnorm(path: Path) -> tuple[dict[str, str], dict[str, Any]]:
    log(f"Loading NDC -> RxNorm mapping: {path}")
    suffix = path.suffix.lower()
    if suffix in {".txt", ".dict", ".py"}:
        text = path.read_text(encoding="utf-8")
        try:
            raw = ast.literal_eval(text)
        except Exception:
            raw = json.loads(text)
        if not isinstance(raw, dict):
            raise TypeError(f"{path} must contain a dictionary")
        pairs = list(raw.items())
    else:
        frame = pd.read_csv(path, dtype=str, low_memory=False)
        ndc_column = choose_column(frame, ["ndc", "NDC"])
        rx_column = choose_column(frame, ["rxcui", "RXCUI", "rxnorm"])
        pairs = list(zip(frame[ndc_column], frame[rx_column]))

    mapping: dict[str, str] = {}
    conflicts = 0
    valid_pairs = 0
    for raw_ndc, raw_rx in pairs:
        if raw_rx is None or pd.isna(raw_rx):
            continue
        rx = str(raw_rx).strip()
        if not rx or rx.lower() in {"nan", "none", "0"}:
            continue
        valid_pairs += 1
        for variant in ndc_variants(raw_ndc):
            previous = mapping.get(variant)
            if previous is None:
                mapping[variant] = rx
            elif previous != rx:
                conflicts += 1
                mapping[variant] = min(previous, rx)

    return mapping, {
        "path": str(path),
        "sha256": sha256(path),
        "valid_source_pairs": valid_pairs,
        "normalized_lookup_keys": len(mapping),
        "normalization_conflicts": conflicts,
        "normalization_policy": (
            "digits only; preserve original; add 11-digit zero-padded variant; "
            "add leading-zero-stripped variant for 11-digit codes"
        ),
    }


def load_rxnorm_to_atc(path: Path) -> tuple[dict[str, str], dict[str, Any]]:
    log(f"Loading RxNorm -> ATC mapping: {path}")
    frame = pd.read_csv(path, dtype=str, low_memory=False)
    rx_column = choose_column(frame, ["rxcui", "RXCUI", "rxnorm"])
    atc_column = choose_column(frame, ["atc4", "ATC4", "atc", "ATC"])

    mapping: dict[str, str] = {}
    count_per_rx: Counter[str] = Counter()
    valid_rows = 0
    for raw_rx, raw_atc in zip(frame[rx_column], frame[atc_column]):
        if raw_rx is None or pd.isna(raw_rx):
            continue
        rx = str(raw_rx).strip()
        if rx.endswith(".0"):
            rx = rx[:-2]
        code = normalize_atc(raw_atc)
        if not rx or code is None:
            continue
        valid_rows += 1
        count_per_rx[rx] += 1
        mapping.setdefault(rx, code)

    return mapping, {
        "path": str(path),
        "sha256": sha256(path),
        "raw_rows": len(frame),
        "valid_rows": valid_rows,
        "unique_rxnorm": len(mapping),
        "rxnorm_with_multiple_mapping_rows": sum(
            1 for count in count_per_rx.values() if count > 1
        ),
        "selection_policy": "first valid row per RxNorm identifier",
    }


def _structure_raw_keys(value: Any) -> list[Any]:
    if isinstance(value, dict):
        return list(value.keys())
    if isinstance(value, (list, tuple, set)):
        return list(value)
    raise TypeError(
        "Structure PKL must contain a dictionary, list, tuple, or set; "
        f"got {type(value)!r}"
    )


def load_structure_coverage(path: Path, target_level: str) -> StructureCoverage:
    log(f"Loading {target_level.upper()} structure coverage: {path}")
    value = load_pickle(path)
    raw_keys = _structure_raw_keys(value)
    normalized = [
        code
        for raw in raw_keys
        if (code := normalize_atc(raw)) is not None
    ]
    length_distribution = dict(sorted(Counter(map(len, normalized)).items()))

    if target_level == "atc3":
        allowed = {atc3(code) for code in normalized if len(code) >= 4}
        return StructureCoverage(
            target_level="atc3",
            allowed_exact=allowed,
            allowed_parent_atc3=set(),
            mode="exact_atc3",
            report={
                "path": str(path),
                "sha256": sha256(path),
                "raw_key_count": len(raw_keys),
                "normalized_key_count": len(normalized),
                "normalized_length_distribution": length_distribution,
                "allowed_atc3_count": len(allowed),
                "mode": "exact_atc3",
            },
        )

    exact_atc4 = {atc4(code) for code in normalized if len(code) >= 5}
    parent_atc3 = {atc3(code) for code in normalized if len(code) >= 4}
    if exact_atc4:
        mode = "exact_atc4"
        allowed_exact = exact_atc4
    else:
        mode = "atc3_parent_fallback"
        allowed_exact = set()

    return StructureCoverage(
        target_level="atc4",
        allowed_exact=allowed_exact,
        allowed_parent_atc3=parent_atc3,
        mode=mode,
        report={
            "path": str(path),
            "sha256": sha256(path),
            "raw_key_count": len(raw_keys),
            "normalized_key_count": len(normalized),
            "normalized_length_distribution": length_distribution,
            "allowed_exact_atc4_count": len(exact_atc4),
            "allowed_parent_atc3_count": len(parent_atc3),
            "mode": mode,
            "fallback_note": (
                None
                if mode == "exact_atc4"
                else "No five-character keys were found; ATC4 codes are "
                     "accepted when their four-character ATC3 parent is covered."
            ),
        },
    )


def load_resources(config: Config) -> Resources:
    ndc_mapping, ndc_report = load_ndc_to_rxnorm(
        Path(config.paths.ndc_to_rxnorm)
    )
    rx_mapping, rx_report = load_rxnorm_to_atc(
        Path(config.paths.rxnorm_to_atc)
    )
    structure3 = load_structure_coverage(
        Path(config.paths.structure_atc3), "atc3"
    )
    structure4 = load_structure_coverage(
        Path(config.paths.structure_atc4), "atc4"
    )
    return Resources(
        ndc_to_rxnorm=ndc_mapping,
        rxnorm_to_atc=rx_mapping,
        structure_atc3=structure3,
        structure_atc4=structure4,
        report={
            "ndc_to_rxnorm": ndc_report,
            "rxnorm_to_atc": rx_report,
            "structure_atc3": structure3.report,
            "structure_atc4": structure4.report,
            "drug_atc": file_identity(Path(config.paths.drug_atc), True),
            "drug_ddi": file_identity(Path(config.paths.drug_ddi), True),
        },
    )


def map_ndc_to_full_atc(
    value: object,
    resources: Resources,
) -> tuple[str | None, str | None]:
    matched_variant = None
    rxnorm = None
    for variant in ndc_variants(value):
        candidate = resources.ndc_to_rxnorm.get(variant)
        if candidate is not None:
            matched_variant = variant
            rxnorm = candidate
            break
    if rxnorm is None:
        return None, None
    full_atc = resources.rxnorm_to_atc.get(str(rxnorm).strip())
    return full_atc, matched_variant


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


@dataclass
class SharedCohort:
    source_name: str
    patients: dict[int, list[VisitCandidate]]
    diagnosis_words: list[str]
    procedure_words: list[str]
    medication_words_atc3: list[str]
    medication_words_atc4: list[str]
    report: dict[str, Any]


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


def build_ehr_graph(
    records: Sequence[Sequence[Sequence[Any]]],
    medication_size: int,
    patient_indices: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    binary = np.zeros((medication_size, medication_size), dtype=np.uint8)
    counts = np.zeros((medication_size, medication_size), dtype=np.int32)
    for patient_index in patient_indices:
        for visit in records[int(patient_index)]:
            medications = sorted(set(int(value) for value in visit[2]))
            for position, left in enumerate(medications):
                for right in medications[position + 1 :]:
                    binary[left, right] = 1
                    binary[right, left] = 1
                    counts[left, right] += 1
                    counts[right, left] += 1
    return binary, counts


def load_cid_to_atc(path: Path, level: str) -> dict[str, set[str]]:
    result: dict[str, set[str]] = defaultdict(set)
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            fields = [field.strip() for field in line.rstrip("\n").split(",")]
            if len(fields) < 2:
                continue
            cid = fields[0]
            for raw_code in fields[1:]:
                full_code = normalize_atc(raw_code)
                if full_code is None:
                    continue
                result[cid].add(
                    atc3(full_code) if level == "atc3" else atc4(full_code)
                )
    return dict(result)


def build_ddi_matrices(
    *,
    records: Sequence[Sequence[Sequence[Any]]],
    med_voc: Voc,
    level: str,
    drug_atc_path: Path,
    drug_ddi_path: Path,
    official_tail_k: int,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Build official sparse DDI and two explicitly named audit matrices.

    The public MR-DTR/SafeDrug-family preprocessing groups rows by
    ``Side Effect Name``, sorts type counts in descending order, and then uses
    ``iloc[-TOPK:]``.  Despite the historical variable name ``TOPK``, this
    selects the *least frequent* types among the sorted groups.  We preserve
    that observable implementation behavior for ``ddi_A_final.pkl`` and save
    the dense alternatives separately so their semantics cannot be confused.
    """
    ddi_frame = pd.read_csv(drug_ddi_path, dtype=str, low_memory=False)
    stitch1 = choose_column(ddi_frame, ["STITCH 1", "stitch 1"])
    stitch2 = choose_column(ddi_frame, ["STITCH 2", "stitch 2"])
    side_effect_name = choose_column(
        ddi_frame, ["Side Effect Name", "side effect name"]
    )

    ranking = (
        ddi_frame.groupby([side_effect_name], dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values(
            ["count", side_effect_name],
            ascending=[False, True],
            kind="mergesort",
        )
        .reset_index(drop=True)
    )
    requested_k = int(official_tail_k)
    actual_k = min(requested_k, len(ranking))
    official_types = ranking.tail(actual_k)
    common_types = ranking.head(actual_k)

    official_rows = ddi_frame.merge(
        official_types[[side_effect_name]].drop_duplicates(),
        on=[side_effect_name],
        how="inner",
    )
    common_rows = ddi_frame.merge(
        common_types[[side_effect_name]].drop_duplicates(),
        on=[side_effect_name],
        how="inner",
    )

    cid_to_atc = load_cid_to_atc(drug_atc_path, level)
    med_words = set(ordered_words(med_voc))
    cid_to_atc = {
        cid: {code for code in codes if code in med_words}
        for cid, codes in cid_to_atc.items()
    }

    def matrix_from(frame: pd.DataFrame) -> np.ndarray:
        matrix = np.zeros(
            (len(med_voc.idx2word), len(med_voc.idx2word)),
            dtype=np.uint8,
        )
        for cid1, cid2 in frame[[stitch1, stitch2]].drop_duplicates().itertuples(
            index=False, name=None
        ):
            for left_code in cid_to_atc.get(str(cid1), set()):
                left = med_voc.word2idx[left_code]
                for right_code in cid_to_atc.get(str(cid2), set()):
                    right = med_voc.word2idx[right_code]
                    if left == right:
                        continue
                    matrix[left, right] = 1
                    matrix[right, left] = 1
        return matrix

    matrices = {
        "official_tail": matrix_from(official_rows),
        "all": matrix_from(ddi_frame),
        "common_head": matrix_from(common_rows),
    }

    def diagnostics(matrix: np.ndarray) -> dict[str, Any]:
        size = matrix.shape[0]
        undirected_edges = int(np.triu(matrix > 0, k=1).sum())
        possible = size * (size - 1) // 2
        covered_nodes = int(np.count_nonzero(matrix.sum(axis=0)))

        all_pairs = all_ddi_pairs = 0
        final_pairs = final_ddi_pairs = 0
        for patient in records:
            for visit_index, visit in enumerate(patient):
                medications = sorted(set(int(value) for value in visit[2]))
                for position, left in enumerate(medications):
                    for right in medications[position + 1 :]:
                        all_pairs += 1
                        all_ddi_pairs += int(matrix[left, right] > 0)
                        if visit_index == len(patient) - 1:
                            final_pairs += 1
                            final_ddi_pairs += int(matrix[left, right] > 0)

        return {
            "shape": list(matrix.shape),
            "undirected_edges": undirected_edges,
            "density": undirected_edges / max(possible, 1),
            "covered_nodes": covered_nodes,
            "node_coverage": covered_nodes / max(size, 1),
            "ground_truth_ddi_rate_all_visits": all_ddi_pairs / max(all_pairs, 1),
            "ground_truth_ddi_rate_final_visits": final_ddi_pairs / max(final_pairs, 1),
        }

    return matrices, {
        "selection_semantics": (
            "group by Side Effect Name; sort count descending; select tail K "
            "to reproduce public MR-DTR/SafeDrug-compatible code"
        ),
        "group_column": str(side_effect_name),
        "ranked_type_count": len(ranking),
        "requested_tail_k": requested_k,
        "actual_tail_k": actual_k,
        "selected_tail_type_count_range": {
            "minimum": int(official_types["count"].min()) if len(official_types) else 0,
            "maximum": int(official_types["count"].max()) if len(official_types) else 0,
        },
        "selected_common_type_count_range": {
            "minimum": int(common_types["count"].min()) if len(common_types) else 0,
            "maximum": int(common_types["count"].max()) if len(common_types) else 0,
        },
        "official_tail": diagnostics(matrices["official_tail"]),
        "all": diagnostics(matrices["all"]),
        "common_head_audit": diagnostics(matrices["common_head"]),
    }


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
        Path(__file__).with_name("benchmark_vocab.py"),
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


if __name__ == "__main__":
    main()
