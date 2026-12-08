"""Configuration dataclasses and config loading."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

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
