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

import sys
from pathlib import Path

PREPROCESSING_DIR = Path(__file__).resolve().parent
if str(PREPROCESSING_DIR) not in sys.path:
    sys.path.insert(0, str(PREPROCESSING_DIR))

try:
    import dill  # noqa: F401
except ImportError as exc:
    raise SystemExit(
        "Missing dependency 'dill'. Run: python -m pip install -r requirements.txt"
    ) from exc

from mimic_prep.cli import main


if __name__ == "__main__":
    main()
