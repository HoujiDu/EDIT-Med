#!/usr/bin/env python
"""Synthetic end-to-end validation of the clean four-dataset preprocessor."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import dill
import numpy as np
import pandas as pd


ATC_CODES = [
    "A10BA02", "A10AB01", "C09AA01", "B01AC06",
    "N02BE01", "J01CA04", "R03AC02", "C07AB02",
]
NDCS = [str(11111 + index * 11111) for index in range(len(ATC_CODES))]


def medication_list(patient_offset: int, visit_offset: int) -> list[str]:
    # CID1/CID2 co-occur repeatedly, while the remaining vocabulary is covered.
    third = NDCS[2 + ((patient_offset + visit_offset) % (len(NDCS) - 2))]
    fourth = NDCS[2 + ((patient_offset + visit_offset + 2) % (len(NDCS) - 2))]
    return [NDCS[0], NDCS[1], third, fourth]


def main() -> None:
    project = Path(__file__).resolve().parent
    work = Path(tempfile.mkdtemp(prefix="medrec_clean_smoke_"))
    try:
        m3 = work / "mimiciii"
        m4 = work / "mimiciv22" / "hosp"
        resources = work / "resources"
        output = work / "output"
        m3.mkdir(parents=True)
        m4.mkdir(parents=True)
        resources.mkdir(parents=True)

        # Six repeated-admission patients plus one single-admission patient.
        m3_admissions = []
        m4_admissions = []
        m3_diag, m3_proc, m3_rx = [], [], []
        m4_diag, m4_proc, m4_rx = [], [], []
        row_id = 1
        for patient_offset in range(7):
            visit_count = 2 if patient_offset < 6 else 1
            m3_subject = patient_offset + 1
            m4_subject = (patient_offset + 1) * 10
            for visit_offset in range(visit_count):
                m3_hadm = m3_subject * 100 + visit_offset + 1
                m4_hadm = m4_subject * 100 + visit_offset + 1
                month = 1 + visit_offset * 2
                m3_admissions.append([
                    m3_subject, m3_hadm,
                    f"2100-{month:02d}-01 00:00:00",
                    f"2100-{month:02d}-03 00:00:00",
                ])
                m4_admissions.append([
                    m4_subject, m4_hadm,
                    f"2200-{month:02d}-01 00:00:00",
                    f"2200-{month:02d}-03 00:00:00",
                ])
                m3_diag.extend([
                    [row_id, m3_subject, m3_hadm, 1, "25000"],
                    [row_id + 1, m3_subject, m3_hadm, 2, "4019"],
                ])
                m3_proc.append([row_id, m3_subject, m3_hadm, 1, "3893"])
                m4_diag.extend([
                    [m4_subject, m4_hadm, 1, "25000", 9],
                    [m4_subject, m4_hadm, 2, "I10", 10],
                ])
                m4_proc.extend([
                    [m4_subject, m4_hadm, 1, "3893", 9],
                    [m4_subject, m4_hadm, 2, "5A1955Z", 10],
                ])
                for ndc in medication_list(patient_offset, visit_offset):
                    m3_rx.append([
                        row_id, m3_subject, m3_hadm, m3_hadm * 10,
                        f"2100-{month:02d}-01 00:00:00", ndc,
                    ])
                    m4_rx.append([m4_subject, m4_hadm, ndc])
                    row_id += 1

        pd.DataFrame(
            m3_admissions,
            columns=["SUBJECT_ID", "HADM_ID", "ADMITTIME", "DISCHTIME"],
        ).to_csv(m3 / "ADMISSIONS.csv", index=False)
        pd.DataFrame(
            m3_diag,
            columns=["ROW_ID", "SUBJECT_ID", "HADM_ID", "SEQ_NUM", "ICD9_CODE"],
        ).to_csv(m3 / "DIAGNOSES_ICD.csv", index=False)
        pd.DataFrame(
            m3_proc,
            columns=["ROW_ID", "SUBJECT_ID", "HADM_ID", "SEQ_NUM", "ICD9_CODE"],
        ).to_csv(m3 / "PROCEDURES_ICD.csv", index=False)
        pd.DataFrame(
            m3_rx,
            columns=["ROW_ID", "SUBJECT_ID", "HADM_ID", "ICUSTAY_ID", "STARTDATE", "NDC"],
        ).to_csv(m3 / "PRESCRIPTIONS.csv", index=False)

        pd.DataFrame(
            m4_admissions,
            columns=["subject_id", "hadm_id", "admittime", "dischtime"],
        ).to_csv(m4 / "admissions.csv.gz", index=False, compression="gzip")
        pd.DataFrame(
            [[(index + 1) * 10, 40 + index, 2200] for index in range(7)],
            columns=["subject_id", "anchor_age", "anchor_year"],
        ).to_csv(m4 / "patients.csv.gz", index=False, compression="gzip")
        pd.DataFrame(
            m4_diag,
            columns=["subject_id", "hadm_id", "seq_num", "icd_code", "icd_version"],
        ).to_csv(m4 / "diagnoses_icd.csv.gz", index=False, compression="gzip")
        pd.DataFrame(
            m4_proc,
            columns=["subject_id", "hadm_id", "seq_num", "icd_code", "icd_version"],
        ).to_csv(m4 / "procedures_icd.csv.gz", index=False, compression="gzip")
        pd.DataFrame(
            m4_rx,
            columns=["subject_id", "hadm_id", "ndc"],
        ).to_csv(m4 / "prescriptions.csv.gz", index=False, compression="gzip")

        ndc_to_rx = {ndc: str(index + 1) for index, ndc in enumerate(NDCS)}
        (resources / "ndc2rxnorm_mapping.txt").write_text(repr(ndc_to_rx), encoding="utf-8")
        pd.DataFrame({
            "RXCUI": [str(index + 1) for index in range(len(ATC_CODES))],
            "ATC4": ATC_CODES,
        }).to_csv(resources / "ndc2atc_level4.csv", index=False)

        with (resources / "atc3toSMILES2.pkl").open("wb") as handle:
            dill.dump({code[:4]: [f"SMILES{index}"] for index, code in enumerate(ATC_CODES)}, handle)
        with (resources / "atc3toSMILES_4.pkl").open("wb") as handle:
            dill.dump({code[:5]: [f"SMILES{index}"] for index, code in enumerate(ATC_CODES)}, handle)

        cid_rows = [f"CID{index + 1},{code}" for index, code in enumerate(ATC_CODES)]
        (resources / "drug-atc.csv").write_text("\n".join(cid_rows) + "\n", encoding="utf-8")

        ddi_rows = []
        # Frequent types: count 5 each, distributed across several pairs.
        for effect_index in range(10):
            for repeat in range(5):
                left = 1 + ((effect_index + repeat) % len(ATC_CODES))
                right = 1 + ((effect_index + repeat + 2) % len(ATC_CODES))
                ddi_rows.append([f"CID{left}", f"CID{right}", f"P{effect_index}", f"common_{effect_index}"])
        # Exactly forty rare types: count 1 each, all yielding one sparse edge.
        for effect_index in range(40):
            ddi_rows.append(["CID1", "CID2", f"R{effect_index}", f"rare_{effect_index:02d}"])
        pd.DataFrame(
            ddi_rows,
            columns=["STITCH 1", "STITCH 2", "Polypharmacy Side Effect", "Side Effect Name"],
        ).to_csv(resources / "drug-DDI.csv", index=False)

        config = {
            "paths": {
                "mimiciii_root": str(m3),
                "mimiciv_root": str(work / "mimiciv22"),
                "ndc_to_rxnorm": str(resources / "ndc2rxnorm_mapping.txt"),
                "rxnorm_to_atc": str(resources / "ndc2atc_level4.csv"),
                "structure_atc3": str(resources / "atc3toSMILES2.pkl"),
                "structure_atc4": str(resources / "atc3toSMILES_4.pkl"),
                "drug_atc": str(resources / "drug-atc.csv"),
                "drug_ddi": str(resources / "drug-DDI.csv"),
                "output_root": str(output),
            },
            "mimiciii": {
                "diagnosis_top_k": 10,
                "procedure_top_k": 10,
                "diagnosis_min_visit_frequency": 1,
                "procedure_min_visit_frequency": 1,
                "medication_min_visit_frequency_atc3": 1,
                "medication_min_visit_frequency_atc4": 1,
                "chunksize": 5,
            },
            "mimiciv": {
                "diagnosis_top_k": 10,
                "procedure_top_k": 10,
                "diagnosis_min_visit_frequency": 1,
                "procedure_min_visit_frequency": 1,
                "medication_min_visit_frequency_atc3": 1,
                "medication_min_visit_frequency_atc4": 1,
                "adult_only": True,
                "chunksize": 5,
                "maximum_visits_per_patient": 20,
            },
            "output": {
                "build_tenfold_assignment": False,
                "create_upload_zip": False,
                "hash_raw_mimic_files": False,
                "official_ddi_tail_k": 40,
                "primary_ddi_max_density": 0.30,
            },
        }
        config_path = work / "config.json"
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

        subprocess.run(
            [
                sys.executable,
                str(project / "build_four_datasets.py"),
                "build",
                "--config",
                str(config_path),
                "--sources",
                "mimiciii,mimiciv",
            ],
            cwd=project,
            check=True,
        )

        crosscheck = json.loads((output / "four_dataset_crosscheck.json").read_text(encoding="utf-8"))
        if not crosscheck["passed"]:
            raise RuntimeError(crosscheck)

        for name in ["mimiciii_atc3", "mimiciii_atc4", "mimiciv22_atc3", "mimiciv22_atc4"]:
            dataset_dir = output / name
            audit = json.loads((dataset_dir / "audit_report.json").read_text(encoding="utf-8"))
            if not audit["passed"]:
                raise RuntimeError(f"Audit failed: {name}")
            with (dataset_dir / "ddi_A_final.pkl").open("rb") as handle:
                ddi = np.asarray(dill.load(handle))
            if int(np.triu(ddi > 0, 1).sum()) != 1:
                raise RuntimeError(f"Official tail DDI semantics failed for {name}")
            with (dataset_dir / "ehr_adj_final.pkl").open("rb") as handle:
                primary_ehr = np.asarray(dill.load(handle))
            if name.startswith("mimiciii") and float(primary_ehr.max()) <= 1:
                raise RuntimeError("MIMIC-III primary graph is not weighted")
            if name.startswith("mimiciv") and not set(np.unique(primary_ehr)).issubset({0, 1}):
                raise RuntimeError("MIMIC-IV primary graph is not binary")

        print("CLEAN PREPROCESSOR SMOKE TEST PASSED")
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
