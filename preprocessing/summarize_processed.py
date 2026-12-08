#!/usr/bin/env python
"""Create compact CSV/JSON summaries of the four processed datasets."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

DATASETS = ["mimiciii_atc3", "mimiciii_atc4", "mimiciv22_atc3", "mimiciv22_atc4"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for dataset in DATASETS:
        directory = args.root / dataset
        report_path = directory / "processing_report.json"
        audit_path = directory / "audit_report.json"
        if not report_path.exists():
            continue
        report = json.loads(report_path.read_text(encoding="utf-8"))
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        stats = report["statistics"]
        ddi = report["ddi"]
        graph = report["ehr_graph"]
        rows.append({
            "dataset": dataset,
            "patients": stats["patient_count"],
            "visits": stats["visit_count"],
            "diagnosis_vocab": stats["vocabulary_sizes"]["diagnosis"],
            "procedure_vocab": stats["vocabulary_sizes"]["procedure"],
            "medication_vocab": stats["vocabulary_sizes"]["medication"],
            "mean_visits": stats["visits_per_patient"]["mean"],
            "mean_medications": stats["medications_per_visit"]["mean"],
            "mean_add": stats["adjacent_add_count"]["mean"],
            "mean_remove": stats["adjacent_remove_count"]["mean"],
            "primary_ddi_edges": ddi["official_tail"]["undirected_edges"],
            "primary_ddi_density": ddi["official_tail"]["density"],
            "all_ddi_edges": ddi["all"]["undirected_edges"],
            "all_ddi_density": ddi["all"]["density"],
            "ehr_primary_semantics": graph["primary_legacy_alias_semantics"],
            "ehr_full_weighted_max": graph["full_weighted"]["maximum"],
            "cohort_identity_sha256": report["cohort_identity_sha256"],
            "audit_passed": audit["passed"],
        })

    if not rows:
        raise SystemExit(f"No processed datasets found below {args.root}")

    csv_path = args.root / "four_dataset_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json_path = args.root / "four_dataset_summary.json"
    json_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(csv_path)
    print(json_path)


if __name__ == "__main__":
    main()
