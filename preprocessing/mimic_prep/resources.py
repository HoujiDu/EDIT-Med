"""Medication-mapping and molecular-structure resources."""
from __future__ import annotations

import ast
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .config import Config
from .io_utils import choose_column, file_identity, load_pickle, log, sha256
from .codes import atc3, atc4, ndc_variants, normalize_atc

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
