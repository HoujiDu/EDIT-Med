"""Clinical-code normalization and vocabulary ranking."""
from __future__ import annotations

import hashlib
import re
from collections import Counter

import pandas as pd
from typing import Sequence

from benchmark_vocab import Voc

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
