"""EHR co-occurrence graphs and DDI matrices."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from typing import Sequence

from benchmark_vocab import Voc

from .io_utils import choose_column
from .codes import ordered_words
from .resources import load_cid_to_atc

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
