"""Loading the processed benchmark files and the fixed patient-level split."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .utils import save_json
from .data import CanonicalBundle, CanonicalPatient, CanonicalVisit, save_bundle

# ---------------------------------------------------------------------------
# MR-DTR processed-data adapter and official comparison split
# ---------------------------------------------------------------------------


def _ordered_vocabulary(voc: object) -> list[str]:
    idx2word = getattr(voc, "idx2word", None)
    if not isinstance(idx2word, dict):
        raise TypeError("MR-DTR vocabulary object must expose an idx2word dictionary")
    return [str(idx2word[index]) for index in range(len(idx2word))]


def mrdtr_processed_filenames(dataset: str) -> dict[str, str]:
    """Return the standard filenames used by all four unified datasets."""
    supported = {
        "mimiciii_atc3",
        "mimiciii_atc4",
        "mimiciv22_atc3",
        "mimiciv22_atc4",
    }
    normalized = dataset.lower().replace("-", "_")
    if normalized not in supported:
        raise ValueError(
            f"Unsupported unified dataset: {dataset}. Available: {sorted(supported)}"
        )
    return {
        "records": "records_final.pkl",
        "vocab": "voc_final.pkl",
        "ddi": "ddi_A_final.pkl",
        "ehr": "ehr_adj_final.pkl",
    }


def load_mrdtr_processed_bundle(processed_dir: str | Path, dataset: str) -> CanonicalBundle:
    """Load MR-DTR's own records/vocabulary without reprocessing or reindexing.

    The patient order, visit order, vocabulary order, medication granularity,
    and cumulative timestamps are preserved exactly.  Only the representation
    is adapted to the canonical dataclasses used by EDIT-Med.
    """
    import dill

    processed_dir = Path(processed_dir)
    names = mrdtr_processed_filenames(dataset)
    paths = {key: processed_dir / value for key, value in names.items()}
    missing = [str(path) for key, path in paths.items() if key != "ehr" and not path.exists()]
    if missing:
        raise FileNotFoundError("Missing MR-DTR processed artifacts:\n" + "\n".join(missing))
    with paths["records"].open("rb") as handle:
        records = dill.load(handle)
    with paths["vocab"].open("rb") as handle:
        vocab_object = dill.load(handle)
    if not isinstance(vocab_object, dict):
        raise TypeError("voc_final.pkl must contain a dictionary")
    diag_voc = vocab_object["diag_voc"]
    proc_voc = vocab_object["pro_voc"]
    med_voc = vocab_object["med_voc"]

    patients: list[CanonicalPatient] = []
    for patient_index, patient_record in enumerate(records):
        visits: list[CanonicalVisit] = []
        previous_timestamp: float | None = None
        for visit_index, visit in enumerate(patient_record):
            if len(visit) < 4:
                raise ValueError(
                    f"Patient {patient_index}, visit {visit_index} is not an MR-DTR [diag,proc,med,time] record"
                )
            diagnoses, procedures, medications, timestamp = visit[:4]
            timestamp_value = float(timestamp)
            gap = None if previous_timestamp is None else max(timestamp_value - previous_timestamp, 0.0)
            visits.append(
                CanonicalVisit(
                    admission_id=f"{patient_index}:{visit_index}",
                    diagnoses=[int(value) for value in diagnoses],
                    procedures=[int(value) for value in procedures],
                    medications=[int(value) for value in medications],
                    timestamp=str(timestamp_value),
                    gap_days=gap,
                )
            )
            previous_timestamp = timestamp_value
        if len(visits) >= 2:
            patients.append(CanonicalPatient(patient_id=str(patient_index), visits=visits))
        else:
            raise ValueError(
                f"MR-DTR processed patient {patient_index} has fewer than two visits; "
                "changing the patient list would break official split alignment"
            )

    ddi_path = str(paths["ddi"].resolve())
    return CanonicalBundle(
        dataset_name=f"unified_{dataset.lower()}",
        patients=patients,
        vocab={
            "diag": _ordered_vocabulary(diag_voc),
            "proc": _ordered_vocabulary(proc_voc),
            "med": _ordered_vocabulary(med_voc),
        },
        metadata={
            "source_protocol": "unified four-set processing",
            "transition_policy": "final_only",
            "patient_order_preserved": True,
            "vocabulary_order_preserved": True,
            "timestamp_semantics": "days since first admission; adjacent gap computed by differencing",
            "processed_dir": str(processed_dir.resolve()),
            "records_file": names["records"],
            "vocab_file": names["vocab"],
            "ddi_file": names["ddi"],
        },
        ddi_path=ddi_path,
    )


def mrdtr_official_split(patient_count: int) -> dict[str, list[int]]:
    """Replicate MR-DTR's actual train/validation/test usage.

    preprocess_graph.py names the middle sixth ``eval`` and the final sixth
    ``test``.  train.py uses data_test as validation and data_eval as final
    test, so validation is the final sixth and test is the middle sixth.
    """
    split_point = int(patient_count * 2 / 3)
    eval_length = int((patient_count - split_point) / 2)
    middle_end = split_point + eval_length
    return {
        "train": list(range(0, split_point)),
        "validation": list(range(middle_end, patient_count)),
        "test": list(range(split_point, middle_end)),
    }


def load_ddi_tensor(bundle: CanonicalBundle) -> torch.Tensor | None:
    if not bundle.ddi_path:
        return None
    import dill
    with Path(bundle.ddi_path).open("rb") as handle:
        matrix = np.asarray(dill.load(handle), dtype=np.float32)
    expected = bundle.vocabulary_sizes[2]
    if matrix.shape != (expected, expected):
        raise ValueError(f"DDI shape {matrix.shape} does not match medication vocabulary {expected}")
    return torch.from_numpy(matrix)


def save_aligned_manifest(
    output_dir: str | Path,
    bundle: CanonicalBundle,
    split: dict[str, list[int]],
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_bundle(output_dir / "aligned_bundle.pkl", bundle)
    save_json(
        output_dir / "split.json",
        {
            "protocol": "mrdtr_official_final_visit",
            "train": split["train"],
            "validation": split["validation"],
            "test": split["test"],
            "counts": {key: len(value) for key, value in split.items()},
            "note": "validation=data_test_*; test=data_eval_* in the public MR-DTR training code",
        },
    )
