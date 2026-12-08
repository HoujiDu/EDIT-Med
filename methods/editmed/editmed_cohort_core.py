"""EDIT-Med core: data handling, model, cohort transition memory, losses,
and decoding, evaluated under the MR-DTR-aligned benchmark protocol.
"""
from __future__ import annotations

import json
import os
import pickle
import hashlib
import platform
import subprocess
import traceback
from collections.abc import Iterable
from pathlib import Path
from typing import Any
import pandas as pd
import random
import numpy as np
import torch
import sys
import torch.nn as nn
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Sequence
from torch.utils.data import DataLoader, Dataset
import math
from collections.abc import Sequence
from torch import nn
import torch.nn.functional as F
from collections import defaultdict
from torch.utils.data import DataLoader
from sklearn.metrics import average_precision_score
from dataclasses import asdict
import time
from copy import deepcopy
from torch.optim import AdamW
try:
    import dill as _pickle
except ImportError:
    import pickle as _pickle

def project_root() -> Path:
    return Path(__file__).resolve().parent

def load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open('r', encoding='utf-8') as handle:
        return json.load(handle)

def save_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, default=_json_default)

def _json_default(value: Any) -> Any:
    if hasattr(value, 'item'):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, set):
        return sorted(value)
    raise TypeError(f'Cannot serialize {type(value)!r}')

def save_csv(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    pd.DataFrame(rows).to_csv(path, index=False, encoding='utf-8-sig')

def load_pickle(path: str | Path) -> Any:
    path = Path(path)
    try:
        with path.open('rb') as handle:
            return _pickle.load(handle)
    except Exception:
        with path.open('rb') as handle:
            return pickle.load(handle)

def save_pickle(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as handle:
        _pickle.dump(value, handle)

def resolve_existing(candidates: Iterable[str | Path], base: str | Path | None=None) -> Path | None:
    roots = [Path.cwd(), project_root()]
    if base is not None:
        roots.insert(0, Path(base))
    expanded_roots: list[Path] = []
    for root in roots:
        root = root.resolve()
        expanded_roots.append(root)
        expanded_roots.extend(list(root.parents)[:4])
    seen: set[Path] = set()
    for raw in candidates:
        candidate = Path(raw)
        checks = [candidate] if candidate.is_absolute() else [root / candidate for root in expanded_roots]
        if not candidate.is_absolute():
            checks.extend((root / 'data' / candidate.name for root in expanded_roots))
        for path in checks:
            path = path.resolve()
            if path in seen:
                continue
            seen.add(path)
            if path.exists():
                return path
    return None

def atomic_marker(path: str | Path, text: str='completed') -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(text, encoding='utf-8')
    os.replace(tmp, path)

def set_seed(seed: int, deterministic: bool=False) -> None:
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def parameter_count(module: nn.Module, *, trainable_only: bool=False) -> int:
    """Count model parameters, optionally excluding frozen parameters."""
    return sum((parameter.numel() for parameter in module.parameters() if not trainable_only or parameter.requires_grad))

def buffer_value_count(module: nn.Module) -> int:
    """Count persistent and non-persistent tensor values registered as buffers."""
    return sum((buffer.numel() for buffer in module.buffers()))

def tensor_storage_megabytes(module: nn.Module) -> float:
    """Estimate parameter-plus-buffer tensor storage in MiB."""
    bytes_used = sum((value.numel() * value.element_size() for value in list(module.parameters()) + list(module.buffers())))
    return float(bytes_used / 1024.0 ** 2)

def safe_mean(values: Iterable[float]) -> float:
    array = np.asarray(list(values), dtype=np.float64)
    array = array[np.isfinite(array)]
    return float(array.mean()) if array.size else 0.0

def progress(message: str) -> None:
    sys.stdout.write(message)
    sys.stdout.flush()
ARCHITECTURE_VERSION = 'editmed_cohort_final'

@dataclass
class TrainingConfig:
    """All fold-level hyperparameters used by EDIT-Med experiments."""
    output_dir: str = 'outputs/runs'
    device: str = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    batch_size: int = 40
    eval_batch_size: int = 64
    num_workers: int = 0
    epochs: int = 80
    learning_rate: float = 0.0004
    weight_decay: float = 0.0001
    early_stopping_patience: int = 8
    early_stopping_min_improvement: float = 0.0002
    learning_rate_patience: int = 3
    learning_rate_decay: float = 0.5
    gradient_clip_norm: float = 5.0
    use_mixed_precision: bool = True
    deterministic: bool = False
    embedding_dim: int = 96
    attention_heads: int = 4
    encoder_layers: int = 1
    dropout: float = 0.15
    keep_classification_weight: float = 1.0
    add_classification_weight: float = 1.0
    keep_ranking_weight: float = 0.04
    add_ranking_weight: float = 0.06
    # A small set-level term is retained for the formal full model, but its
    # former weight (0.12) measurably hurt JA/F1 by suppressing recall.
    set_overlap_weight: float = 0.02
    tversky_false_positive_weight: float = 0.4
    tversky_false_negative_weight: float = 0.6
    ordinal_cardinality_weight: float = 0.2
    cardinality_expectation_weight: float = 0.06
    probability_cardinality_weight: float = 0.04
    maximum_keep_positive_weight: float = 4.0
    maximum_add_positive_weight: float = 8.0
    maximum_keep_hard_negatives: int = 20
    maximum_add_hard_negatives: int = 28
    medication_bias_shrinkage: float = 40.0
    cohort_evidence_shrinkage: float = 40.0
    cohort_evidence_logit_clip: float = 3.0
    keep_relation_weight_initialization: float = 0.1
    add_relation_weight_initialization: float = 0.12
    keep_cohort_scale_initialization: float = 0.2
    add_cohort_scale_initialization: float = 0.3
    # Cohort evidence remains the verified useful branch.  These controls do
    # not add an event network; they only prevent fixed cohort logits from
    # dominating the neural editor, especially for ATC4 vocabularies.
    cohort_warmup_epochs: int = 4
    cohort_relation_weight_limit: float = 1.0
    cohort_scale_limit: float = 1.25
    cohort_keep_residual_clip: float = 3.0
    cohort_add_residual_clip: float = 3.5
    maximum_remove_count: int = 32
    maximum_add_count: int = 32
    adaptive_count_quantile: float = 0.99
    adaptive_count_margin: int = 2
    adaptive_count_minimum: int = 8
    # The previous optimum repeatedly landed on the search boundaries.
    # This strictly larger validation-only search contains every old grid
    # value (0.05 scale increments, 0.25 bias increments).
    calibration_scale_minimum: float = 0.5
    calibration_scale_maximum: float = 1.5
    calibration_scale_steps: int = 21
    calibration_bias_minimum: float = -4.0
    calibration_bias_maximum: float = 2.0
    calibration_bias_steps: int = 25
    calibration_probability_blend_steps: int = 3
    calibration_refinement_rounds: int = 2
    disable_validation_calibration: bool = False
    calibration_count_mae_tolerance: float = 0.1
    calibration_jaccard_tolerance: float = 0.0005
    transition_policy: str = 'final_only'
    calibration_parameter_penalty: float = 0.0005
    statistics_variance_epsilon: float = 1e-05
    loss_logit_clip: float = 30.0
    maximum_nonfinite_batches_per_epoch: int = 3
    # MR-DTR official test protocol: 10 bootstrap samples, each containing
    # round(0.8 * N_test) patients sampled with replacement.
    bootstrap_repetitions: int = 10
    bootstrap_sample_fraction: float = 0.8
    bootstrap_seed: int = 1203
    bootstrap_with_replacement: bool = True
    save_full_prediction_cache: bool = True
    save_last_checkpoint: bool = True
    save_cohort_bank: bool = True
    cohort_top_pairs_per_relation: int = 25

@dataclass(frozen=True)
class ModelVariantConfig:
    """Scientific switches defining one EDIT-Med ablation."""
    experiment_id: str
    use_cohort_transition_evidence: bool = False
    use_set_overlap_objective: bool = True
    use_directional_ranking_objective: bool = True
    use_cardinality_consistency_objective: bool = True
    use_longitudinal_context: bool = True
    use_prescription_anchor: bool = True
    use_generation_mode: bool = False
    use_validation_calibration: bool = True

@dataclass
class CardinalityCalibration:
    """Validation-selected calibration for Remove/Add cardinalities.

    The blend parameters combine the global cardinality head with the local
    direction probabilities.  A blend of zero exactly recovers the former
    decoder, so the expanded validation search never requires test labels and
    retains the old solution as a candidate.
    """
    remove_scale: float = 1.0
    remove_bias: float = 0.0
    add_scale: float = 1.0
    add_bias: float = 0.0
    remove_probability_blend: float = 0.0
    add_probability_blend: float = 0.0
    validation_jaccard: float = 0.0
    validation_count_mae: float = 0.0
    selection_score: float = 0.0

def apply_overrides(config: TrainingConfig, overrides: dict[str, Any]) -> TrainingConfig:
    """Apply only validated field overrides to a training configuration."""
    for key, value in overrides.items():
        if not hasattr(config, key):
            raise KeyError(f'Unknown TrainingConfig field: {key}')
        setattr(config, key, value)
    return config

@dataclass
class CanonicalVisit:
    admission_id: str
    diagnoses: list[int]
    procedures: list[int]
    medications: list[int]
    timestamp: str | None = None
    gap_days: float | None = None

@dataclass
class CanonicalPatient:
    patient_id: str
    visits: list[CanonicalVisit]

@dataclass
class CanonicalBundle:
    dataset_name: str
    patients: list[CanonicalPatient]
    vocab: dict[str, list[str]]
    metadata: dict[str, Any]
    ddi_path: str | None = None

    @property
    def vocabulary_sizes(self) -> tuple[int, int, int]:
        return (len(self.vocab['diag']), len(self.vocab['proc']), len(self.vocab['med']))

def save_bundle(path: str | Path, bundle: CanonicalBundle) -> None:
    """Persist the canonical bundle and a readable metadata sidecar."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_pickle(path, bundle)
    save_json(path.with_suffix('.metadata.json'), {'dataset_name': bundle.dataset_name, 'patients': len(bundle.patients), 'visits': sum((len(patient.visits) for patient in bundle.patients)), 'vocabulary_sizes': bundle.vocabulary_sizes, 'metadata': bundle.metadata, 'ddi_path': bundle.ddi_path, 'created_at': datetime.now().isoformat()})

def load_bundle(path: str | Path) -> CanonicalBundle:
    """Load and type-check a canonical dataset bundle."""
    value = load_pickle(path)
    if not isinstance(value, CanonicalBundle):
        raise TypeError(f'Expected CanonicalBundle, got {type(value)!r}')
    return value

def _set_jaccard(first: set[int], second: set[int]) -> float:
    union = len(first | second)
    return len(first & second) / max(union, 1)

def _numeric_timestamp(visit: CanonicalVisit, fallback: float) -> float:
    """Return MR-DTR's cumulative day timestamp as a finite float."""
    if visit.timestamp is None:
        return float(fallback)
    try:
        value = float(visit.timestamp)
    except (TypeError, ValueError):
        return float(fallback)
    return value if np.isfinite(value) else float(fallback)


def build_edit_examples(
    patients: Sequence[CanonicalPatient],
    patient_indices: Sequence[int],
    transition_policy: str = 'final_only',
) -> list[dict[str, Any]]:
    """Build MR-DTR-aligned prescription-editing examples.

    ``final_only`` creates exactly one supervised target per patient, namely
    the final visit medication set.  Crucially, the input is *not* limited to
    the last adjacent pair: every visit before the target is retained as the
    longitudinal history.  The information boundary is therefore

        D_1:T, P_1:T, M_1:T-1 -> M_T,

    while M_(T-1) remains the local prescription-editing anchor.

    ``all`` is retained only for optional longitudinal experiments.  For a
    target visit t, it uses the full prefix D_1:t, P_1:t, M_1:t-1 -> M_t.
    """
    if transition_policy not in {'all', 'final_only'}:
        raise ValueError(f'Unsupported transition_policy: {transition_policy}')

    examples: list[dict[str, Any]] = []
    for patient_index in patient_indices:
        visits = patients[int(patient_index)].visits
        if len(visits) < 2:
            continue

        transition_indices = (
            [len(visits) - 1]
            if transition_policy == 'final_only'
            else list(range(1, len(visits)))
        )
        transition_count = len(transition_indices)

        for transition_index in transition_indices:
            previous = visits[transition_index - 1]
            current = visits[transition_index]
            history_visits = visits[:transition_index]

            previous_diagnoses = set(previous.diagnoses)
            current_diagnoses = set(current.diagnoses)
            previous_procedures = set(previous.procedures)
            current_procedures = set(current.procedures)
            previous_medications = set(previous.medications)
            current_medications = set(current.medications)

            diagnosis_added = sorted(current_diagnoses - previous_diagnoses)
            diagnosis_removed = sorted(previous_diagnoses - current_diagnoses)
            diagnosis_persistent = sorted(previous_diagnoses & current_diagnoses)
            procedure_added = sorted(current_procedures - previous_procedures)
            procedure_removed = sorted(previous_procedures - current_procedures)
            procedure_persistent = sorted(previous_procedures & current_procedures)
            medications_added = sorted(current_medications - previous_medications)
            medications_removed = sorted(previous_medications - current_medications)
            medications_kept = sorted(previous_medications & current_medications)

            medication_union = max(len(previous_medications | current_medications), 1)
            gap_days = 0.0 if current.gap_days is None else max(float(current.gap_days), 0.0)
            gap_is_observed = 0.0 if current.gap_days is None else 1.0

            current_timestamp = _numeric_timestamp(current, float(transition_index))
            history_timestamps = [
                _numeric_timestamp(visit, float(index))
                for index, visit in enumerate(history_visits)
            ]
            history_recency_days = [
                max(current_timestamp - timestamp, 0.0)
                for timestamp in history_timestamps
            ]
            history_span_days = (
                max(history_timestamps[-1] - history_timestamps[0], 0.0)
                if len(history_timestamps) >= 2
                else 0.0
            )

            examples.append(
                {
                    'patient_id': int(patient_index),
                    'transition_id': int(transition_index),
                    'patient_transition_count': int(transition_count),
                    'patient_macro_weight': 1.0 / max(transition_count, 1),
                    # Full prefix history available before the target visit.
                    'history_diag': [list(visit.diagnoses) for visit in history_visits],
                    'history_proc': [list(visit.procedures) for visit in history_visits],
                    'history_med': [list(visit.medications) for visit in history_visits],
                    'history_recency_days': history_recency_days,
                    'history_visit_count': len(history_visits),
                    'history_span_days': history_span_days,
                    # Local anchor/current state used by the editing pathway.
                    'prev_diag': list(previous.diagnoses),
                    'prev_proc': list(previous.procedures),
                    'prev_med': list(previous.medications),
                    'curr_diag': list(current.diagnoses),
                    'curr_proc': list(current.procedures),
                    'curr_med': list(current.medications),
                    'diag_added': diagnosis_added,
                    'diag_removed': diagnosis_removed,
                    'diag_persist': diagnosis_persistent,
                    'proc_added': procedure_added,
                    'proc_removed': procedure_removed,
                    'proc_persist': procedure_persistent,
                    'gap_days': gap_days,
                    'gap_is_real': gap_is_observed,
                    'prev_diag_count': len(previous.diagnoses),
                    'prev_proc_count': len(previous.procedures),
                    'prev_med_count': len(previous.medications),
                    'curr_diag_count': len(current.diagnoses),
                    'curr_proc_count': len(current.procedures),
                    'curr_med_count': len(current.medications),
                    'diag_added_count': len(diagnosis_added),
                    'diag_removed_count': len(diagnosis_removed),
                    'proc_added_count': len(procedure_added),
                    'proc_removed_count': len(procedure_removed),
                    'diag_jaccard': _set_jaccard(previous_diagnoses, current_diagnoses),
                    'proc_jaccard': _set_jaccard(previous_procedures, current_procedures),
                    'add': medications_added,
                    'remove': medications_removed,
                    'keep': medications_kept,
                    'add_count': len(medications_added),
                    'remove_count': len(medications_removed),
                    'keep_count': len(medications_kept),
                    'edit_count': len(medications_added) + len(medications_removed),
                    'edit_intensity': (
                        len(medications_added) + len(medications_removed)
                    ) / medication_union,
                }
            )
    return examples

def summarize_edit_examples(examples: Sequence[dict[str, Any]]) -> dict[str, float]:
    if not examples:
        return {}
    values = lambda key: np.asarray([float(row[key]) for row in examples], dtype=np.float64)
    return {'transition_count': float(len(examples)), 'history_visit_count_mean': float(values('history_visit_count').mean()), 'history_visit_count_max': float(values('history_visit_count').max()), 'history_span_days_mean': float(values('history_span_days').mean()), 'previous_medication_count_mean': float(values('prev_med_count').mean()), 'current_medication_count_mean': float(values('curr_med_count').mean()), 'keep_count_mean': float(values('keep_count').mean()), 'add_count_mean': float(values('add_count').mean()), 'remove_count_mean': float(values('remove_count').mean()), 'edit_intensity_mean': float(values('edit_intensity').mean()), 'observed_gap_fraction': float(values('gap_is_real').mean()), 'maximum_add_count': float(values('add_count').max()), 'maximum_remove_count': float(values('remove_count').max())}

class MetaFeatureNormalizer:
    FEATURE_NAMES = ('history_visit_count', 'history_span_days', 'prev_med_count', 'prev_diag_count', 'prev_proc_count', 'curr_diag_count', 'curr_proc_count', 'diag_added_count', 'diag_removed_count', 'proc_added_count', 'proc_removed_count', 'diag_jaccard', 'proc_jaccard')

    def __init__(self) -> None:
        self.mean = np.zeros(len(self.FEATURE_NAMES), dtype=np.float32)
        self.std = np.ones(len(self.FEATURE_NAMES), dtype=np.float32)

    def fit(self, examples: Sequence[dict[str, Any]]) -> 'MetaFeatureNormalizer':
        if not examples:
            return self
        matrix = np.asarray([[float(example[name]) for name in self.FEATURE_NAMES] for example in examples], dtype=np.float32)
        self.mean = matrix.mean(axis=0)
        self.std = matrix.std(axis=0)
        self.std[self.std < 1e-06] = 1.0
        return self

    def transform_one(self, example: dict[str, Any]) -> list[float]:
        values = np.asarray([float(example[name]) for name in self.FEATURE_NAMES], dtype=np.float32)
        return ((values - self.mean) / self.std).tolist()

    def state_dict(self) -> dict[str, Any]:
        return {'feature_names': list(self.FEATURE_NAMES), 'mean': self.mean.tolist(), 'std': self.std.tolist()}

class EditExampleDataset(Dataset):

    def __init__(self, examples: Sequence[dict[str, Any]]) -> None:
        self.examples = list(examples)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.examples[index]

class EditBatchCollator:
    EVENT_FIELDS = (
        'diag_added',
        'diag_removed',
        'diag_persist',
        'proc_added',
        'proc_removed',
        'proc_persist',
    )

    def __init__(
        self,
        vocab_sizes: tuple[int, int, int],
        normalizer: MetaFeatureNormalizer,
    ) -> None:
        self.vocab_sizes = vocab_sizes
        self.diagnosis_padding = vocab_sizes[0]
        self.procedure_padding = vocab_sizes[1]
        self.medication_padding = vocab_sizes[2]
        self.normalizer = normalizer

    @staticmethod
    def _pad_sequences(
        sequences: Sequence[Sequence[int]],
        padding_value: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        maximum_length = max(max((len(sequence) for sequence in sequences), default=0), 1)
        ids = torch.full((len(sequences), maximum_length), padding_value, dtype=torch.long)
        valid = torch.zeros((len(sequences), maximum_length), dtype=torch.bool)
        for row, sequence in enumerate(sequences):
            if sequence:
                values = torch.as_tensor(sequence, dtype=torch.long)
                ids[row, :values.numel()] = values
                valid[row, :values.numel()] = True
        return ids, valid

    @staticmethod
    def _pad_visit_sequences(
        patient_visits: Sequence[Sequence[Sequence[int]]],
        padding_value: int,
        maximum_visits: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        maximum_codes = max(
            max(
                (len(code_set) for visits in patient_visits for code_set in visits),
                default=0,
            ),
            1,
        )
        ids = torch.full(
            (len(patient_visits), maximum_visits, maximum_codes),
            padding_value,
            dtype=torch.long,
        )
        valid = torch.zeros(
            (len(patient_visits), maximum_visits, maximum_codes),
            dtype=torch.bool,
        )
        for row, visits in enumerate(patient_visits):
            for visit_index, code_set in enumerate(visits[:maximum_visits]):
                if code_set:
                    values = torch.as_tensor(code_set, dtype=torch.long)
                    ids[row, visit_index, :values.numel()] = values
                    valid[row, visit_index, :values.numel()] = True
        return ids, valid

    @staticmethod
    def _multi_hot(
        sequences: Sequence[Sequence[int]],
        vocabulary_size: int,
    ) -> torch.Tensor:
        output = torch.zeros((len(sequences), vocabulary_size), dtype=torch.float32)
        for row, sequence in enumerate(sequences):
            if sequence:
                output[row, list(sequence)] = 1.0
        return output

    def __call__(self, batch: Sequence[dict[str, Any]]) -> dict[str, Any]:
        output: dict[str, Any] = {}

        sequence_fields = (
            ('prev_diag', self.diagnosis_padding),
            ('prev_proc', self.procedure_padding),
            ('prev_med', self.medication_padding),
            ('curr_diag', self.diagnosis_padding),
            ('curr_proc', self.procedure_padding),
        )
        for field, padding in sequence_fields:
            ids, valid = self._pad_sequences([item[field] for item in batch], padding)
            output[f'{field}_ids'] = ids
            output[f'{field}_valid'] = valid

        for field in self.EVENT_FIELDS:
            padding = self.diagnosis_padding if field.startswith('diag') else self.procedure_padding
            ids, valid = self._pad_sequences([item[field] for item in batch], padding)
            output[f'{field}_ids'] = ids
            output[f'{field}_valid'] = valid

        # Hierarchical full-history tensors: [batch, visits, codes].
        maximum_visits = max(max(int(item['history_visit_count']) for item in batch), 1)
        history_visit_valid = torch.zeros((len(batch), maximum_visits), dtype=torch.bool)
        history_recency_days = torch.zeros((len(batch), maximum_visits), dtype=torch.float32)
        for row, item in enumerate(batch):
            count = min(int(item['history_visit_count']), maximum_visits)
            history_visit_valid[row, :count] = True
            recency = torch.as_tensor(item['history_recency_days'][:count], dtype=torch.float32)
            if recency.numel():
                history_recency_days[row, :recency.numel()] = recency

        for field, padding in (
            ('history_diag', self.diagnosis_padding),
            ('history_proc', self.procedure_padding),
            ('history_med', self.medication_padding),
        ):
            ids, valid = self._pad_visit_sequences(
                [item[field] for item in batch],
                padding,
                maximum_visits,
            )
            output[f'{field}_ids'] = ids
            output[f'{field}_valid'] = valid

        output['history_visit_valid'] = history_visit_valid
        output['history_recency_days'] = history_recency_days
        output['history_visit_count'] = history_visit_valid.sum(dim=-1)

        medication_size = self.vocab_sizes[2]
        output.update(
            {
                'prev_med_target': self._multi_hot(
                    [item['prev_med'] for item in batch], medication_size
                ),
                'curr_med_target': self._multi_hot(
                    [item['curr_med'] for item in batch], medication_size
                ),
                'keep_target': self._multi_hot(
                    [item['keep'] for item in batch], medication_size
                ),
                'add_target': self._multi_hot(
                    [item['add'] for item in batch], medication_size
                ),
                'gap_days': torch.tensor(
                    [float(item['gap_days']) for item in batch], dtype=torch.float32
                ).unsqueeze(-1),
                'gap_is_real': torch.tensor(
                    [float(item['gap_is_real']) for item in batch], dtype=torch.float32
                ).unsqueeze(-1),
                'meta_features': torch.tensor(
                    [self.normalizer.transform_one(item) for item in batch],
                    dtype=torch.float32,
                ),
                'keep_count_target': torch.tensor(
                    [int(item['keep_count']) for item in batch], dtype=torch.long
                ),
                'add_count_target': torch.tensor(
                    [int(item['add_count']) for item in batch], dtype=torch.long
                ),
                'remove_count_target': torch.tensor(
                    [int(item['remove_count']) for item in batch], dtype=torch.long
                ),
                'current_count_target': torch.tensor(
                    [int(item['curr_med_count']) for item in batch], dtype=torch.long
                ),
                'patient_macro_weight': torch.tensor(
                    [float(item['patient_macro_weight']) for item in batch],
                    dtype=torch.float32,
                ),
                'patient_id': torch.tensor(
                    [int(item['patient_id']) for item in batch], dtype=torch.long
                ),
                'transition_id': torch.tensor(
                    [int(item['transition_id']) for item in batch], dtype=torch.long
                ),
                'raw_batch': list(batch),
            }
        )
        return output

def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value for key, value in batch.items()}

def make_dataloader(examples: Sequence[dict[str, Any]], collator: EditBatchCollator, batch_size: int, shuffle: bool, config: TrainingConfig, seed: int) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(EditExampleDataset(examples), batch_size=batch_size, shuffle=shuffle, num_workers=config.num_workers, pin_memory=torch.cuda.is_available(), collate_fn=collator, generator=generator if shuffle else None, persistent_workers=config.num_workers > 0)
    loader._editmed_generator = generator if shuffle else None
    return loader

class MaskedAttentionPool(nn.Module):

    def __init__(self, emb_dim: int) -> None:
        super().__init__()
        self.score = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.Tanh(), nn.Linear(emb_dim, 1, bias=False))

    def forward(self, tokens: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        scores = self.score(tokens).squeeze(-1)
        safe_valid = valid_mask.clone()
        empty = ~safe_valid.any(dim=-1)
        if empty.any():
            safe_valid[empty, 0] = True
        scores = scores.masked_fill(~safe_valid, -10000.0)
        weights = torch.softmax(scores, dim=-1) * valid_mask.float()
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-08)
        return torch.sum(weights.unsqueeze(-1) * tokens, dim=1)

class TokenSequenceEncoder(nn.Module):
    """Shared encoder for previous/current code sets, retaining token outputs."""

    def __init__(self, vocab_size: int, emb_dim: int, nhead: int, num_layers: int, dropout: float) -> None:
        super().__init__()
        self.pad_idx = vocab_size
        self.embedding = nn.Embedding(vocab_size + 1, emb_dim, padding_idx=self.pad_idx)
        self.role_embedding = nn.Embedding(2, emb_dim)
        self.input_norm = nn.LayerNorm(emb_dim)
        layer = nn.TransformerEncoderLayer(d_model=emb_dim, nhead=nhead, dim_feedforward=emb_dim * 4, dropout=dropout, activation='gelu', batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.pool = MaskedAttentionPool(emb_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, token_ids: torch.Tensor, valid_mask: torch.Tensor, role_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        role = self.role_embedding.weight[role_id].view(1, 1, -1)
        embeddings = self.dropout(self.input_norm(self.embedding(token_ids) + role))
        safe_valid = valid_mask.clone()
        empty = ~safe_valid.any(dim=-1)
        if empty.any():
            safe_valid[empty, 0] = True
        encoded = self.encoder(embeddings, src_key_padding_mask=~safe_valid)
        encoded = encoded * valid_mask.unsqueeze(-1).to(encoded.dtype)
        pooled = self.pool(encoded, valid_mask)
        return (encoded, pooled)

class MedicationSequenceEncoder(nn.Module):

    def __init__(self, drug_embedding: nn.Embedding, emb_dim: int, nhead: int, dropout: float) -> None:
        super().__init__()
        self.drug_embedding = drug_embedding
        layer = nn.TransformerEncoderLayer(d_model=emb_dim, nhead=nhead, dim_feedforward=emb_dim * 4, dropout=dropout, activation='gelu', batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
        self.pool = MaskedAttentionPool(emb_dim)
        self.norm = nn.LayerNorm(emb_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, med_ids: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embeddings = self.dropout(self.norm(self.drug_embedding(med_ids)))
        safe_valid = valid_mask.clone()
        empty = ~safe_valid.any(dim=-1)
        if empty.any():
            safe_valid[empty, 0] = True
        encoded = self.encoder(embeddings, src_key_padding_mask=~safe_valid)
        encoded = encoded * valid_mask.unsqueeze(-1).to(encoded.dtype)
        pooled = self.pool(encoded, valid_mask)
        return (encoded, pooled)

class DrugToTokenAttention(nn.Module):
    """Every drug queries one token set. Empty token sets produce zero context."""

    def __init__(self, emb_dim: int, dropout: float) -> None:
        super().__init__()
        self.query = nn.Linear(emb_dim, emb_dim)
        self.global_query = nn.Linear(emb_dim, emb_dim, bias=False)
        self.key = nn.Linear(emb_dim, emb_dim)
        self.value = nn.Linear(emb_dim, emb_dim)
        self.output = nn.Sequential(nn.Linear(emb_dim * 2, emb_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(emb_dim, emb_dim), nn.LayerNorm(emb_dim))

    def forward(self, drug_embeddings: torch.Tensor, token_memory: torch.Tensor, valid_mask: torch.Tensor, global_state: torch.Tensor) -> torch.Tensor:
        batch_size = token_memory.shape[0]
        query = self.query(drug_embeddings).unsqueeze(0).expand(batch_size, -1, -1)
        query = query + self.global_query(global_state).unsqueeze(1)
        key = self.key(token_memory)
        value = self.value(token_memory)
        scores = torch.einsum('bde,bte->bdt', query, key) / math.sqrt(query.shape[-1])
        safe_valid = valid_mask.clone()
        empty = ~safe_valid.any(dim=-1)
        if empty.any():
            safe_valid[empty, 0] = True
        scores = scores.masked_fill(~safe_valid.unsqueeze(1), -10000.0)
        attention = torch.softmax(scores, dim=-1) * valid_mask.unsqueeze(1).to(scores.dtype)
        attention = attention / attention.sum(dim=-1, keepdim=True).clamp_min(1e-08)
        context = torch.einsum('bdt,bte->bde', attention, value)
        drug = drug_embeddings.unsqueeze(0).expand(batch_size, -1, -1)
        return self.output(torch.cat([drug, context], dim=-1))

class DrugEvidenceFusion(nn.Module):
    """Fuse local anchor evidence with a drug-conditioned full-history readout."""

    def __init__(self, emb_dim: int, dropout: float) -> None:
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(emb_dim * 12, emb_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(emb_dim * 4, emb_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(emb_dim * 2, emb_dim),
            nn.LayerNorm(emb_dim),
        )
        self.keep_adapter = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(emb_dim, emb_dim),
            nn.LayerNorm(emb_dim),
        )
        self.add_adapter = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(emb_dim, emb_dim),
            nn.LayerNorm(emb_dim),
        )

    def forward(
        self,
        drug: torch.Tensor,
        global_state: torch.Tensor,
        history: torch.Tensor,
        prev_diag: torch.Tensor,
        curr_diag: torch.Tensor,
        prev_proc: torch.Tensor,
        curr_proc: torch.Tensor,
        prev_med: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = global_state.shape[0]
        drug_expanded = drug.unsqueeze(0).expand(batch_size, -1, -1)
        global_expanded = global_state.unsqueeze(1).expand_as(drug_expanded)
        shared = self.shared(
            torch.cat(
                [
                    drug_expanded,
                    global_expanded,
                    history,
                    prev_diag,
                    curr_diag,
                    prev_proc,
                    curr_proc,
                    prev_med,
                    curr_diag - prev_diag,
                    curr_proc - prev_proc,
                    drug_expanded * curr_diag,
                    drug_expanded * prev_med,
                ],
                dim=-1,
            )
        )
        keep_state = shared + self.keep_adapter(shared)
        add_state = shared + self.add_adapter(shared)
        return shared, keep_state, add_state


class AnchorContextEncoder(nn.Module):
    """Encode full longitudinal history plus the last prescription anchor.

    Every MR-DTR-aligned patient contributes one final target.  The model sees
    all diagnosis/procedure/medication visits before that target, current
    diagnosis/procedure information, and never sees the target medication set.
    The last historical prescription remains the Keep/Add decision anchor.
    """

    def __init__(
        self,
        vocab_sizes: tuple[int, int, int],
        config: TrainingConfig,
        variant: ModelVariantConfig,
    ) -> None:
        super().__init__()
        self.vocab_sizes = vocab_sizes
        self.config = config
        self.variant = variant
        dim = config.embedding_dim
        dropout = config.dropout

        self.diagnosis_encoder = TokenSequenceEncoder(
            vocab_sizes[0],
            dim,
            config.attention_heads,
            config.encoder_layers,
            dropout,
        )
        self.procedure_encoder = TokenSequenceEncoder(
            vocab_sizes[1],
            dim,
            config.attention_heads,
            config.encoder_layers,
            dropout,
        )
        self.medication_padding_index = vocab_sizes[2]
        self.drug_embedding = nn.Embedding(
            vocab_sizes[2] + 1,
            dim,
            padding_idx=self.medication_padding_index,
        )
        self.previous_medication_encoder = MedicationSequenceEncoder(
            self.drug_embedding,
            dim,
            config.attention_heads,
            dropout,
        )

        self.visit_fusion = nn.Sequential(
            nn.Linear(dim * 2, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim),
        )
        self.history_time_encoder = nn.Sequential(
            nn.Linear(1, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.history_visit_fusion = nn.Sequential(
            nn.Linear(dim * 4, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim),
        )
        self.history_temporal_encoder = nn.GRU(
            input_size=dim,
            hidden_size=dim,
            num_layers=1,
            batch_first=True,
        )
        self.history_output_norm = nn.LayerNorm(dim)

        self.meta_encoder = nn.Sequential(
            nn.Linear(len(MetaFeatureNormalizer.FEATURE_NAMES), dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.clinical_fusion = nn.Sequential(
            nn.Linear(dim * 7, dim * 3),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 3, dim),
            nn.LayerNorm(dim),
        )

        self.history_visit_reader = DrugToTokenAttention(dim, dropout)
        self.previous_diagnosis_reader = DrugToTokenAttention(dim, dropout)
        self.current_diagnosis_reader = DrugToTokenAttention(dim, dropout)
        self.previous_procedure_reader = DrugToTokenAttention(dim, dropout)
        self.current_procedure_reader = DrugToTokenAttention(dim, dropout)
        self.previous_medication_reader = DrugToTokenAttention(dim, dropout)
        self.evidence_fusion = DrugEvidenceFusion(dim, dropout)

        self.keep_head = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 1),
        )
        self.add_head = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 1),
        )
        self.keep_drug_bias = nn.Parameter(torch.zeros(vocab_sizes[2]))
        self.add_drug_bias = nn.Parameter(torch.zeros(vocab_sizes[2]))
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.normal_(self.drug_embedding.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.drug_embedding.weight[self.medication_padding_index].zero_()

    @torch.no_grad()
    def set_empirical_drug_biases(
        self,
        keep_bias: torch.Tensor,
        add_bias: torch.Tensor,
    ) -> None:
        self.keep_drug_bias.copy_(keep_bias.to(self.keep_drug_bias))
        self.add_drug_bias.copy_(add_bias.to(self.add_drug_bias))

    def _encode_full_history(
        self,
        batch: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return visit-level history memory and a final temporal state."""
        batch_size, visit_count, _ = batch['history_diag_ids'].shape

        def flatten(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.reshape(batch_size * visit_count, *tensor.shape[2:])

        _, diagnosis_pool = self.diagnosis_encoder(
            flatten(batch['history_diag_ids']),
            flatten(batch['history_diag_valid']),
            role_id=0,
        )
        _, procedure_pool = self.procedure_encoder(
            flatten(batch['history_proc_ids']),
            flatten(batch['history_proc_valid']),
            role_id=0,
        )
        _, medication_pool = self.previous_medication_encoder(
            flatten(batch['history_med_ids']),
            flatten(batch['history_med_valid']),
        )

        diagnosis_pool = diagnosis_pool.view(batch_size, visit_count, -1)
        procedure_pool = procedure_pool.view(batch_size, visit_count, -1)
        medication_pool = medication_pool.view(batch_size, visit_count, -1)

        # log1p keeps long intervals numerically controlled while retaining order.
        recency = torch.log1p(batch['history_recency_days'].clamp_min(0.0)).unsqueeze(-1)
        time_state = self.history_time_encoder(recency)
        visit_memory = self.history_visit_fusion(
            torch.cat(
                [diagnosis_pool, procedure_pool, medication_pool, time_state],
                dim=-1,
            )
        )
        visit_valid = batch['history_visit_valid']
        visit_memory = visit_memory * visit_valid.unsqueeze(-1).to(visit_memory.dtype)

        lengths = visit_valid.sum(dim=-1).clamp_min(1).to(torch.long)
        packed = nn.utils.rnn.pack_padded_sequence(
            visit_memory,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_output, hidden = self.history_temporal_encoder(packed)
        history_memory, _ = nn.utils.rnn.pad_packed_sequence(
            packed_output,
            batch_first=True,
            total_length=visit_count,
        )
        history_memory = self.history_output_norm(history_memory)
        history_memory = history_memory * visit_valid.unsqueeze(-1).to(history_memory.dtype)
        history_state = self.history_output_norm(hidden[-1])
        return history_memory, history_state

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        history_memory, history_state = self._encode_full_history(batch)
        if (
            not self.variant.use_longitudinal_context
            or self.variant.use_generation_mode
        ):
            history_memory = torch.zeros_like(history_memory)
            history_state = torch.zeros_like(history_state)

        prev_diag_tokens, prev_diag_pool = self.diagnosis_encoder(
            batch['prev_diag_ids'], batch['prev_diag_valid'], role_id=0
        )
        curr_diag_tokens, curr_diag_pool = self.diagnosis_encoder(
            batch['curr_diag_ids'], batch['curr_diag_valid'], role_id=1
        )
        prev_proc_tokens, prev_proc_pool = self.procedure_encoder(
            batch['prev_proc_ids'], batch['prev_proc_valid'], role_id=0
        )
        curr_proc_tokens, curr_proc_pool = self.procedure_encoder(
            batch['curr_proc_ids'], batch['curr_proc_valid'], role_id=1
        )
        prev_med_tokens, previous_treatment_state = self.previous_medication_encoder(
            batch['prev_med_ids'], batch['prev_med_valid']
        )

        if (
            not self.variant.use_prescription_anchor
            or self.variant.use_generation_mode
        ):
            prev_med_tokens = torch.zeros_like(prev_med_tokens)
            previous_treatment_state = torch.zeros_like(
                previous_treatment_state
            )
        if self.variant.use_generation_mode:
            prev_diag_tokens = torch.zeros_like(prev_diag_tokens)
            prev_diag_pool = torch.zeros_like(prev_diag_pool)
            prev_proc_tokens = torch.zeros_like(prev_proc_tokens)
            prev_proc_pool = torch.zeros_like(prev_proc_pool)

        previous_visit = self.visit_fusion(
            torch.cat([prev_diag_pool, prev_proc_pool], dim=-1)
        )
        current_visit = self.visit_fusion(
            torch.cat([curr_diag_pool, curr_proc_pool], dim=-1)
        )
        if self.variant.use_generation_mode:
            previous_visit = torch.zeros_like(previous_visit)
        latent_visit_change = current_visit - previous_visit
        visit_interaction = current_visit * previous_visit
        meta_state = self.meta_encoder(batch['meta_features'])
        if (
            not self.variant.use_longitudinal_context
            or self.variant.use_generation_mode
        ):
            meta_state = torch.zeros_like(meta_state)
        clinical_state = self.clinical_fusion(
            torch.cat(
                [
                    history_state,
                    previous_visit,
                    current_visit,
                    latent_visit_change,
                    visit_interaction,
                    previous_treatment_state,
                    meta_state,
                ],
                dim=-1,
            )
        )

        drug_memory = self.drug_embedding.weight[:self.vocab_sizes[2]]
        history_context = self.history_visit_reader(
            drug_memory,
            history_memory,
            batch['history_visit_valid'],
            clinical_state,
        )
        previous_diagnosis_context = self.previous_diagnosis_reader(
            drug_memory, prev_diag_tokens, batch['prev_diag_valid'], clinical_state
        )
        current_diagnosis_context = self.current_diagnosis_reader(
            drug_memory, curr_diag_tokens, batch['curr_diag_valid'], clinical_state
        )
        previous_procedure_context = self.previous_procedure_reader(
            drug_memory, prev_proc_tokens, batch['prev_proc_valid'], clinical_state
        )
        current_procedure_context = self.current_procedure_reader(
            drug_memory, curr_proc_tokens, batch['curr_proc_valid'], clinical_state
        )
        previous_medication_context = self.previous_medication_reader(
            drug_memory, prev_med_tokens, batch['prev_med_valid'], clinical_state
        )

        if (
            not self.variant.use_longitudinal_context
            or self.variant.use_generation_mode
        ):
            history_context = torch.zeros_like(history_context)
        if (
            not self.variant.use_prescription_anchor
            or self.variant.use_generation_mode
        ):
            previous_medication_context = torch.zeros_like(
                previous_medication_context
            )
        if self.variant.use_generation_mode:
            previous_diagnosis_context = torch.zeros_like(
                previous_diagnosis_context
            )
            previous_procedure_context = torch.zeros_like(
                previous_procedure_context
            )

        shared_state, keep_state, add_state = self.evidence_fusion(
            drug_memory,
            clinical_state,
            history_context,
            previous_diagnosis_context,
            current_diagnosis_context,
            previous_procedure_context,
            current_procedure_context,
            previous_medication_context,
        )
        return {
            'drug_memory': drug_memory,
            'clinical_state': clinical_state,
            'meta_state': meta_state,
            'history_state': history_state,
            'history_memory': history_memory,
            'shared_drug_state': shared_state,
            'keep_drug_state': keep_state,
            'add_drug_state': add_state,
            'base_keep_logits': self.keep_head(keep_state).squeeze(-1)
            + self.keep_drug_bias,
            'base_add_logits': self.add_head(add_state).squeeze(-1)
            + self.add_drug_bias,
        }

COHORT_RELATIONS: tuple[tuple[str, str], ...] = (('curr_diag', 'diag'), ('diag_added', 'diag'), ('diag_removed', 'diag'), ('diag_persist', 'diag'), ('curr_proc', 'proc'), ('proc_added', 'proc'), ('proc_removed', 'proc'), ('proc_persist', 'proc'))

def _stable_logit(probability: np.ndarray) -> np.ndarray:
    probability = np.clip(probability, 1e-05, 1.0 - 1e-05)
    return np.log(probability) - np.log1p(-probability)

def estimate_medication_direction_biases(examples: Sequence[dict[str, Any]], medication_vocabulary_size: int, shrinkage: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Estimate smoothed per-medication Keep/Add intercepts from training data."""
    keep_numerator = np.zeros(medication_vocabulary_size, dtype=np.float64)
    keep_denominator = np.zeros(medication_vocabulary_size, dtype=np.float64)
    add_numerator = np.zeros(medication_vocabulary_size, dtype=np.float64)
    add_denominator = np.zeros(medication_vocabulary_size, dtype=np.float64)
    for example in examples:
        previous = np.zeros(medication_vocabulary_size, dtype=np.float64)
        previous[list(example['prev_med'])] = 1.0
        keep_denominator += previous
        add_denominator += 1.0 - previous
        if example['keep']:
            keep_numerator[list(example['keep'])] += 1.0
        if example['add']:
            add_numerator[list(example['add'])] += 1.0
    global_keep = keep_numerator.sum() / max(keep_denominator.sum(), 1.0)
    global_add = add_numerator.sum() / max(add_denominator.sum(), 1.0)
    keep_rate = (keep_numerator + shrinkage * global_keep) / np.maximum(keep_denominator + shrinkage, 1.0)
    add_rate = (add_numerator + shrinkage * global_add) / np.maximum(add_denominator + shrinkage, 1.0)
    return (torch.from_numpy(_stable_logit(keep_rate).astype(np.float32)), torch.from_numpy(_stable_logit(add_rate).astype(np.float32)))

def estimate_direction_positive_weights(examples: Sequence[dict[str, Any]], medication_vocabulary_size: int, config: TrainingConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """Estimate bounded class weights in the two disjoint decision domains."""
    keep_positive = sum((int(example['keep_count']) for example in examples))
    keep_total = sum((int(example['prev_med_count']) for example in examples))
    add_positive = sum((int(example['add_count']) for example in examples))
    add_total = len(examples) * medication_vocabulary_size - keep_total

    def bounded_weight(positive: int, total: int, maximum: float) -> torch.Tensor:
        negative = max(total - positive, 1)
        ratio = negative / max(positive, 1)
        return torch.tensor(min(max(math.sqrt(ratio), 1.0), maximum), dtype=torch.float32)
    return (bounded_weight(keep_positive, keep_total, config.maximum_keep_positive_weight), bounded_weight(add_positive, add_total, config.maximum_add_positive_weight))

def build_cohort_evidence_bank(examples: Sequence[dict[str, Any]], vocabulary_sizes: tuple[int, int, int], config: TrainingConfig) -> dict[str, torch.Tensor]:
    """Build support-shrunk conditional log-odds using training patients only.

    Keep denominators contain only historical-medication candidates; Add
    denominators contain only non-historical candidates. The resulting bank is
    therefore aligned with EDIT-Med's two direction-conditioned decision spaces.
    """
    diagnosis_size, procedure_size, medication_size = vocabulary_sizes
    global_keep_numerator = np.zeros(medication_size, dtype=np.float64)
    global_keep_denominator = np.zeros(medication_size, dtype=np.float64)
    global_add_numerator = np.zeros(medication_size, dtype=np.float64)
    global_add_denominator = np.zeros(medication_size, dtype=np.float64)
    relation_counts: dict[str, dict[str, np.ndarray]] = {}
    for relation, modality in COHORT_RELATIONS:
        code_count = diagnosis_size if modality == 'diag' else procedure_size
        relation_counts[relation] = {'keep_numerator': np.zeros((code_count, medication_size), dtype=np.float32), 'keep_denominator': np.zeros((code_count, medication_size), dtype=np.float32), 'add_numerator': np.zeros((code_count, medication_size), dtype=np.float32), 'add_denominator': np.zeros((code_count, medication_size), dtype=np.float32)}
    for example in examples:
        previous = np.zeros(medication_size, dtype=np.float32)
        keep = np.zeros(medication_size, dtype=np.float32)
        add = np.zeros(medication_size, dtype=np.float32)
        previous[list(example['prev_med'])] = 1.0
        keep[list(example['keep'])] = 1.0
        add[list(example['add'])] = 1.0
        addition_domain = 1.0 - previous
        global_keep_numerator += keep
        global_keep_denominator += previous
        global_add_numerator += add
        global_add_denominator += addition_domain
        for relation, _ in COHORT_RELATIONS:
            counts = relation_counts[relation]
            for code in sorted({int(value) for value in example[relation]}):
                counts['keep_numerator'][code] += keep
                counts['keep_denominator'][code] += previous
                counts['add_numerator'][code] += add
                counts['add_denominator'][code] += addition_domain
    global_keep_probability = (global_keep_numerator + 1.0) / (global_keep_denominator + 2.0)
    global_add_probability = (global_add_numerator + 1.0) / (global_add_denominator + 2.0)
    global_keep_logit = _stable_logit(global_keep_probability)
    global_add_logit = _stable_logit(global_add_probability)
    shrinkage = float(config.cohort_evidence_shrinkage)
    clip = float(config.cohort_evidence_logit_clip)
    bank: dict[str, torch.Tensor] = {}
    for relation, _ in COHORT_RELATIONS:
        counts = relation_counts[relation]
        keep_probability = (counts['keep_numerator'] + shrinkage * global_keep_probability[None, :]) / (counts['keep_denominator'] + shrinkage)
        add_probability = (counts['add_numerator'] + shrinkage * global_add_probability[None, :]) / (counts['add_denominator'] + shrinkage)
        keep_offset = np.clip(_stable_logit(keep_probability) - global_keep_logit[None, :], -clip, clip)
        add_offset = np.clip(_stable_logit(add_probability) - global_add_logit[None, :], -clip, clip)
        bank[f'{relation}_keep'] = torch.from_numpy(keep_offset.astype(np.float32))
        bank[f'{relation}_add'] = torch.from_numpy(add_offset.astype(np.float32))
    return bank

class CohortTransitionEvidence(nn.Module):
    """Inject training-only cohort log-odds as a bounded residual.

    This is not an event neural branch.  Added/removed/persistent code sets are
    still used only to address fixed training-cohort tables.  Smooth parameter
    bounds and elementwise residual saturation prevent the table lookup from
    overwhelming the learned directional logits on larger ATC4 vocabularies.
    """

    def __init__(self, bank: dict[str, torch.Tensor], config: TrainingConfig) -> None:
        super().__init__()
        self.relation_names = [name for name, _ in COHORT_RELATIONS]
        required = {f'{name}_{direction}' for name in self.relation_names for direction in ('keep', 'add')}
        missing = sorted(required.difference(bank))
        if missing:
            raise KeyError('Cohort evidence bank is incomplete: ' + ', '.join(missing))
        for name, tensor in bank.items():
            padding = torch.zeros((1, tensor.shape[1]), dtype=torch.float32)
            self.register_buffer(f'bank_{name}', torch.cat([tensor.float(), padding], dim=0), persistent=True)
        relation_count = len(self.relation_names)
        self.keep_relation_weights = nn.Parameter(torch.full((relation_count,), float(config.keep_relation_weight_initialization)))
        self.add_relation_weights = nn.Parameter(torch.full((relation_count,), float(config.add_relation_weight_initialization)))
        self.keep_scale = nn.Parameter(torch.tensor(float(config.keep_cohort_scale_initialization)))
        self.add_scale = nn.Parameter(torch.tensor(float(config.add_cohort_scale_initialization)))
        self.relation_weight_limit = float(config.cohort_relation_weight_limit)
        self.scale_limit = float(config.cohort_scale_limit)
        self.keep_residual_clip = float(config.cohort_keep_residual_clip)
        self.add_residual_clip = float(config.cohort_add_residual_clip)

    @staticmethod
    def _aggregate(code_ids: torch.Tensor, valid_mask: torch.Tensor, evidence_matrix: torch.Tensor) -> torch.Tensor:
        values = torch.nn.functional.embedding(code_ids, evidence_matrix)
        values = values * valid_mask.unsqueeze(-1).to(values.dtype)
        denominator = valid_mask.sum(dim=-1, keepdim=True).to(values.dtype).sqrt()
        return values.sum(dim=1) / denominator.clamp_min(1.0)

    @staticmethod
    def _smooth_bound(value: torch.Tensor, limit: float) -> torch.Tensor:
        if limit <= 0.0:
            return value
        return float(limit) * torch.tanh(value / float(limit))

    def effective_parameters(self) -> dict[str, torch.Tensor]:
        return {
            'keep_relation_weights': self._smooth_bound(self.keep_relation_weights, self.relation_weight_limit),
            'add_relation_weights': self._smooth_bound(self.add_relation_weights, self.relation_weight_limit),
            'keep_scale': self._smooth_bound(self.keep_scale, self.scale_limit),
            'add_scale': self._smooth_bound(self.add_scale, self.scale_limit),
        }

    def forward(self, batch: dict[str, torch.Tensor], factor: float) -> dict[str, torch.Tensor]:
        keep_components: list[torch.Tensor] = []
        add_components: list[torch.Tensor] = []
        for relation in self.relation_names:
            code_ids = batch[f'{relation}_ids']
            valid_mask = batch[f'{relation}_valid']
            keep_components.append(self._aggregate(code_ids, valid_mask, getattr(self, f'bank_{relation}_keep')))
            add_components.append(self._aggregate(code_ids, valid_mask, getattr(self, f'bank_{relation}_add')))
        parameters = self.effective_parameters()
        keep_score = (torch.stack(keep_components, dim=1) * parameters['keep_relation_weights'].view(1, -1, 1)).sum(dim=1)
        add_score = (torch.stack(add_components, dim=1) * parameters['add_relation_weights'].view(1, -1, 1)).sum(dim=1)
        applied_factor = float(factor)
        raw_keep_residual = applied_factor * parameters['keep_scale'] * keep_score
        raw_add_residual = applied_factor * parameters['add_scale'] * add_score
        keep_residual = self._smooth_bound(raw_keep_residual, self.keep_residual_clip)
        add_residual = self._smooth_bound(raw_add_residual, self.add_residual_clip)
        return {
            'keep_score': keep_score,
            'add_score': add_score,
            'keep_residual': keep_residual,
            'add_residual': add_residual,
            'raw_keep_residual': raw_keep_residual,
            'raw_add_residual': raw_add_residual,
            'factor': keep_score.new_full((keep_score.shape[0],), applied_factor),
        }

class EditCardinalityHead(nn.Module):
    """Predict global edit sizes after local medication identity scoring."""

    def __init__(self, config: TrainingConfig) -> None:
        super().__init__()
        self.config = config
        dim = config.embedding_dim
        score_stat_dim = 12
        self.fusion = nn.Sequential(nn.Linear(dim * 2 + score_stat_dim * 2, dim * 3), nn.GELU(), nn.Dropout(config.dropout), nn.Linear(dim * 3, dim), nn.LayerNorm(dim))
        self.remove_head = nn.Linear(dim, config.maximum_remove_count)
        self.add_head = nn.Linear(dim, config.maximum_add_count)
        nn.init.zeros_(self.remove_head.bias)
        nn.init.zeros_(self.add_head.bias)

    def _domain_statistics(self, logits: torch.Tensor, domain: torch.Tensor, topk: int=5) -> torch.Tensor:
        original_dtype = logits.dtype
        values = logits.float().clamp(-float(self.config.loss_logit_clip), float(self.config.loss_logit_clip))
        mask = domain.float()
        masked = values.masked_fill(mask <= 0, -20.0)
        probability = torch.sigmoid(masked) * mask
        count = mask.sum(dim=-1).clamp_min(1.0)
        mean = probability.sum(dim=-1) / count
        second = probability.square().sum(dim=-1) / count
        variance = (second - mean.square()).clamp_min(0.0)
        std = torch.sqrt(variance + float(self.config.statistics_variance_epsilon))
        p = probability.clamp(1e-07, 1.0 - 1e-07)
        entropy = (-(p * torch.log(p) + (1.0 - p) * torch.log1p(-p)) * mask).sum(dim=-1) / count
        k = min(topk, values.shape[-1])
        top_values = torch.topk(masked, k=k, dim=-1).values
        if k < topk:
            top_values = F.pad(top_values, (0, topk - k), value=-20.0)
        second_index = min(1, top_values.shape[1] - 1)
        fourth_index = min(3, top_values.shape[1] - 1)
        fifth_index = min(4, top_values.shape[1] - 1)
        margin_top = top_values[:, 0] - top_values[:, second_index]
        margin_tail = top_values[:, fourth_index] - top_values[:, fifth_index]
        statistics = torch.cat([probability.sum(dim=-1, keepdim=True), mean.unsqueeze(-1), std.unsqueeze(-1), entropy.unsqueeze(-1), top_values, margin_top.unsqueeze(-1), margin_tail.unsqueeze(-1), (mask.sum(dim=-1) / max(values.shape[-1], 1)).unsqueeze(-1)], dim=-1)
        return statistics.to(original_dtype)

    @staticmethod
    def _ordinal_distribution(logits: torch.Tensor, maximum_valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        thresholds = torch.arange(1, logits.shape[-1] + 1, device=logits.device).view(1, -1)
        valid = thresholds <= maximum_valid.long().unsqueeze(-1)
        masked_logits = logits.masked_fill(~valid, -20.0)
        raw_survival = torch.sigmoid(masked_logits) * valid.to(logits.dtype)
        # Project threshold probabilities to a valid non-increasing survival
        # curve.  The ordinal BCE still supervises every raw threshold logit,
        # while expected counts and PMFs now describe one coherent distribution.
        survival = torch.cummin(raw_survival, dim=-1).values
        expected = survival.sum(dim=-1)
        next_survival = torch.cat([survival[:, 1:], torch.zeros_like(survival[:, :1])], dim=-1)
        positive = (survival - next_survival).clamp_min(0.0)
        p_zero = (1.0 - survival[:, :1]).clamp_min(0.0)
        pmf = torch.cat([p_zero, positive], dim=-1)
        pmf = pmf / pmf.sum(dim=-1, keepdim=True).clamp_min(1e-08)
        return (masked_logits, expected, pmf)

    def forward(self, clinical_state: torch.Tensor, meta_state: torch.Tensor, keep_logits: torch.Tensor, add_logits: torch.Tensor, keep_domain: torch.Tensor, add_domain: torch.Tensor) -> dict[str, torch.Tensor]:
        keep_stats = self._domain_statistics(keep_logits, keep_domain)
        add_stats = self._domain_statistics(add_logits, add_domain)
        state = self.fusion(torch.cat([clinical_state, meta_state, keep_stats, add_stats], dim=-1))
        previous_count = keep_domain.sum(dim=-1)
        add_candidate_count = add_domain.sum(dim=-1).to(previous_count.dtype)
        raw_remove_logits = self.remove_head(state)
        raw_add_logits = self.add_head(state)
        max_remove_valid = torch.minimum(previous_count, previous_count.new_full(previous_count.shape, float(self.config.maximum_remove_count)))
        max_add_valid = torch.minimum(add_candidate_count, add_candidate_count.new_full(add_candidate_count.shape, float(self.config.maximum_add_count)))
        remove_logits, expected_remove, remove_pmf = self._ordinal_distribution(raw_remove_logits, max_remove_valid)
        add_ordinal_logits, expected_add, add_pmf = self._ordinal_distribution(raw_add_logits, max_add_valid)
        return {'count_state': state, 'keep_score_statistics': keep_stats, 'add_score_statistics': add_stats, 'remove_ordinal_logits': remove_logits, 'add_ordinal_logits': add_ordinal_logits, 'raw_remove_ordinal_logits': raw_remove_logits, 'raw_add_ordinal_logits': raw_add_logits, 'remove_count_pmf': remove_pmf, 'add_count_pmf': add_pmf, 'expected_remove_count': expected_remove, 'expected_add_count': expected_add, 'expected_keep_count': (previous_count - expected_remove).clamp_min(0.0), 'max_remove_valid': max_remove_valid.long(), 'max_add_valid': max_add_valid.long()}

class EditMedModel(nn.Module):
    """Final EDIT-Med: full-history directional editor plus cohort memory.

    Clinical added/removed/persistent code sets are retained only as
    transition-conditioned relations for the fixed training-only cohort bank.
    There is no standalone neural event encoder, event gate, event residual,
    event auxiliary objective, or event router in this architecture.
    """

    def __init__(
        self,
        vocab_sizes: tuple[int, int, int],
        config: TrainingConfig,
        variant: ModelVariantConfig,
        cohort_evidence_bank: dict[str, torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.vocab_sizes = vocab_sizes
        self.config = config
        self.variant = variant
        self.context_encoder = AnchorContextEncoder(vocab_sizes, config, variant)
        if variant.use_cohort_transition_evidence:
            if not cohort_evidence_bank:
                raise ValueError('Cohort evidence requires a non-empty training-only bank')
            self.cohort_evidence = CohortTransitionEvidence(cohort_evidence_bank, config)
        else:
            self.cohort_evidence = None
        self.cardinality_head = EditCardinalityHead(config)

    @torch.no_grad()
    def set_empirical_drug_biases(
        self,
        keep_bias: torch.Tensor,
        add_bias: torch.Tensor,
    ) -> None:
        self.context_encoder.set_empirical_drug_biases(keep_bias, add_bias)

    def forward(
        self,
        batch: dict[str, Any],
        *,
        cohort_evidence_factor: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        context = self.context_encoder(batch)
        base_keep_logits = context['base_keep_logits']
        base_add_logits = context['base_add_logits']
        zero_score = torch.zeros_like(base_keep_logits)

        if self.cohort_evidence is not None:
            cohort = self.cohort_evidence(batch, factor=cohort_evidence_factor)
        else:
            cohort = {
                'keep_score': zero_score,
                'add_score': zero_score,
                'keep_residual': zero_score,
                'add_residual': zero_score,
                'raw_keep_residual': zero_score,
                'raw_add_residual': zero_score,
                'factor': base_keep_logits.new_zeros((base_keep_logits.shape[0],)),
            }

        if self.variant.use_generation_mode:
            keep_logits = base_keep_logits
            add_logits = base_add_logits
            keep_domain = torch.zeros_like(batch['prev_med_target'])
            add_domain = torch.ones_like(batch['prev_med_target'])
            keep_probability = torch.zeros_like(keep_logits)
            add_probability = torch.sigmoid(add_logits)
            final_probability = add_probability
        else:
            keep_logits = base_keep_logits + cohort['keep_residual']
            add_logits = base_add_logits + cohort['add_residual']
            keep_domain = batch['prev_med_target']
            add_domain = 1.0 - keep_domain
            keep_probability = torch.sigmoid(keep_logits) * keep_domain
            add_probability = torch.sigmoid(add_logits) * add_domain
            final_probability = keep_probability + add_probability

        cardinality = self.cardinality_head(
            context['clinical_state'],
            context['meta_state'],
            keep_logits,
            add_logits,
            keep_domain,
            add_domain,
        )
        if self.variant.use_generation_mode:
            generated_count = add_probability.sum(dim=-1)
            cardinality['expected_remove_count'] = torch.zeros_like(
                generated_count
            )
            cardinality['expected_keep_count'] = torch.zeros_like(
                generated_count
            )
            cardinality['expected_add_count'] = generated_count
            cardinality['max_remove_valid'] = torch.zeros_like(
                cardinality['max_remove_valid']
            )
        return {
            'keep_logits': keep_logits,
            'add_logits': add_logits,
            'base_keep_logits': base_keep_logits,
            'base_add_logits': base_add_logits,
            'cohort_keep_score': cohort['keep_score'],
            'cohort_add_score': cohort['add_score'],
            'cohort_keep_residual': cohort['keep_residual'],
            'cohort_add_residual': cohort['add_residual'],
            'cohort_raw_keep_residual': cohort['raw_keep_residual'],
            'cohort_raw_add_residual': cohort['raw_add_residual'],
            'cohort_evidence_factor': cohort['factor'],
            'candidate_mask': add_domain,
            'effective_prev_med_target': keep_domain,
            'effective_keep_target': (
                torch.zeros_like(batch['keep_target'])
                if self.variant.use_generation_mode
                else batch['keep_target']
            ),
            'effective_add_target': (
                batch['curr_med_target']
                if self.variant.use_generation_mode
                else batch['add_target']
            ),
            'effective_remove_count_target': (
                torch.zeros_like(batch['remove_count_target'])
                if self.variant.use_generation_mode
                else batch['remove_count_target']
            ),
            'effective_add_count_target': (
                batch['current_count_target']
                if self.variant.use_generation_mode
                else batch['add_count_target']
            ),
            'generation_mode': keep_domain.new_full(
                (keep_domain.shape[0],),
                float(self.variant.use_generation_mode),
            ),
            'keep_probability': keep_probability,
            'add_probability': add_probability,
            'final_probability': final_probability,
            'probability_keep_count': keep_probability.sum(dim=-1),
            'probability_add_count': add_probability.sum(dim=-1),
            'clinical_state': context['clinical_state'],
            'history_state_norm': context['history_state'].norm(dim=-1),
            'history_visit_count': batch['history_visit_count'].float(),
            'shared_drug_state_norm': context['shared_drug_state'].norm(dim=-1).mean(dim=-1),
            'cohort_keep_residual_norm': cohort['keep_residual'].norm(dim=-1),
            'cohort_add_residual_norm': cohort['add_residual'].norm(dim=-1),
            **cardinality,
        }

def masked_binary_cross_entropy(logits: torch.Tensor, target: torch.Tensor, domain: torch.Tensor, positive_weight: torch.Tensor) -> torch.Tensor:
    values = logits.float().clamp(-30.0, 30.0)
    target = target.float()
    domain = domain.float()
    raw = F.binary_cross_entropy_with_logits(values, target, reduction='none', pos_weight=positive_weight.float()) * domain
    return raw.sum(dim=-1) / domain.sum(dim=-1).clamp_min(1.0)

def hard_negative_pairwise_loss(logits: torch.Tensor, target: torch.Tensor, domain: torch.Tensor, maximum_hard_negatives: int) -> torch.Tensor:
    values = logits.float().clamp(-30.0, 30.0)
    target = target.float()
    domain = domain.float()
    losses: list[torch.Tensor] = []
    for row in range(values.shape[0]):
        positive = values[row][(target[row] > 0.5) & (domain[row] > 0.5)]
        negative = values[row][(target[row] <= 0.5) & (domain[row] > 0.5)]
        if positive.numel() == 0 or negative.numel() == 0:
            losses.append(values.new_zeros(()))
            continue
        hard = torch.topk(negative, k=min(maximum_hard_negatives, negative.numel())).values
        losses.append(F.softplus(-(positive.unsqueeze(1) - hard.unsqueeze(0))).mean())
    return torch.stack(losses)

def tversky_loss(probability: torch.Tensor, target: torch.Tensor, alpha: float, beta: float) -> torch.Tensor:
    probability = probability.float().clamp(0.0, 1.0)
    target = target.float()
    true_positive = (probability * target).sum(dim=-1)
    false_positive = (probability * (1.0 - target)).sum(dim=-1)
    false_negative = ((1.0 - probability) * target).sum(dim=-1)
    score = (true_positive + 1e-06) / (true_positive + alpha * false_positive + beta * false_negative + 1e-06)
    return 1.0 - score

def ordinal_survival_loss(logits: torch.Tensor, target_count: torch.Tensor, maximum_valid: torch.Tensor) -> torch.Tensor:
    values = logits.float().clamp(-30.0, 30.0)
    thresholds = torch.arange(1, values.shape[-1] + 1, device=values.device).view(1, -1)
    valid = thresholds <= maximum_valid.long().unsqueeze(-1)
    target = thresholds <= target_count.long().unsqueeze(-1)
    raw = F.binary_cross_entropy_with_logits(values, target.float(), reduction='none')
    raw = raw * valid.float()
    return raw.sum(dim=-1) / valid.float().sum(dim=-1).clamp_min(1.0)

def _weighted_average(values: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    values = values.float()
    weight = weight.float()
    return (values * weight).sum() / weight.sum().clamp_min(1e-08)

def compute_training_objective(output: dict[str, torch.Tensor], batch: dict[str, Any], config: TrainingConfig, variant: ModelVariantConfig, keep_positive_weight: torch.Tensor, add_positive_weight: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
    previous_domain = output.get(
        'effective_prev_med_target', batch['prev_med_target']
    )
    addition_domain = output.get(
        'candidate_mask', 1.0 - previous_domain
    )
    keep_target = output.get(
        'effective_keep_target', batch['keep_target']
    )
    add_target = output.get(
        'effective_add_target', batch['add_target']
    )
    remove_count_target = output.get(
        'effective_remove_count_target', batch['remove_count_target']
    )
    add_count_target = output.get(
        'effective_add_count_target', batch['add_count_target']
    )
    effective_add_positive_weight = (
        torch.ones_like(add_positive_weight)
        if variant.use_generation_mode
        else add_positive_weight
    )
    patient_weight = batch['patient_macro_weight']
    keep_per_patient = masked_binary_cross_entropy(output['keep_logits'], keep_target, previous_domain, keep_positive_weight)
    add_per_patient = masked_binary_cross_entropy(
        output['add_logits'],
        add_target,
        addition_domain,
        effective_add_positive_weight,
    )
    if variant.use_directional_ranking_objective:
        keep_rank_per_patient = hard_negative_pairwise_loss(output['keep_logits'], keep_target, previous_domain, config.maximum_keep_hard_negatives)
        add_rank_per_patient = hard_negative_pairwise_loss(output['add_logits'], add_target, addition_domain, config.maximum_add_hard_negatives)
    else:
        keep_rank_per_patient = torch.zeros_like(keep_per_patient)
        add_rank_per_patient = torch.zeros_like(add_per_patient)
    remove_count_per_patient = ordinal_survival_loss(output['remove_ordinal_logits'], remove_count_target, output['max_remove_valid'])
    add_count_per_patient = ordinal_survival_loss(output['add_ordinal_logits'], add_count_target, output['max_add_valid'])
    count_per_patient = 0.5 * (remove_count_per_patient + add_count_per_patient)
    if variant.use_cardinality_consistency_objective:
        count_expectation_per_patient = 0.5 * (F.smooth_l1_loss(output['expected_remove_count'].float(), remove_count_target.float(), reduction='none') + F.smooth_l1_loss(output['expected_add_count'].float(), add_count_target.float(), reduction='none'))
        probability_count_per_patient = 0.5 * (F.smooth_l1_loss(previous_domain.sum(dim=-1) - output['probability_keep_count'].float(), remove_count_target.float(), reduction='none') + F.smooth_l1_loss(output['probability_add_count'].float(), add_count_target.float(), reduction='none'))
    else:
        count_expectation_per_patient = torch.zeros_like(count_per_patient)
        probability_count_per_patient = torch.zeros_like(count_per_patient)
    if variant.use_set_overlap_objective:
        set_per_patient = tversky_loss(output['final_probability'], batch['curr_med_target'], config.tversky_false_positive_weight, config.tversky_false_negative_weight)
    else:
        set_per_patient = torch.zeros_like(count_per_patient)
    keep_loss = _weighted_average(keep_per_patient, patient_weight)
    add_loss = _weighted_average(add_per_patient, patient_weight)
    keep_rank = _weighted_average(keep_rank_per_patient, patient_weight)
    add_rank = _weighted_average(add_rank_per_patient, patient_weight)
    ordinal_count = _weighted_average(count_per_patient, patient_weight)
    count_expectation = _weighted_average(count_expectation_per_patient, patient_weight)
    probability_count = _weighted_average(probability_count_per_patient, patient_weight)
    set_loss = _weighted_average(set_per_patient, patient_weight)
    total = config.keep_classification_weight * keep_loss + config.add_classification_weight * add_loss + config.keep_ranking_weight * keep_rank + config.add_ranking_weight * add_rank + config.ordinal_cardinality_weight * ordinal_count + config.cardinality_expectation_weight * count_expectation + config.probability_cardinality_weight * probability_count + config.set_overlap_weight * set_loss
    diagnostics = {'total': float(total.detach().item()), 'keep': float(keep_loss.detach().item()), 'add': float(add_loss.detach().item()), 'keep_rank': float(keep_rank.detach().item()), 'add_rank': float(add_rank.detach().item()), 'ordinal_count': float(ordinal_count.detach().item()), 'count_expectation': float(count_expectation.detach().item()), 'probability_count': float(probability_count.detach().item()), 'tversky': float(set_loss.detach().item()), 'cohort_evidence_factor': float(output['cohort_evidence_factor'].float().mean().detach().item())}
    return (total, diagnostics)

def nonfinite_tensor_names(mapping: dict[str, Any]) -> list[str]:
    return [name for name, value in mapping.items() if torch.is_tensor(value) and value.is_floating_point() and (not torch.isfinite(value).all())]

def gradient_norm_and_finiteness(model: nn.Module) -> tuple[torch.Tensor, bool]:
    total: torch.Tensor | None = None
    for parameter in model.parameters():
        if parameter.grad is None:
            continue
        gradient = parameter.grad.detach().float()
        if not torch.isfinite(gradient).all():
            return (gradient.new_tensor(float('nan')), False)
        squared_norm = gradient.square().sum()
        total = squared_norm if total is None else total + squared_norm
    if total is None:
        total = torch.zeros(())
    return (torch.sqrt(total.clamp_min(0.0)), True)

def save_numerical_debug(path: str | Path, raw_batch: dict[str, Any], output: dict[str, Any], diagnostics: dict[str, float] | None, reason: str, step: int) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    batch_snapshot = {key: value.detach().cpu() if torch.is_tensor(value) else value for key, value in raw_batch.items()}
    output_summary: dict[str, Any] = {}
    for key, value in output.items():
        if not torch.is_tensor(value):
            continue
        tensor = value.detach().float()
        finite = torch.isfinite(tensor)
        output_summary[key] = {'shape': list(tensor.shape), 'all_finite': bool(finite.all().item()), 'minimum': float(tensor[finite].min().item()) if finite.any() else None, 'maximum': float(tensor[finite].max().item()) if finite.any() else None}
    torch.save({'reason': reason, 'step': int(step), 'batch': batch_snapshot, 'output_summary': output_summary, 'diagnostics': diagnostics or {}}, path)

def cohort_evidence_factor_for_epoch(
    epoch_index: int,
    config: TrainingConfig,
    variant: ModelVariantConfig,
) -> float:
    """Linearly introduce verified cohort memory without an event branch."""
    if not variant.use_cohort_transition_evidence:
        return 0.0
    warmup = max(int(config.cohort_warmup_epochs), 0)
    if warmup == 0:
        return 1.0
    return min(float(epoch_index + 1) / float(warmup), 1.0)


def checkpoint_selection_start_epoch(
    config: TrainingConfig,
    variant: ModelVariantConfig,
) -> int:
    if not variant.use_cohort_transition_evidence:
        return 0
    return max(int(config.cohort_warmup_epochs) - 1, 0)

def train_one_epoch(model: EditMedModel, dataloader: DataLoader, optimizer: torch.optim.Optimizer, scaler: Any, device: torch.device, config: TrainingConfig, variant: ModelVariantConfig, keep_positive_weight: torch.Tensor, add_positive_weight: torch.Tensor, cohort_evidence_factor: float, debug_path: str | Path) -> dict[str, float]:
    model.train()
    if variant.experiment_id == 'editmed_addbranch_finetune':
        # Keep every frozen module deterministic. Only the existing
        # Add-specific adapter/head remain in training mode.
        model.eval()
        model.context_encoder.evidence_fusion.add_adapter.train()
        model.context_encoder.add_head.train()
    totals: dict[str, list[float]] = defaultdict(list)
    mixed_precision = bool(config.use_mixed_precision and device.type == 'cuda')
    nonfinite_batches = 0
    successful_steps = 0
    for step, raw_batch in enumerate(dataloader):
        batch = move_batch_to_device(raw_batch, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=mixed_precision):
            output = model(batch, cohort_evidence_factor=cohort_evidence_factor)
        invalid_outputs = nonfinite_tensor_names(output)
        if invalid_outputs:
            nonfinite_batches += 1
            save_numerical_debug(debug_path, raw_batch, output, None, f'non-finite outputs: {invalid_outputs}', step)
            if nonfinite_batches > config.maximum_nonfinite_batches_per_epoch:
                raise FloatingPointError(f'Repeated non-finite outputs; inspect {debug_path}')
            continue
        loss, diagnostics = compute_training_objective(output, batch, config, variant, keep_positive_weight, add_positive_weight)
        if not torch.isfinite(loss):
            nonfinite_batches += 1
            save_numerical_debug(debug_path, raw_batch, output, diagnostics, 'non-finite loss', step)
            if nonfinite_batches > config.maximum_nonfinite_batches_per_epoch:
                raise FloatingPointError(f'Repeated non-finite losses; inspect {debug_path}')
            continue
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        gradient_norm, gradients_finite = gradient_norm_and_finiteness(model)
        if not gradients_finite or not torch.isfinite(gradient_norm):
            nonfinite_batches += 1
            optimizer.zero_grad(set_to_none=True)
            save_numerical_debug(debug_path, raw_batch, output, diagnostics, 'non-finite gradient', step)
            if scaler.is_enabled():
                scaler.update(new_scale=max(float(scaler.get_scale()) / 2.0, 1.0))
            if nonfinite_batches > config.maximum_nonfinite_batches_per_epoch:
                raise FloatingPointError(f'Repeated non-finite gradients; inspect {debug_path}')
            continue
        nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip_norm)
        scaler.step(optimizer)
        scaler.update()
        successful_steps += 1
        for key, value in diagnostics.items():
            totals[key].append(value)
        totals['gradient_norm'].append(float(gradient_norm.item()))
        progress(f'\r[train] step {step + 1:03d}/{len(dataloader):03d}')
    print()
    if successful_steps == 0:
        raise RuntimeError(f'No optimizer step succeeded; inspect {debug_path}')
    summary = {key: safe_mean(values) for key, values in totals.items()}
    summary['successful_steps'] = float(successful_steps)
    summary['nonfinite_batches'] = float(nonfinite_batches)
    return summary

def _safe_average_precision(target: np.ndarray, probability: np.ndarray) -> float:
    if target.sum() <= 0:
        return 0.0
    try:
        return float(average_precision_score(target, probability))
    except ValueError:
        return 0.0

def patient_macro_metrics(patient_ids: np.ndarray, transition_ids: np.ndarray, targets: np.ndarray, predictions: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    """Average visit metrics within patients, then average across patients."""
    by_patient: dict[int, list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]] = defaultdict(list)
    for row in range(len(patient_ids)):
        by_patient[int(patient_ids[row])].append((int(transition_ids[row]), targets[row], predictions[row], probabilities[row]))
    patient_results: list[dict[str, float]] = []
    for visits in by_patient.values():
        visits.sort(key=lambda item: item[0])
        visit_results: list[dict[str, float]] = []
        for _, target, prediction, probability in visits:
            intersection = float((target * prediction).sum())
            predicted_count = float(prediction.sum())
            true_count = float(target.sum())
            union = predicted_count + true_count - intersection
            precision = intersection / max(predicted_count, 1.0)
            recall = intersection / max(true_count, 1.0)
            visit_results.append({'ja': intersection / max(union, 1.0), 'prauc': _safe_average_precision(target, probability), 'p': precision, 'r': recall, 'f1': 2.0 * precision * recall / max(precision + recall, 1e-08)})
        patient_results.append({key: float(np.mean([row[key] for row in visit_results])) for key in visit_results[0]})
    if not patient_results:
        return {key: 0.0 for key in ('ja', 'prauc', 'p', 'r', 'f1')}
    return {key: float(np.mean([row[key] for row in patient_results])) for key in patient_results[0]}

def decode_calibrated_cardinalities(cache: dict[str, torch.Tensor], calibration: CardinalityCalibration) -> tuple[torch.Tensor, torch.Tensor]:
    previous_count = cache.get('effective_prev_med_target', cache['prev_med_target']).sum(dim=-1)
    probability_remove = (previous_count - cache['probability_keep_count']).clamp_min(0.0)
    probability_add = cache['probability_add_count'].clamp_min(0.0)
    remove_blend = float(np.clip(calibration.remove_probability_blend, 0.0, 1.0))
    add_blend = float(np.clip(calibration.add_probability_blend, 0.0, 1.0))
    remove_source = (1.0 - remove_blend) * cache['expected_remove_count'] + remove_blend * probability_remove
    add_source = (1.0 - add_blend) * cache['expected_add_count'] + add_blend * probability_add
    remove = torch.round(calibration.remove_scale * remove_source + calibration.remove_bias).clamp_min(0.0)
    add = torch.round(calibration.add_scale * add_source + calibration.add_bias).clamp_min(0.0)
    remove = torch.minimum(remove, previous_count)
    add = torch.minimum(add, cache['candidate_mask'].sum(dim=-1))
    return (remove.long(), add.long())

def decode_prescription(cache: dict[str, torch.Tensor], remove_count: torch.Tensor, add_count: torch.Tensor) -> torch.Tensor:
    """Apply direction-specific top-k reconstruction without DDI intervention."""
    previous = cache.get('effective_prev_med_target', cache['prev_med_target'])
    prediction = torch.zeros_like(previous)
    for row in range(previous.shape[0]):
        previous_ids = torch.where(previous[row] > 0.5)[0]
        keep_number = max(int(previous_ids.numel()) - int(remove_count[row]), 0)
        if keep_number > 0:
            keep_scores = cache['keep_logits'][row, previous_ids]
            selected_keep = previous_ids[torch.topk(keep_scores, k=min(keep_number, previous_ids.numel())).indices]
            prediction[row, selected_keep] = 1.0
        candidate_ids = torch.where(cache['candidate_mask'][row] > 0.5)[0]
        addition_number = min(int(add_count[row]), int(candidate_ids.numel()))
        if addition_number > 0:
            add_scores = cache['add_logits'][row, candidate_ids]
            selected_add = candidate_ids[torch.topk(add_scores, k=addition_number).indices]
            prediction[row, selected_add] = 1.0
    return prediction
_DEFAULT_JACCARD_TOLERANCE = 0.0005

def _ranking_prefix_statistics(cache: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    previous = cache.get('effective_prev_med_target', cache['prev_med_target']) > 0.5
    candidate = cache['candidate_mask'] > 0.5
    keep_order = torch.argsort(cache['keep_logits'].masked_fill(~previous, -1000000000.0), dim=-1, descending=True)
    add_order = torch.argsort(cache['add_logits'].masked_fill(~candidate, -1000000000.0), dim=-1, descending=True)
    return {'keep_cumulative': torch.cumsum(torch.gather(cache.get('effective_keep_target', cache['keep_target']), 1, keep_order), dim=-1), 'add_cumulative': torch.cumsum(torch.gather(cache.get('effective_add_target', cache['add_target']), 1, add_order), dim=-1), 'true_size': cache['curr_med_target'].sum(dim=-1), 'weight': cache['patient_macro_weight'].float(), 'previous_count': cache.get('effective_prev_med_target', cache['prev_med_target']).sum(dim=-1).long(), 'candidate_count': cache['candidate_mask'].sum(dim=-1).long()}

def _weighted_jaccard(remove_count: torch.Tensor, add_count: torch.Tensor, statistics: dict[str, torch.Tensor]) -> float:
    keep_count = (statistics['previous_count'] - remove_count.long()).clamp_min(0)
    add_count = torch.minimum(add_count.long(), statistics['candidate_count'])
    rows = torch.arange(keep_count.shape[0], device=keep_count.device)
    keep_intersection = torch.zeros_like(statistics['true_size'])
    add_intersection = torch.zeros_like(statistics['true_size'])
    valid_keep = keep_count > 0
    valid_add = add_count > 0
    if valid_keep.any():
        keep_intersection[valid_keep] = statistics['keep_cumulative'][rows[valid_keep], keep_count[valid_keep] - 1]
    if valid_add.any():
        add_intersection[valid_add] = statistics['add_cumulative'][rows[valid_add], add_count[valid_add] - 1]
    intersection = keep_intersection + add_intersection
    predicted_size = keep_count.float() + add_count.float()
    union = predicted_size + statistics['true_size'] - intersection
    sample_jaccard = intersection / union.clamp_min(1.0)
    weight = statistics['weight']
    return float((sample_jaccard * weight).sum() / weight.sum().clamp_min(1e-08))

def _weighted_count_mae(remove_count: torch.Tensor, add_count: torch.Tensor, cache: dict[str, torch.Tensor]) -> float:
    error = 0.5 * ((remove_count.float() - cache.get('effective_remove_count_target', cache['remove_count_target']).float()).abs() + (add_count.float() - cache.get('effective_add_count_target', cache['add_count_target']).float()).abs())
    weight = cache['patient_macro_weight'].float()
    return float((error * weight).sum() / weight.sum().clamp_min(1e-08))

def _calibration_distance(calibration: CardinalityCalibration) -> float:
    return float(
        abs(calibration.remove_scale - 1.0)
        + abs(calibration.add_scale - 1.0)
        + 0.25 * abs(calibration.remove_bias)
        + 0.25 * abs(calibration.add_bias)
        + 0.10 * abs(calibration.remove_probability_blend)
        + 0.10 * abs(calibration.add_probability_blend)
    )

def _evaluate(cache: dict[str, torch.Tensor], statistics: dict[str, torch.Tensor], calibration: CardinalityCalibration) -> CardinalityCalibration:
    remove_count, add_count = decode_calibrated_cardinalities(cache, calibration)
    calibration.validation_jaccard = _weighted_jaccard(remove_count, add_count, statistics)
    calibration.validation_count_mae = _weighted_count_mae(remove_count, add_count, cache)
    calibration.selection_score = calibration.validation_jaccard
    return calibration

def _select_jaccard_first(candidates: list[CardinalityCalibration], tolerance: float) -> CardinalityCalibration:
    best_jaccard = max((item.validation_jaccard for item in candidates))
    near_best = [item for item in candidates if item.validation_jaccard >= best_jaccard - tolerance]
    return min(near_best, key=lambda item: (item.validation_count_mae, _calibration_distance(item), -item.validation_jaccard))

def fit_cardinality_calibration(cache: dict[str, torch.Tensor], config: TrainingConfig) -> CardinalityCalibration:
    """Fit validation-only Remove/Add count calibration using Jaccard first.

    In addition to affine scale/bias, the decoder may blend the global count
    head with the sum of local direction probabilities.  Blend=0 exactly
    recovers the former decoder.  Test labels are never used.
    """
    if bool(getattr(config, 'disable_validation_calibration', False)):
        statistics = _ranking_prefix_statistics(cache)
        return _evaluate(
            cache,
            statistics,
            CardinalityCalibration(),
        )

    scales = np.linspace(float(config.calibration_scale_minimum), float(config.calibration_scale_maximum), int(config.calibration_scale_steps), dtype=np.float64)
    biases = np.linspace(float(config.calibration_bias_minimum), float(config.calibration_bias_maximum), int(config.calibration_bias_steps), dtype=np.float64)
    blends = np.linspace(0.0, 1.0, max(int(config.calibration_probability_blend_steps), 1), dtype=np.float64)
    tolerance = float(getattr(config, 'calibration_jaccard_tolerance', _DEFAULT_JACCARD_TOLERANCE))
    statistics = _ranking_prefix_statistics(cache)
    current = _evaluate(cache, statistics, CardinalityCalibration())
    for _ in range(int(config.calibration_refinement_rounds)):
        for direction in ('remove', 'add'):
            candidates: list[CardinalityCalibration] = []
            for blend in blends:
                for scale in scales:
                    for bias in biases:
                        values = asdict(current)
                        values[f'{direction}_scale'] = float(scale)
                        values[f'{direction}_bias'] = float(bias)
                        values[f'{direction}_probability_blend'] = float(blend)
                        candidate = CardinalityCalibration(**values)
                        candidates.append(_evaluate(cache, statistics, candidate))
            current = _select_jaccard_first(candidates, tolerance)
    return current

def load_ddi_matrix(value: Any, medication_vocabulary_size: int) -> torch.Tensor:
    """Normalize common DDI representations to a symmetric binary matrix."""
    matrix = torch.zeros((medication_vocabulary_size, medication_vocabulary_size), dtype=torch.float32)
    if value is None:
        return matrix
    if isinstance(value, dict):
        for key in ('ddi_A', 'ddi_adj', 'adj', 'matrix', 'ddi_matrix'):
            if key in value:
                return load_ddi_matrix(value[key], medication_vocabulary_size)
        for key in ('pairs', 'edges', 'ddi_pairs', 'ddi_edges'):
            if key in value:
                return load_ddi_matrix(value[key], medication_vocabulary_size)
    elif torch.is_tensor(value) and value.ndim == 2:
        height = min(value.shape[0], medication_vocabulary_size)
        width = min(value.shape[1], medication_vocabulary_size)
        matrix[:height, :width] = value[:height, :width].detach().float().cpu()
    elif isinstance(value, np.ndarray) and value.ndim == 2:
        height = min(value.shape[0], medication_vocabulary_size)
        width = min(value.shape[1], medication_vocabulary_size)
        matrix[:height, :width] = torch.from_numpy(value[:height, :width]).float()
    elif isinstance(value, (list, tuple, set)):
        items = list(value)
        if items and isinstance(items[0], (list, tuple)) and (len(items[0]) >= 2):
            for edge in items:
                first, second = (int(edge[0]), int(edge[1]))
                if 0 <= first < medication_vocabulary_size and 0 <= second < medication_vocabulary_size:
                    matrix[first, second] = 1.0
                    matrix[second, first] = 1.0
        elif items:
            return load_ddi_matrix(np.asarray(items), medication_vocabulary_size)
    matrix = (matrix + matrix.T > 0).float()
    matrix.fill_diagonal_(0.0)
    return matrix

def _normalized_sets(medication_sets: Sequence[Sequence[int]], vocabulary_size: int) -> list[list[int]]:
    return [sorted({int(index) for index in medication_set if 0 <= int(index) < vocabulary_size}) for medication_set in medication_sets]

def ddi_prediction_diagnostics(predicted_sets: Sequence[Sequence[int]], ddi_adjacency: torch.Tensor | None, reference_sets: Sequence[Sequence[int]] | None=None) -> dict[str, float]:
    """Audit observed DDI, graph coverage, and composition under one graph.

    ``independent_marginal_ddi_rate`` is the DDI rate expected if medications
    were paired independently according to the model's own marginal prediction
    frequencies. Comparing it with the observed rate separates a frequency
    effect from additional pairwise avoidance.
    """
    missing = {'ddi': float('nan'), 'ddi_pairs_per_visit': float('nan'), 'predicted_ddi_node_coverage': float('nan'), 'reference_ddi_node_coverage': float('nan'), 'independent_marginal_ddi_rate': float('nan'), 'reference_ddi_pair_recall': float('nan')}
    if ddi_adjacency is None:
        return missing
    adjacency = ddi_adjacency.detach().float().cpu()
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError(f'DDI adjacency must be square, got {tuple(adjacency.shape)}')
    vocabulary_size = int(adjacency.shape[0])
    predicted = _normalized_sets(predicted_sets, vocabulary_size)
    reference = _normalized_sets(reference_sets, vocabulary_size) if reference_sets is not None else None
    if reference is not None and len(reference) != len(predicted):
        raise ValueError('Predicted and reference medication-set counts must match')
    interacting_pairs = 0.0
    all_pairs = 0.0
    predicted_occurrences = 0.0
    predicted_covered_occurrences = 0.0
    reference_occurrences = 0.0
    reference_covered_occurrences = 0.0
    reference_ddi_pairs = 0.0
    recovered_reference_ddi_pairs = 0.0
    nonisolated = adjacency.sum(dim=1) > 0
    marginal_counts = torch.zeros(vocabulary_size, dtype=torch.float64)
    for row, predicted_set in enumerate(predicted):
        predicted_ids = torch.as_tensor(predicted_set, dtype=torch.long)
        if predicted_ids.numel() > 0:
            marginal_counts[predicted_ids] += 1.0
            predicted_occurrences += float(predicted_ids.numel())
            predicted_covered_occurrences += float(nonisolated[predicted_ids].sum().item())
        if predicted_ids.numel() >= 2:
            submatrix = adjacency.index_select(0, predicted_ids).index_select(1, predicted_ids)
            interacting_pairs += float(torch.triu(submatrix, diagonal=1).sum().item())
            count = int(predicted_ids.numel())
            all_pairs += count * (count - 1) / 2.0
        if reference is None:
            continue
        reference_ids = torch.as_tensor(reference[row], dtype=torch.long)
        if reference_ids.numel() > 0:
            reference_occurrences += float(reference_ids.numel())
            reference_covered_occurrences += float(nonisolated[reference_ids].sum().item())
        if reference_ids.numel() < 2:
            continue
        reference_submatrix = adjacency.index_select(0, reference_ids).index_select(1, reference_ids)
        reference_edges = torch.triu(reference_submatrix, diagonal=1)
        reference_ddi_pairs += float(reference_edges.sum().item())
        if predicted_ids.numel() == 0:
            continue
        predicted_mask = torch.zeros(vocabulary_size, dtype=torch.bool)
        predicted_mask[predicted_ids] = True
        retained = predicted_mask[reference_ids]
        recovered_reference_ddi_pairs += float((reference_edges * retained.unsqueeze(0).float() * retained.unsqueeze(1).float()).sum().item())
    visits = max(len(predicted), 1)
    marginal_probability = marginal_counts / visits
    pair_weight = torch.outer(marginal_probability, marginal_probability)
    pair_weight = torch.triu(pair_weight, diagonal=1)
    marginal_denominator = float(pair_weight.sum().item())
    marginal_numerator = float((pair_weight * adjacency.double()).sum().item())
    return {'ddi': interacting_pairs / max(all_pairs, 1.0), 'ddi_pairs_per_visit': interacting_pairs / visits, 'predicted_ddi_node_coverage': predicted_covered_occurrences / max(predicted_occurrences, 1.0), 'reference_ddi_node_coverage': reference_covered_occurrences / max(reference_occurrences, 1.0) if reference is not None else float('nan'), 'independent_marginal_ddi_rate': marginal_numerator / max(marginal_denominator, 1e-12), 'reference_ddi_pair_recall': recovered_reference_ddi_pairs / max(reference_ddi_pairs, 1.0) if reference is not None else float('nan')}

def observed_ddi_rate(medication_sets: Sequence[Sequence[int]], ddi_adjacency: torch.Tensor | None) -> tuple[float, float]:
    """Return pair-normalized DDI rate and mean DDI pairs per prescription."""
    diagnostics = ddi_prediction_diagnostics(medication_sets, ddi_adjacency)
    return (diagnostics['ddi'], diagnostics['ddi_pairs_per_visit'])

def _progress(message: str) -> None:
    print(message, end='', flush=True)

@torch.no_grad()
def collect_prediction_cache(
    model: EditMedModel,
    dataloader: DataLoader,
    device: torch.device,
    split_name: str,
    cohort_evidence_factor: float = 1.0,
) -> dict[str, Any]:
    model.eval()
    store: dict[str, list[torch.Tensor]] = defaultdict(list)
    raw_items: list[dict[str, Any]] = []
    output_keys = (
        'keep_logits',
        'add_logits',
        'base_keep_logits',
        'base_add_logits',
        'cohort_keep_score',
        'cohort_add_score',
        'cohort_keep_residual',
        'cohort_add_residual',
        'cohort_evidence_factor',
        'candidate_mask',
        'effective_prev_med_target',
        'effective_keep_target',
        'effective_add_target',
        'effective_remove_count_target',
        'effective_add_count_target',
        'generation_mode',
        'keep_probability',
        'add_probability',
        'final_probability',
        'remove_ordinal_logits',
        'add_ordinal_logits',
        'remove_count_pmf',
        'add_count_pmf',
        'expected_remove_count',
        'expected_add_count',
        'expected_keep_count',
        'probability_keep_count',
        'probability_add_count',
        'clinical_state',
        'history_state_norm',
        'history_visit_count',
        'shared_drug_state_norm',
        'cohort_keep_residual_norm',
        'cohort_add_residual_norm',
    )
    batch_keys = (
        'prev_med_target',
        'curr_med_target',
        'keep_target',
        'add_target',
        'keep_count_target',
        'add_count_target',
        'remove_count_target',
        'current_count_target',
        'patient_macro_weight',
        'patient_id',
        'transition_id',
    )
    for step, raw_batch in enumerate(dataloader):
        batch = move_batch_to_device(raw_batch, device)
        output = model(batch, cohort_evidence_factor=cohort_evidence_factor)
        invalid = nonfinite_tensor_names(output)
        if invalid:
            raise FloatingPointError(f'Non-finite outputs during {split_name}: {invalid}')
        for key in output_keys:
            store[key].append(output[key].detach().cpu())
        for key in batch_keys:
            store[key].append(batch[key].detach().cpu())
        raw_items.extend(raw_batch['raw_batch'])
        _progress(f'\r[{split_name}] cache {step + 1:03d}/{len(dataloader):03d}')
    print()
    cache: dict[str, Any] = {key: torch.cat(values, dim=0) for key, values in store.items()}
    cache['raw_items'] = raw_items
    return cache

def _safe_average_precision(target: np.ndarray, probability: np.ndarray) -> float:
    if target.sum() <= 0:
        return 0.0
    try:
        return float(average_precision_score(target, probability))
    except ValueError:
        return 0.0

def ranking_diagnostics(cache: dict[str, Any]) -> dict[str, float]:
    previous = cache.get('effective_prev_med_target', cache['prev_med_target'])
    keep_target = cache.get('effective_keep_target', cache.get('effective_keep_target', cache['keep_target']))
    add_target = cache.get('effective_add_target', cache.get('effective_add_target', cache['add_target']))
    candidate = cache['candidate_mask']

    def micro_ap(score: torch.Tensor, target: torch.Tensor, domain: torch.Tensor) -> float:
        selected_score = score[domain > 0.5].numpy()
        selected_target = target[domain > 0.5].numpy()
        return _safe_average_precision(selected_target, selected_score)
    keep_recalls: list[float] = []
    add_recalls: list[float] = []
    candidate_recalls: list[float] = []
    for row in range(previous.shape[0]):
        keep_k = int(keep_target[row].sum().item())
        add_k = int(add_target[row].sum().item())
        previous_ids = torch.where(previous[row] > 0.5)[0]
        candidate_ids = torch.where(candidate[row] > 0.5)[0]
        if keep_k > 0 and previous_ids.numel() > 0:
            chosen = previous_ids[torch.topk(cache['keep_logits'][row, previous_ids], k=min(keep_k, previous_ids.numel())).indices]
            keep_recalls.append(float(keep_target[row, chosen].sum().item() / keep_k))
        if add_k > 0:
            if candidate_ids.numel() > 0:
                chosen = candidate_ids[torch.topk(cache['add_logits'][row, candidate_ids], k=min(add_k, candidate_ids.numel())).indices]
                add_recalls.append(float(add_target[row, chosen].sum().item() / add_k))
            candidate_recalls.append(float((candidate[row] * add_target[row]).sum().item() / add_k))

    def mean(values: list[float]) -> float:
        return float(np.mean(values)) if values else 0.0
    return {'keep_micro_ap': micro_ap(cache['keep_logits'], keep_target, previous), 'add_micro_ap': micro_ap(cache['add_logits'], add_target, 1.0 - previous), 'keep_recall_at_true_k': mean(keep_recalls), 'add_recall_at_true_k': mean(add_recalls), 'candidate_recall': mean(candidate_recalls), 'remove_count_mae_raw': float((cache['expected_remove_count'] - cache.get('effective_remove_count_target', cache['remove_count_target']).float()).abs().mean()), 'add_count_mae_raw': float((cache['expected_add_count'] - cache.get('effective_add_count_target', cache['add_count_target']).float()).abs().mean())}

def evaluate_predictions(cache: dict[str, Any], prediction: torch.Tensor, split_name: str, ddi_adjacency: torch.Tensor | None) -> dict[str, Any]:
    target = cache['curr_med_target']
    probability = cache['final_probability']
    weight = cache['patient_macro_weight'].float()
    intersection = (prediction * target).sum(dim=-1)
    predicted_size = prediction.sum(dim=-1)
    true_size = target.sum(dim=-1)
    union = predicted_size + true_size - intersection
    precision = intersection / predicted_size.clamp_min(1.0)
    recall = intersection / true_size.clamp_min(1.0)
    f1 = 2.0 * precision * recall / (precision + recall).clamp_min(1e-08)
    jaccard = intersection / union.clamp_min(1.0)
    average_precision = torch.tensor([_safe_average_precision(target[row].numpy(), probability[row].numpy()) for row in range(target.shape[0])], dtype=torch.float32)

    def weighted(values: torch.Tensor) -> float:
        return float((values * weight).sum() / weight.sum().clamp_min(1e-08))
    predicted_sets = [torch.where(row > 0.5)[0].tolist() for row in prediction]
    reference_sets = [torch.where(row > 0.5)[0].tolist() for row in target]
    ddi_diagnostics = ddi_prediction_diagnostics(predicted_sets, ddi_adjacency, reference_sets)
    global_metrics = {'ja': weighted(jaccard), 'prauc': weighted(average_precision), 'p': weighted(precision), 'r': weighted(recall), 'f1': weighted(f1), **ddi_diagnostics, 'predicted_medication_count': float(predicted_size.mean()), 'true_medication_count': float(true_size.mean())}
    patient_rows = [{'patient_id': int(cache['patient_id'][row]), 'transition_id': int(cache['transition_id'][row]), 'ja': float(jaccard[row]), 'prauc': float(average_precision[row]), 'precision': float(precision[row]), 'recall': float(recall[row]), 'f1': float(f1[row]), 'predicted_count': float(predicted_size[row]), 'true_count': float(true_size[row])} for row in range(target.shape[0])]
    bucket_rows: list[dict[str, Any]] = []
    for label, selector in (('low_edit', [i for i, item in enumerate(cache['raw_items']) if item['edit_intensity'] < 0.33]), ('medium_edit', [i for i, item in enumerate(cache['raw_items']) if 0.33 <= item['edit_intensity'] < 0.66]), ('high_edit', [i for i, item in enumerate(cache['raw_items']) if item['edit_intensity'] >= 0.66])):
        if selector:
            idx = torch.as_tensor(selector, dtype=torch.long)
            local_weight = weight[idx]
            bucket_rows.append({'bucket': label, 'samples': len(selector), 'ja': float((jaccard[idx] * local_weight).sum() / local_weight.sum()), 'prauc': float((average_precision[idx] * local_weight).sum() / local_weight.sum()), 'f1': float((f1[idx] * local_weight).sum() / local_weight.sum())})
    diagnostics = {'raw_expected_keep_count': float(cache['expected_keep_count'].mean()), 'raw_expected_add_count': float(cache['expected_add_count'].mean()), 'probability_keep_count': float(cache['probability_keep_count'].mean()), 'probability_add_count': float(cache['probability_add_count'].mean()), 'decoded_keep_count': float((prediction * cache['prev_med_target']).sum(dim=-1).mean()), 'decoded_add_count': float((prediction * (1.0 - cache['prev_med_target'])).sum(dim=-1).mean()), 'decoded_remove_count': float((cache.get('effective_prev_med_target', cache['prev_med_target']).sum(dim=-1) - (prediction * cache['prev_med_target']).sum(dim=-1)).mean()), 'decoded_current_count': float(predicted_size.mean()), 'true_keep_count': float(cache['keep_count_target'].float().mean()), 'true_add_count': float(cache.get('effective_add_count_target', cache['add_count_target']).float().mean()), 'true_remove_count': float(cache.get('effective_remove_count_target', cache['remove_count_target']).float().mean()), 'true_current_count': float(cache['current_count_target'].float().mean()), 'keep_count_mae': float(((prediction * cache['prev_med_target']).sum(dim=-1) - cache['keep_count_target'].float()).abs().mean()), 'add_count_mae': float(((prediction * (1.0 - cache['prev_med_target'])).sum(dim=-1) - cache.get('effective_add_count_target', cache['add_count_target']).float()).abs().mean()), 'remove_count_mae': float(((cache.get('effective_prev_med_target', cache['prev_med_target']).sum(dim=-1) - (prediction * cache['prev_med_target']).sum(dim=-1)) - cache.get('effective_remove_count_target', cache['remove_count_target']).float()).abs().mean()), 'current_count_mae': float((predicted_size - cache['current_count_target'].float()).abs().mean()), 'drug_state_norm': float(cache['shared_drug_state_norm'].mean()), 'history_state_norm': float(cache['history_state_norm'].mean()), 'cohort_keep_residual_norm': float(cache['cohort_keep_residual_norm'].mean()), 'cohort_add_residual_norm': float(cache['cohort_add_residual_norm'].mean())}
    print(f"[{split_name}] DDI {global_metrics['ddi']:.4f} | JA {global_metrics['ja']:.4f} | PRAUC {global_metrics['prauc']:.4f} | P {global_metrics['p']:.4f} | R {global_metrics['r']:.4f} | F1 {global_metrics['f1']:.4f}")
    return {
        'global_full': global_metrics,
        'patient_rows': patient_rows,
        'bucket_rows': bucket_rows,
        'ranking': ranking_diagnostics(cache),
        'diagnostic_summary': diagnostics,
    }


def mrdtr_bootstrap_evaluation(
    cache: dict[str, Any],
    prediction: torch.Tensor,
    ddi_adjacency: torch.Tensor | None,
    *,
    repetitions: int = 10,
    sample_fraction: float = 0.8,
    seed: int = 1203,
    replace: bool = True,
) -> dict[str, Any]:
    """Replicate MR-DTR's public 10 x 80% bootstrap test protocol.

    Each repetition samples ``round(N * 0.8)`` test patients with replacement,
    exactly as ``np.random.choice`` in MR-DTR's ``Test_mimic3/Test_mimic4``.
    ``numpy.std`` with ``ddof=0`` is used, matching the public implementation.
    The generated indices are returned so the same paired samples can be used
    for MR-DTR and EDIT-Med.
    """
    target = cache['curr_med_target'].float()
    probability = cache['final_probability'].float()
    previous = cache.get('effective_prev_med_target', cache['prev_med_target']).float()
    sample_count = int(target.shape[0])
    if sample_count <= 0:
        raise ValueError('Bootstrap evaluation requires a non-empty test cache')
    repetitions = max(int(repetitions), 1)
    sample_size = max(int(round(sample_count * float(sample_fraction))), 1)
    rng = np.random.RandomState(int(seed))
    indices = np.stack(
        [rng.choice(sample_count, sample_size, replace=bool(replace)) for _ in range(repetitions)],
        axis=0,
    ).astype(np.int64)

    intersection = (prediction * target).sum(dim=-1)
    predicted_size = prediction.sum(dim=-1)
    true_size = target.sum(dim=-1)
    union = predicted_size + true_size - intersection
    precision = intersection / predicted_size.clamp_min(1.0)
    recall = intersection / true_size.clamp_min(1.0)
    f1 = 2.0 * precision * recall / (precision + recall).clamp_min(1e-8)
    jaccard = intersection / union.clamp_min(1.0)
    prauc = torch.tensor(
        [
            _safe_average_precision(target[row].numpy(), probability[row].numpy())
            for row in range(sample_count)
        ],
        dtype=torch.float32,
    )

    decoded_keep = (prediction * previous).sum(dim=-1)
    decoded_add = (prediction * (1.0 - previous)).sum(dim=-1)
    decoded_remove = previous.sum(dim=-1) - decoded_keep
    true_keep = cache['keep_count_target'].float()
    true_add = cache.get('effective_add_count_target', cache['add_count_target']).float()
    true_remove = cache.get('effective_remove_count_target', cache['remove_count_target']).float()

    rows: list[dict[str, float | int]] = []
    for repetition, sample_indices in enumerate(indices, start=1):
        idx = torch.as_tensor(sample_indices, dtype=torch.long)
        predicted_sets = [torch.where(prediction[row] > 0.5)[0].tolist() for row in sample_indices]
        reference_sets = [torch.where(target[row] > 0.5)[0].tolist() for row in sample_indices]
        ddi = ddi_prediction_diagnostics(predicted_sets, ddi_adjacency, reference_sets)['ddi']
        row = {
            'repetition': repetition,
            'sample_size': sample_size,
            'ddi_rate': float(ddi),
            'ja': float(jaccard[idx].mean().item()),
            'avg_f1': float(f1[idx].mean().item()),
            'prauc': float(prauc[idx].mean().item()),
            'avg_precision': float(precision[idx].mean().item()),
            'avg_recall': float(recall[idx].mean().item()),
            'avg_med': float(predicted_size[idx].mean().item()),
            'true_avg_med': float(true_size[idx].mean().item()),
            'decoded_keep_count': float(decoded_keep[idx].mean().item()),
            'true_keep_count': float(true_keep[idx].mean().item()),
            'decoded_add_count': float(decoded_add[idx].mean().item()),
            'true_add_count': float(true_add[idx].mean().item()),
            'decoded_remove_count': float(decoded_remove[idx].mean().item()),
            'true_remove_count': float(true_remove[idx].mean().item()),
        }
        rows.append(row)

    metric_names = (
        'ddi_rate',
        'ja',
        'avg_f1',
        'prauc',
        'avg_precision',
        'avg_recall',
        'avg_med',
        'true_avg_med',
        'decoded_keep_count',
        'true_keep_count',
        'decoded_add_count',
        'true_add_count',
        'decoded_remove_count',
        'true_remove_count',
    )
    mean = {name: float(np.mean([float(row[name]) for row in rows])) for name in metric_names}
    std = {name: float(np.std([float(row[name]) for row in rows], ddof=0)) for name in metric_names}
    return {
        'protocol': 'mrdtr_official_10x_80pct_with_replacement',
        'repetitions': repetitions,
        'sample_fraction': float(sample_fraction),
        'sample_size': sample_size,
        'replacement': bool(replace),
        'seed': int(seed),
        'mean': mean,
        'std': std,
        'rows': rows,
        'indices': indices,
    }


@dataclass(frozen=True)
class ExperimentDefinition:
    experiment_id: str
    variant: ModelVariantConfig
    training_overrides: dict[str, Any]
    description: str

def experiment_registry() -> dict[str, ExperimentDefinition]:
    """Supported final-model and objective ablation identifiers."""
    # Experiment-level overrides are explicit so an older external config.json
    # cannot silently restore earlier loss/calibration/residual settings.
    stable_overrides: dict[str, Any] = {
        'set_overlap_weight': 0.02,
        'tversky_false_positive_weight': 0.4,
        'tversky_false_negative_weight': 0.6,
        'cohort_warmup_epochs': 4,
        'cohort_relation_weight_limit': 1.0,
        'cohort_scale_limit': 1.25,
        'cohort_keep_residual_clip': 3.0,
        'cohort_add_residual_clip': 3.5,
        'calibration_scale_minimum': 0.5,
        'calibration_scale_maximum': 1.5,
        'calibration_scale_steps': 21,
        'calibration_bias_minimum': -4.0,
        'calibration_bias_maximum': 2.0,
        'calibration_bias_steps': 25,
        'calibration_probability_blend_steps': 3,
        'calibration_refinement_rounds': 2,
        'bootstrap_seed': 1203,
    }
    return {

        'editmed_final': ExperimentDefinition(
            experiment_id='editmed_final',
            variant=ModelVariantConfig(
                experiment_id='editmed_final',
                use_cohort_transition_evidence=True,
            ),
            training_overrides={**stable_overrides},
            description=(
                'Final EDIT-Med: full longitudinal contextual editor, '
                'prescription anchor, bounded cohort transition evidence, '
                'structured objectives, and validation-only calibration.'
            ),
        ),

        'editmed_generation_baseline': ExperimentDefinition(
            experiment_id='editmed_generation_baseline',
            variant=ModelVariantConfig(
                experiment_id='editmed_generation_baseline',
                use_cohort_transition_evidence=False,
                use_set_overlap_objective=False,
                use_directional_ranking_objective=False,
                use_cardinality_consistency_objective=False,
                use_longitudinal_context=False,
                use_prescription_anchor=False,
                use_generation_mode=True,
                use_validation_calibration=True,
            ),
            training_overrides={
                **stable_overrides,
                'keep_classification_weight': 0.0,
                'add_classification_weight': 1.0,
                'keep_ranking_weight': 0.0,
                'add_ranking_weight': 0.0,
                'ordinal_cardinality_weight': 0.0,
                'cardinality_expectation_weight': 0.0,
                'probability_cardinality_weight': 0.0,
                'set_overlap_weight': 0.0,
            },
            description=(
                'Conventional current-visit full-vocabulary generation '
                'baseline without longitudinal history, prescription anchor, '
                'cohort evidence, or structured editing objectives.'
            ),
        ),

        'editmed_final_no_longitudinal_context': ExperimentDefinition(
            experiment_id='editmed_final_no_longitudinal_context',
            variant=ModelVariantConfig(
                experiment_id='editmed_final_no_longitudinal_context',
                use_cohort_transition_evidence=True,
                use_longitudinal_context=False,
            ),
            training_overrides={**stable_overrides},
            description=(
                'Final EDIT-Med without full-history memory and temporal/meta '
                'context; adjacent visits and the previous prescription '
                'anchor remain available.'
            ),
        ),

        'editmed_final_no_prescription_anchor': ExperimentDefinition(
            experiment_id='editmed_final_no_prescription_anchor',
            variant=ModelVariantConfig(
                experiment_id='editmed_final_no_prescription_anchor',
                use_cohort_transition_evidence=True,
                use_prescription_anchor=False,
            ),
            training_overrides={**stable_overrides},
            description=(
                'Final EDIT-Med without previous-prescription representation or '
                'candidate-conditioned medication-anchor context. The previous '
                'prescription is retained only to define edit domains/labels.'
            ),
        ),

        'editmed_final_no_cohort': ExperimentDefinition(
            experiment_id='editmed_final_no_cohort',
            variant=ModelVariantConfig(
                experiment_id='editmed_final_no_cohort',
                use_cohort_transition_evidence=False,
            ),
            training_overrides={**stable_overrides},
            description=(
                'Contextual Editor without cohort transition '
                'evidence; all patient-specific context, anchor, objectives, '
                'and calibration remain unchanged.'
            ),
        ),

        'editmed_final_plain_objective': ExperimentDefinition(
            experiment_id='editmed_final_plain_objective',
            variant=ModelVariantConfig(
                experiment_id='editmed_final_plain_objective',
                use_cohort_transition_evidence=True,
                use_set_overlap_objective=False,
                use_directional_ranking_objective=False,
                use_cardinality_consistency_objective=False,
            ),
            training_overrides={
                **stable_overrides,
                'keep_ranking_weight': 0.0,
                'add_ranking_weight': 0.0,
                'ordinal_cardinality_weight': 0.0,
                'cardinality_expectation_weight': 0.0,
                'probability_cardinality_weight': 0.0,
                'set_overlap_weight': 0.0,
            },
            description=(
                'Final EDIT-Med trained only with directional classification losses; '
                'ranking, cardinality, and set-overlap objectives are removed.'
            ),
        ),

        'editmed_final_no_calibration': ExperimentDefinition(
            experiment_id='editmed_final_no_calibration',
            variant=ModelVariantConfig(
                experiment_id='editmed_final_no_calibration',
                use_cohort_transition_evidence=True,
                use_validation_calibration=False,
            ),
            training_overrides={
                **stable_overrides,
                'disable_validation_calibration': True,
            },
            description=(
                'Final EDIT-Med with identity count decoding; validation-selected '
                'scale, bias, and probability/count blending are disabled.'
            ),
        ),

        'editmed_final_no_directional_ranking': ExperimentDefinition(
            experiment_id='editmed_final_no_directional_ranking',
            variant=ModelVariantConfig(
                experiment_id='editmed_final_no_directional_ranking',
                use_cohort_transition_evidence=True,
                use_directional_ranking_objective=False,
            ),
            training_overrides={
                **stable_overrides,
                'keep_ranking_weight': 0.0,
                'add_ranking_weight': 0.0,
            },
            description='Final EDIT-Med without Keep/Add hard-negative ranking losses.',
        ),

        'editmed_final_no_cardinality': ExperimentDefinition(
            experiment_id='editmed_final_no_cardinality',
            variant=ModelVariantConfig(
                experiment_id='editmed_final_no_cardinality',
                use_cohort_transition_evidence=True,
                use_cardinality_consistency_objective=False,
            ),
            training_overrides={
                **stable_overrides,
                'ordinal_cardinality_weight': 0.0,
                'cardinality_expectation_weight': 0.0,
                'probability_cardinality_weight': 0.0,
            },
            description=(
                'Final EDIT-Med without ordinal, expected-count, or '
                'probability-count cardinality supervision.'
            ),
        ),

        'editmed_final_no_set_overlap': ExperimentDefinition(
            experiment_id='editmed_final_no_set_overlap',
            variant=ModelVariantConfig(
                experiment_id='editmed_final_no_set_overlap',
                use_cohort_transition_evidence=True,
                use_set_overlap_objective=False,
            ),
            training_overrides={
                **stable_overrides,
                'set_overlap_weight': 0.0,
            },
            description='Final EDIT-Med without light set-overlap consistency.',
        ),
        'editmed_cohort': ExperimentDefinition(
            experiment_id='editmed_cohort',
            variant=ModelVariantConfig(
                experiment_id='editmed_cohort',
                use_cohort_transition_evidence=True,
            ),
            training_overrides={**stable_overrides},
            description='Final EDIT-Med: no event neural branch; bounded training-only cohort memory, low-weight set consistency, and validation-only hybrid cardinality calibration.',
        ),
        'editmed_cohort_low_set': ExperimentDefinition(
            experiment_id='editmed_cohort_low_set',
            variant=ModelVariantConfig(
                experiment_id='editmed_cohort_low_set',
                use_cohort_transition_evidence=True,
            ),
            training_overrides={**stable_overrides},
            description='Candidate with low-weight recall-aware set consistency.',
        ),
        'editmed_addbranch_finetune': ExperimentDefinition(
            experiment_id='editmed_addbranch_finetune',
            variant=ModelVariantConfig(
                experiment_id='editmed_addbranch_finetune',
                use_cohort_transition_evidence=True,
            ),
            training_overrides={
                **stable_overrides,
                'epochs': 12,
                'learning_rate': 8e-05,
                'weight_decay': 1e-05,
                'early_stopping_patience': 4,
                'learning_rate_patience': 2,
                'keep_classification_weight': 0.0,
                'keep_ranking_weight': 0.0,
                'add_classification_weight': 1.0,
                'add_ranking_weight': 0.04,
                'maximum_add_hard_negatives': 28,
                'set_overlap_weight': 0.01,
                'ordinal_cardinality_weight': 0.0,
                'cardinality_expectation_weight': 0.0,
                'probability_cardinality_weight': 0.0,
            },
            description=(
                'Warm-start from the low-set model and fine-tune only the existing '
                'Add-specific adapter and Add head; all shared, Keep, cohort, '
                'and cardinality parameters remain frozen.'
            ),
        ),
        'contextual_editor': ExperimentDefinition(
            experiment_id='contextual_editor',
            variant=ModelVariantConfig(experiment_id='contextual_editor'),
            training_overrides={**stable_overrides},
            description='Ablation without cohort transition memory.',
        ),
        'editmed_without_set_overlap': ExperimentDefinition(
            experiment_id='editmed_without_set_overlap',
            variant=ModelVariantConfig(
                experiment_id='editmed_without_set_overlap',
                use_cohort_transition_evidence=True,
                use_set_overlap_objective=False,
            ),
            training_overrides={**stable_overrides},
            description='Final model without the set-overlap objective.',
        ),
        'editmed_without_directional_ranking': ExperimentDefinition(
            experiment_id='editmed_without_directional_ranking',
            variant=ModelVariantConfig(
                experiment_id='editmed_without_directional_ranking',
                use_cohort_transition_evidence=True,
                use_directional_ranking_objective=False,
            ),
            training_overrides={**stable_overrides},
            description='Final model without pairwise Keep/Add ranking supervision.',
        ),
        'editmed_without_cardinality_consistency': ExperimentDefinition(
            experiment_id='editmed_without_cardinality_consistency',
            variant=ModelVariantConfig(
                experiment_id='editmed_without_cardinality_consistency',
                use_cohort_transition_evidence=True,
                use_cardinality_consistency_objective=False,
            ),
            training_overrides={**stable_overrides},
            description='Final model without probability/cardinality consistency.',
        ),
        'editmed_optimized_set_free': ExperimentDefinition(
            experiment_id='editmed_optimized_set_free',
            variant=ModelVariantConfig(
                experiment_id='editmed_optimized_set_free',
                use_cohort_transition_evidence=True,
                use_set_overlap_objective=False,
            ),
            training_overrides={**stable_overrides},
            description='Optimized set-free model with bounded cohort residuals and expanded validation-only calibration.',
        ),
        'editmed_optimized_light_cardinality': ExperimentDefinition(
            experiment_id='editmed_optimized_light_cardinality',
            variant=ModelVariantConfig(
                experiment_id='editmed_optimized_light_cardinality',
                use_cohort_transition_evidence=True,
                use_set_overlap_objective=False,
            ),
            training_overrides={
                **stable_overrides,
                'cardinality_expectation_weight': 0.03,
                'probability_cardinality_weight': 0.02,
            },
            description='Set-free optimized model with lighter cardinality consistency supervision.',
        ),
        'editmed_addrank_mid': ExperimentDefinition(
            experiment_id='editmed_addrank_mid',
            variant=ModelVariantConfig(
                experiment_id='editmed_addrank_mid',
                use_cohort_transition_evidence=True,
            ),
            training_overrides={
                **stable_overrides,
                'add_ranking_weight': 0.08,
                'maximum_add_hard_negatives': 36,
            },
            description=(
                'Low-set model with moderate Add hard-negative ranking; '
                'no event branch and no architecture change.'
            ),
        ),
        'editmed_addrank_fast': ExperimentDefinition(
            experiment_id='editmed_addrank_fast',
            variant=ModelVariantConfig(
                experiment_id='editmed_addrank_fast',
                use_cohort_transition_evidence=True,
            ),
            training_overrides={
                **stable_overrides,
                'add_ranking_weight': 0.10,
                'maximum_add_hard_negatives': 48,
            },
            description=(
                'Low-set model with stronger Add hard-negative ranking; '
                'no event branch and no architecture change.'
            ),
        ),
        'cohort_evidence_minimal_shrinkage': ExperimentDefinition(
            experiment_id='cohort_evidence_minimal_shrinkage',
            variant=ModelVariantConfig(
                experiment_id='cohort_evidence_minimal_shrinkage',
                use_cohort_transition_evidence=True,
            ),
            training_overrides={**stable_overrides, 'cohort_evidence_shrinkage': 1.0},
            description='Reliability ablation using minimally shrunk cohort evidence.',
        ),
    }

def adapt_cardinality_limits(config: TrainingConfig, training_examples: Sequence[dict[str, Any]]) -> TrainingConfig:
    """Return a fold-local configuration with data-adaptive ordinal ranges."""
    adapted = deepcopy(config)
    if not training_examples:
        return adapted
    percentile = 100.0 * float(adapted.adaptive_count_quantile)
    margin = int(adapted.adaptive_count_margin)
    minimum = int(adapted.adaptive_count_minimum)
    remove_counts = np.asarray([example['remove_count'] for example in training_examples], dtype=np.float32)
    add_counts = np.asarray([example['add_count'] for example in training_examples], dtype=np.float32)
    adapted.maximum_remove_count = int(min(adapted.maximum_remove_count, max(minimum, math.ceil(float(np.percentile(remove_counts, percentile))) + margin)))
    adapted.maximum_add_count = int(min(adapted.maximum_add_count, max(minimum, math.ceil(float(np.percentile(add_counts, percentile))) + margin)))
    return adapted

def _device(config: TrainingConfig) -> torch.device:
    if torch.cuda.is_available() and config.device.startswith('cuda'):
        return torch.device(config.device)
    return torch.device('cpu')


def _torch_load(path: str | Path, map_location: Any = 'cpu') -> Any:
    """Load checkpoints across old and new PyTorch versions."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _make_grad_scaler(device: torch.device, enabled: bool) -> Any:
    try:
        return torch.amp.GradScaler('cuda', enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch_cpu': torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state['torch_cuda'] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any] | None) -> None:
    if not state:
        return
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch_cpu'])
    if torch.cuda.is_available() and 'torch_cuda' in state:
        torch.cuda.set_rng_state_all(state['torch_cuda'])


def environment_manifest() -> dict[str, Any]:
    gpu_names = []
    if torch.cuda.is_available():
        gpu_names = [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
    return {
        'created_at': datetime.now().isoformat(),
        'platform': platform.platform(),
        'python': platform.python_version(),
        'torch': torch.__version__,
        'numpy': np.__version__,
        'pandas': pd.__version__,
        'cuda_available': torch.cuda.is_available(),
        'torch_cuda_version': torch.version.cuda,
        'cudnn_version': torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        'gpu_names': gpu_names,
        'command': ' '.join(sys.argv),
    }


def cohort_parameter_snapshot(model: EditMedModel) -> dict[str, float]:
    if model.cohort_evidence is None:
        return {}
    module = model.cohort_evidence
    effective = module.effective_parameters()
    values: dict[str, float] = {
        'cohort_keep_scale': float(effective['keep_scale'].detach().cpu().item()),
        'cohort_add_scale': float(effective['add_scale'].detach().cpu().item()),
        'cohort_raw_keep_scale': float(module.keep_scale.detach().cpu().item()),
        'cohort_raw_add_scale': float(module.add_scale.detach().cpu().item()),
    }
    for index, relation in enumerate(module.relation_names):
        values[f'cohort_keep_weight_{relation}'] = float(effective['keep_relation_weights'][index].detach().cpu().item())
        values[f'cohort_add_weight_{relation}'] = float(effective['add_relation_weights'][index].detach().cpu().item())
        values[f'cohort_raw_keep_weight_{relation}'] = float(module.keep_relation_weights[index].detach().cpu().item())
        values[f'cohort_raw_add_weight_{relation}'] = float(module.add_relation_weights[index].detach().cpu().item())
    return values


def save_cohort_bank_artifacts(
    run_dir: Path,
    bank: dict[str, torch.Tensor] | None,
    bundle: CanonicalBundle,
    top_k: int,
) -> None:
    if not bank:
        return
    torch.save({key: value.cpu() for key, value in bank.items()}, run_dir / 'cohort_bank.pt')
    summary_rows: list[dict[str, Any]] = []
    top_rows: list[dict[str, Any]] = []
    medication_vocabulary = bundle.vocab['med']
    relation_modalities = dict(COHORT_RELATIONS)
    for key, tensor in bank.items():
        relation, direction = key.rsplit('_', 1)
        values = tensor.detach().float().cpu()
        summary_rows.append({
            'relation': relation,
            'direction': direction,
            'code_count': int(values.shape[0]),
            'medication_count': int(values.shape[1]),
            'mean': float(values.mean().item()),
            'std': float(values.std(unbiased=False).item()),
            'mean_abs': float(values.abs().mean().item()),
            'max': float(values.max().item()),
            'min': float(values.min().item()),
            'nonzero_fraction': float((values.abs() > 1e-8).float().mean().item()),
        })
        modality = relation_modalities[relation]
        code_vocabulary = bundle.vocab['diag'] if modality == 'diag' else bundle.vocab['proc']
        flat = values.reshape(-1)
        k = min(max(int(top_k), 1), flat.numel())
        for polarity, selected in (
            ('positive', torch.topk(flat, k=k, largest=True).indices),
            ('negative', torch.topk(flat, k=k, largest=False).indices),
        ):
            for rank, flat_index in enumerate(selected.tolist(), start=1):
                code_id = int(flat_index // values.shape[1])
                medication_id = int(flat_index % values.shape[1])
                top_rows.append({
                    'relation': relation,
                    'direction': direction,
                    'polarity': polarity,
                    'rank': rank,
                    'offset': float(values[code_id, medication_id].item()),
                    'code_id': code_id,
                    'code': code_vocabulary[code_id] if code_id < len(code_vocabulary) else str(code_id),
                    'medication_id': medication_id,
                    'medication': medication_vocabulary[medication_id] if medication_id < len(medication_vocabulary) else str(medication_id),
                })
    save_csv(run_dir / 'cohort_bank_summary.csv', summary_rows)
    save_csv(run_dir / 'cohort_top_code_medication_pairs.csv', top_rows)


def fit_cardinality_calibration_with_trace(
    cache: dict[str, torch.Tensor],
    config: TrainingConfig,
) -> tuple[CardinalityCalibration, list[dict[str, Any]]]:
    scales = np.linspace(float(config.calibration_scale_minimum), float(config.calibration_scale_maximum), int(config.calibration_scale_steps), dtype=np.float64)
    biases = np.linspace(float(config.calibration_bias_minimum), float(config.calibration_bias_maximum), int(config.calibration_bias_steps), dtype=np.float64)
    blends = np.linspace(0.0, 1.0, max(int(config.calibration_probability_blend_steps), 1), dtype=np.float64)
    tolerance = float(getattr(config, 'calibration_jaccard_tolerance', _DEFAULT_JACCARD_TOLERANCE))
    statistics = _ranking_prefix_statistics(cache)
    current = _evaluate(cache, statistics, CardinalityCalibration())
    rows: list[dict[str, Any]] = [{'round': 0, 'direction': 'initial', **asdict(current)}]
    for round_index in range(int(config.calibration_refinement_rounds)):
        for direction in ('remove', 'add'):
            candidates: list[CardinalityCalibration] = []
            for blend in blends:
                for scale in scales:
                    for bias in biases:
                        values = asdict(current)
                        values[f'{direction}_scale'] = float(scale)
                        values[f'{direction}_bias'] = float(bias)
                        values[f'{direction}_probability_blend'] = float(blend)
                        candidate = _evaluate(cache, statistics, CardinalityCalibration(**values))
                        candidates.append(candidate)
                        rows.append({'round': round_index + 1, 'direction': direction, **asdict(candidate)})
            current = _select_jaccard_first(candidates, tolerance)
            rows.append({'round': round_index + 1, 'direction': f'{direction}_selected', **asdict(current)})
    return current, rows


def _ids_from_mask(mask: torch.Tensor) -> list[int]:
    return [int(value) for value in torch.where(mask > 0.5)[0].tolist()]


def _join_ids(values: Sequence[int]) -> str:
    return ';'.join(str(int(value)) for value in values)


def _join_codes(values: Sequence[int], vocabulary: Sequence[str]) -> str:
    return ';'.join(vocabulary[int(value)] if int(value) < len(vocabulary) else str(int(value)) for value in values)


def prediction_detail_rows(
    cache: dict[str, Any],
    prediction: torch.Tensor,
    vocabulary: Sequence[str],
) -> list[dict[str, Any]]:
    target = cache['curr_med_target']
    previous = cache.get('effective_prev_med_target', cache['prev_med_target'])
    rows: list[dict[str, Any]] = []
    for row_index, raw in enumerate(cache['raw_items']):
        prev_ids = set(_ids_from_mask(previous[row_index]))
        true_ids = set(_ids_from_mask(target[row_index]))
        pred_ids = set(_ids_from_mask(prediction[row_index]))
        true_keep = sorted(prev_ids & true_ids)
        true_add = sorted(true_ids - prev_ids)
        true_remove = sorted(prev_ids - true_ids)
        pred_keep = sorted(prev_ids & pred_ids)
        pred_add = sorted(pred_ids - prev_ids)
        pred_remove = sorted(prev_ids - pred_ids)
        intersection = len(pred_ids & true_ids)
        union = len(pred_ids | true_ids)
        precision = intersection / max(len(pred_ids), 1)
        recall = intersection / max(len(true_ids), 1)
        f1 = 2.0 * precision * recall / max(precision + recall, 1e-8)
        base = {
            'patient_id': int(cache['patient_id'][row_index]),
            'transition_id': int(cache['transition_id'][row_index]),
            'history_visit_count': int(raw['history_visit_count']),
            'gap_days': float(raw['gap_days']),
            'gap_is_real': float(raw['gap_is_real']),
            'edit_intensity': float(raw['edit_intensity']),
            'jaccard': intersection / max(union, 1),
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'previous_count': len(prev_ids),
            'true_count': len(true_ids),
            'predicted_count': len(pred_ids),
            'true_keep_count': len(true_keep),
            'predicted_keep_count': len(pred_keep),
            'true_add_count': len(true_add),
            'predicted_add_count': len(pred_add),
            'true_remove_count': len(true_remove),
            'predicted_remove_count': len(pred_remove),
        }
        for name, values in (
            ('previous', sorted(prev_ids)),
            ('true', sorted(true_ids)),
            ('predicted', sorted(pred_ids)),
            ('true_keep', true_keep),
            ('predicted_keep', pred_keep),
            ('true_add', true_add),
            ('predicted_add', pred_add),
            ('true_remove', true_remove),
            ('predicted_remove', pred_remove),
            ('missed_add', sorted(set(true_add) - set(pred_add))),
            ('false_add', sorted(set(pred_add) - set(true_add))),
            ('incorrectly_kept', sorted((prev_ids - true_ids) & pred_ids)),
            ('wrongly_removed', sorted((prev_ids & true_ids) - pred_ids)),
        ):
            base[f'{name}_ids'] = _join_ids(values)
            base[f'{name}_codes'] = _join_codes(values, vocabulary)
        rows.append(base)
    return rows


def medication_level_rows(
    cache: dict[str, Any],
    prediction: torch.Tensor,
    vocabulary: Sequence[str],
    train_examples: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    medication_count = len(vocabulary)
    train_true = np.zeros(medication_count, dtype=np.float64)
    for example in train_examples:
        if example['curr_med']:
            train_true[list(example['curr_med'])] += 1.0
    target = cache['curr_med_target'].float()
    previous = cache.get('effective_prev_med_target', cache['prev_med_target']).float()
    keep_target = cache.get('effective_keep_target', cache.get('effective_keep_target', cache['keep_target'])).float()
    add_target = cache.get('effective_add_target', cache.get('effective_add_target', cache['add_target'])).float()
    rows: list[dict[str, Any]] = []
    for medication_id in range(medication_count):
        keep_domain = previous[:, medication_id] > 0.5
        add_domain = ~keep_domain
        keep_score = cache['keep_logits'][keep_domain, medication_id].numpy()
        keep_truth = keep_target[keep_domain, medication_id].numpy()
        add_score = cache['add_logits'][add_domain, medication_id].numpy()
        add_truth = add_target[add_domain, medication_id].numpy()
        final_truth = target[:, medication_id].numpy()
        final_score = cache['final_probability'][:, medication_id].numpy()
        rows.append({
            'medication_id': medication_id,
            'medication': vocabulary[medication_id],
            'train_target_prevalence': float(train_true[medication_id] / max(len(train_examples), 1)),
            'test_target_prevalence': float(target[:, medication_id].mean().item()),
            'test_predicted_prevalence': float(prediction[:, medication_id].float().mean().item()),
            'keep_domain_count': int(keep_domain.sum().item()),
            'keep_positive_count': int(keep_target[:, medication_id].sum().item()),
            'keep_ap': _safe_average_precision(keep_truth, keep_score) if keep_truth.size else 0.0,
            'add_domain_count': int(add_domain.sum().item()),
            'add_positive_count': int(add_target[:, medication_id].sum().item()),
            'add_ap': _safe_average_precision(add_truth, add_score) if add_truth.size else 0.0,
            'final_ap': _safe_average_precision(final_truth, final_score),
            'true_positive': int(((prediction[:, medication_id] > 0.5) & (target[:, medication_id] > 0.5)).sum().item()),
            'false_positive': int(((prediction[:, medication_id] > 0.5) & (target[:, medication_id] <= 0.5)).sum().item()),
            'false_negative': int(((prediction[:, medication_id] <= 0.5) & (target[:, medication_id] > 0.5)).sum().item()),
        })
    return rows


def subgroup_metric_rows(
    cache: dict[str, Any],
    prediction: torch.Tensor,
    ddi_adjacency: torch.Tensor | None,
) -> list[dict[str, Any]]:
    groups: list[tuple[str, str, list[int]]] = []
    raw_items = cache['raw_items']

    def add_group(dimension: str, label: str, selector: Any) -> None:
        indices = [index for index, item in enumerate(raw_items) if selector(item, index)]
        if indices:
            groups.append((dimension, label, indices))

    add_group('edit_intensity', 'low_<0.33', lambda item, _: item['edit_intensity'] < 0.33)
    add_group('edit_intensity', 'medium_0.33-0.66', lambda item, _: 0.33 <= item['edit_intensity'] < 0.66)
    add_group('edit_intensity', 'high_>=0.66', lambda item, _: item['edit_intensity'] >= 0.66)
    add_group('history_visits', '1', lambda item, _: item['history_visit_count'] == 1)
    add_group('history_visits', '2-3', lambda item, _: 2 <= item['history_visit_count'] <= 3)
    add_group('history_visits', '4+', lambda item, _: item['history_visit_count'] >= 4)
    add_group('gap_days', 'missing', lambda item, _: item['gap_is_real'] < 0.5)
    add_group('gap_days', '0-30', lambda item, _: item['gap_is_real'] >= 0.5 and item['gap_days'] <= 30)
    add_group('gap_days', '31-180', lambda item, _: item['gap_is_real'] >= 0.5 and 30 < item['gap_days'] <= 180)
    add_group('gap_days', '181-365', lambda item, _: item['gap_is_real'] >= 0.5 and 180 < item['gap_days'] <= 365)
    add_group('gap_days', '365+', lambda item, _: item['gap_is_real'] >= 0.5 and item['gap_days'] > 365)
    for field, dimension in (('prev_med_count', 'previous_count'), ('add_count', 'true_add_count'), ('remove_count', 'true_remove_count')):
        add_group(dimension, '0', lambda item, _, f=field: item[f] == 0)
        add_group(dimension, '1-3', lambda item, _, f=field: 1 <= item[f] <= 3)
        add_group(dimension, '4-7', lambda item, _, f=field: 4 <= item[f] <= 7)
        add_group(dimension, '8+', lambda item, _, f=field: item[f] >= 8)

    target = cache['curr_med_target'].float()
    probability = cache['final_probability'].float()
    rows: list[dict[str, Any]] = []
    for dimension, label, indices in groups:
        idx = torch.as_tensor(indices, dtype=torch.long)
        pred = prediction[idx]
        truth = target[idx]
        intersection = (pred * truth).sum(dim=-1)
        pred_size = pred.sum(dim=-1)
        true_size = truth.sum(dim=-1)
        union = pred_size + true_size - intersection
        precision = intersection / pred_size.clamp_min(1.0)
        recall = intersection / true_size.clamp_min(1.0)
        f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-8)
        ap = [_safe_average_precision(truth[row].numpy(), probability[idx[row]].numpy()) for row in range(len(indices))]
        predicted_sets = [_ids_from_mask(pred[row]) for row in range(pred.shape[0])]
        reference_sets = [_ids_from_mask(truth[row]) for row in range(truth.shape[0])]
        ddi = ddi_prediction_diagnostics(predicted_sets, ddi_adjacency, reference_sets)
        rows.append({
            'dimension': dimension,
            'bucket': label,
            'samples': len(indices),
            'ja': float((intersection / union.clamp_min(1.0)).mean().item()),
            'prauc': float(np.mean(ap)) if ap else 0.0,
            'precision': float(precision.mean().item()),
            'recall': float(recall.mean().item()),
            'f1': float(f1.mean().item()),
            'ddi': float(ddi['ddi']),
            'predicted_count': float(pred_size.mean().item()),
            'true_count': float(true_size.mean().item()),
        })
    return rows

def train_fold_experiment(
    *,
    bundle: CanonicalBundle,
    train_patient_ids: Sequence[int],
    validation_patient_ids: Sequence[int],
    test_patient_ids: Sequence[int],
    variant: ModelVariantConfig,
    seed: int,
    config: TrainingConfig,
    ddi_adjacency: torch.Tensor | None,
    resume: bool = False,
) -> dict[str, Any]:
    """Train, select, calibrate, and evaluate one fold/seed/variant."""
    set_seed(seed, config.deterministic)
    train_examples = build_edit_examples(bundle.patients, train_patient_ids, config.transition_policy)
    validation_examples = build_edit_examples(bundle.patients, validation_patient_ids, config.transition_policy)
    test_examples = build_edit_examples(bundle.patients, test_patient_ids, config.transition_policy)
    if not train_examples or not validation_examples or not test_examples:
        raise ValueError('Every split must contain at least one prescription transition')

    config = adapt_cardinality_limits(config, train_examples)
    train_summary = summarize_edit_examples(train_examples)
    validation_example_summary = summarize_edit_examples(validation_examples)
    test_example_summary = summarize_edit_examples(test_examples)
    print(
        '[protocol] one final target per patient; full longitudinal prefix as input | '
        f"train={len(train_examples)} (mean history visits={train_summary.get('history_visit_count_mean', 0.0):.2f}) | "
        f"validation={len(validation_examples)} | test={len(test_examples)}"
    )

    device = _device(config)
    run_dir = Path(config.output_dir) / f'seed_{seed}'
    run_dir.mkdir(parents=True, exist_ok=True)
    save_json(run_dir / 'environment.json', environment_manifest())
    save_json(
        run_dir / 'split_manifest.json',
        {
            'train_patient_ids': [int(value) for value in train_patient_ids],
            'validation_patient_ids': [int(value) for value in validation_patient_ids],
            'test_patient_ids': [int(value) for value in test_patient_ids],
            'counts': {
                'train': len(train_patient_ids),
                'validation': len(validation_patient_ids),
                'test': len(test_patient_ids),
            },
        },
    )

    normalizer = MetaFeatureNormalizer().fit(train_examples)
    collator = EditBatchCollator(bundle.vocabulary_sizes, normalizer)
    train_loader = make_dataloader(train_examples, collator, config.batch_size, True, config, seed)
    validation_loader = make_dataloader(validation_examples, collator, config.eval_batch_size, False, config, seed)
    test_loader = make_dataloader(test_examples, collator, config.eval_batch_size, False, config, seed)

    cohort_bank = (
        build_cohort_evidence_bank(train_examples, bundle.vocabulary_sizes, config)
        if variant.use_cohort_transition_evidence
        else None
    )
    model = EditMedModel(bundle.vocabulary_sizes, config, variant, cohort_bank).to(device)
    keep_bias, add_bias = estimate_medication_direction_biases(
        train_examples,
        bundle.vocabulary_sizes[2],
        shrinkage=config.medication_bias_shrinkage,
    )
    model.set_empirical_drug_biases(keep_bias, add_bias)

    warm_start_checkpoint = None
    warm_start_validation_jaccard = None
    if variant.experiment_id == 'editmed_addbranch_finetune':
        dataset_manifest_dir = Path(config.output_dir).parent.parent
        base_checkpoint_path = (
            dataset_manifest_dir
            / 'editmed_cohort_low_set'
            / 'fixed_split'
            / f'seed_{seed}'
            / 'best_checkpoint.pt'
        )
        if not base_checkpoint_path.is_file():
            raise FileNotFoundError(
                'Add-branch fine-tuning requires the low-set checkpoint: '
                f'{base_checkpoint_path}'
            )

        warm_start_checkpoint = _torch_load(
            base_checkpoint_path,
            map_location=device,
        )
        checkpoint_architecture = warm_start_checkpoint.get(
            'architecture_version'
        )
        if checkpoint_architecture != ARCHITECTURE_VERSION:
            raise RuntimeError(
                'Warm-start architecture mismatch: '
                f'{checkpoint_architecture!r} != {ARCHITECTURE_VERSION!r}'
            )

        load_result = model.load_state_dict(
            warm_start_checkpoint['model_state'],
            strict=True,
        )
        if load_result.missing_keys or load_result.unexpected_keys:
            raise RuntimeError(
                'Unexpected warm-start state mismatch: '
                f'missing={load_result.missing_keys}, '
                f'unexpected={load_result.unexpected_keys}'
            )

        for parameter in model.parameters():
            parameter.requires_grad_(False)

        trainable_prefixes = (
            'context_encoder.evidence_fusion.add_adapter.',
            'context_encoder.add_head.',
        )
        trainable_names = []
        for parameter_name, parameter in model.named_parameters():
            if parameter_name.startswith(trainable_prefixes):
                parameter.requires_grad_(True)
                trainable_names.append(parameter_name)

        if not trainable_names:
            raise RuntimeError(
                'No Add-specific parameters were selected. '
                'Inspect model.named_parameters().'
            )

        warm_start_validation_jaccard = float(
            warm_start_checkpoint['validation_jaccard']
        )
        print(
            '[ADD-BRANCH FINETUNE] warm-start checkpoint: '
            f'{base_checkpoint_path}'
        )
        print(
            '[ADD-BRANCH FINETUNE] frozen backbone; trainable parameters: '
            f'{sum(p.numel() for p in model.parameters() if p.requires_grad)}'
        )
        for parameter_name in trainable_names:
            print(f'[ADD-BRANCH FINETUNE] trainable: {parameter_name}')

    keep_positive_weight, add_positive_weight = estimate_direction_positive_weights(
        train_examples,
        bundle.vocabulary_sizes[2],
        config,
    )
    keep_positive_weight = keep_positive_weight.to(device)
    add_positive_weight = add_positive_weight.to(device)

    optimizer_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]
    if not optimizer_parameters:
        raise RuntimeError('No trainable parameters are available')
    optimizer = AdamW(
        optimizer_parameters,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',
        factor=config.learning_rate_decay,
        patience=config.learning_rate_patience,
    )
    scaler = _make_grad_scaler(
        device,
        enabled=bool(config.use_mixed_precision and device.type == 'cuda'),
    )

    save_json(
        run_dir / 'config.json',
        {
            'architecture_version': ARCHITECTURE_VERSION,
            'dataset': bundle.dataset_name,
            'seed': seed,
            'input_protocol': 'full_history_final_target',
            'target_policy': 'one_final_visit_per_patient',
            'medication_information_boundary': 'M_1:T-1 -> M_T; target M_T never enters the input',
            'event_neural_branch': False,
            'transition_relations_used_only_by_cohort_memory': [name for name, _ in COHORT_RELATIONS],
            'training': asdict(config),
            'variant': asdict(variant),
            'training_examples': len(train_examples),
            'validation_examples': len(validation_examples),
            'test_examples': len(test_examples),
            'training_example_summary': train_summary,
            'validation_example_summary': validation_example_summary,
            'test_example_summary': test_example_summary,
            'parameters': parameter_count(model),
            'trainable_parameters': parameter_count(model, trainable_only=True),
            'buffer_values': buffer_value_count(model),
            'tensor_storage_megabytes': tensor_storage_megabytes(model),
            'keep_positive_weight': float(keep_positive_weight.detach().cpu().item()),
            'add_positive_weight': float(add_positive_weight.detach().cpu().item()),
        },
    )
    save_json(run_dir / 'meta_feature_normalizer.json', normalizer.state_dict())
    if config.save_cohort_bank:
        save_cohort_bank_artifacts(
            run_dir,
            cohort_bank,
            bundle,
            config.cohort_top_pairs_per_relation,
        )

    best_validation_jaccard = float('-inf')
    patience_reference = float('-inf')
    best_epoch = -1
    no_improvement = 0
    epoch_rows: list[dict[str, Any]] = []
    start_epoch = 0
    start_time = time.time()
    last_checkpoint_path = run_dir / 'last_checkpoint.pt'

    if warm_start_checkpoint is not None:
        best_validation_jaccard = float(warm_start_validation_jaccard)
        patience_reference = float(warm_start_validation_jaccard)
        best_epoch = -1

        baseline_checkpoint = dict(warm_start_checkpoint)
        baseline_checkpoint['warm_start_baseline'] = True
        baseline_checkpoint['source_experiment'] = (
            'editmed_cohort_low_set'
        )
        baseline_checkpoint['target_experiment'] = (
            'editmed_addbranch_finetune'
        )
        torch.save(
            baseline_checkpoint,
            run_dir / 'best_checkpoint.pt',
        )
        print(
            '[ADD-BRANCH FINETUNE] epoch-0 baseline retained: '
            f'validation_JA={best_validation_jaccard:.6f}'
        )

    if resume and last_checkpoint_path.exists():
        checkpoint = _torch_load(last_checkpoint_path, map_location=device)
        if checkpoint.get('architecture_version') != ARCHITECTURE_VERSION:
            raise RuntimeError('Cannot resume: architecture version mismatch')
        model.load_state_dict(checkpoint['model_state'])
        optimizer.load_state_dict(checkpoint['optimizer_state'])
        scheduler.load_state_dict(checkpoint['scheduler_state'])
        if checkpoint.get('scaler_state'):
            scaler.load_state_dict(checkpoint['scaler_state'])
        best_validation_jaccard = float(checkpoint['best_validation_jaccard'])
        patience_reference = float(checkpoint['patience_reference'])
        best_epoch = int(checkpoint['best_epoch'])
        no_improvement = int(checkpoint['no_improvement'])
        epoch_rows = list(checkpoint.get('epoch_rows', []))
        start_epoch = int(checkpoint['epoch_index']) + 1
        restore_rng_state(checkpoint.get('rng_state'))
        generator = getattr(train_loader, '_editmed_generator', None)
        if generator is not None and checkpoint.get('train_loader_generator_state') is not None:
            generator.set_state(checkpoint['train_loader_generator_state'])
        print(f'[resume] continuing from epoch {start_epoch + 1}')

    selection_start_epoch = checkpoint_selection_start_epoch(config, variant)
    for epoch_index in range(start_epoch, config.epochs):
        evidence_factor = cohort_evidence_factor_for_epoch(epoch_index, config, variant)
        training_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            device,
            config,
            variant,
            keep_positive_weight,
            add_positive_weight,
            evidence_factor,
            run_dir / 'numerical_debug.pt',
        )
        validation_cache = collect_prediction_cache(
            model,
            validation_loader,
            device,
            'validation',
            cohort_evidence_factor=evidence_factor,
        )
        calibration = fit_cardinality_calibration(validation_cache, config)
        remove_count, add_count = decode_calibrated_cardinalities(validation_cache, calibration)
        validation_prediction = decode_prescription(validation_cache, remove_count, add_count)
        validation_result = evaluate_predictions(
            validation_cache,
            validation_prediction,
            'validation',
            ddi_adjacency,
        )
        validation_jaccard = float(validation_result['global_full']['ja'])
        scheduler.step(validation_jaccard)

        selection_eligible = epoch_index >= selection_start_epoch
        if selection_eligible and validation_jaccard > best_validation_jaccard:
            best_validation_jaccard = validation_jaccard
            best_epoch = epoch_index
            torch.save(
                {
                    'architecture_version': ARCHITECTURE_VERSION,
                    'model_state': model.state_dict(),
                    'epoch_index': epoch_index,
                    'validation_jaccard': validation_jaccard,
                    'validation_metrics': validation_result['global_full'],
                    'validation_ranking': validation_result['ranking'],
                    'calibration': asdict(calibration),
                    'training_config': asdict(config),
                    'variant': asdict(variant),
                    'normalizer': normalizer.state_dict(),
                    'vocabulary_sizes': bundle.vocabulary_sizes,
                },
                run_dir / 'best_checkpoint.pt',
            )
        if not selection_eligible:
            no_improvement = 0
        elif validation_jaccard > patience_reference + config.early_stopping_min_improvement:
            patience_reference = validation_jaccard
            no_improvement = 0
        else:
            no_improvement += 1

        ranking = validation_result['ranking']
        row = {
            'epoch': epoch_index + 1,
            'training_loss': training_metrics['total'],
            'validation_jaccard': validation_jaccard,
            'validation_prauc': validation_result['global_full']['prauc'],
            'validation_precision': validation_result['global_full']['p'],
            'validation_recall': validation_result['global_full']['r'],
            'validation_f1': validation_result['global_full']['f1'],
            'validation_ddi': validation_result['global_full']['ddi'],
            'keep_micro_ap': ranking['keep_micro_ap'],
            'add_micro_ap': ranking['add_micro_ap'],
            'keep_recall_at_true_k': ranking['keep_recall_at_true_k'],
            'add_recall_at_true_k': ranking['add_recall_at_true_k'],
            'candidate_recall': ranking['candidate_recall'],
            'raw_remove_count_mae': ranking['remove_count_mae_raw'],
            'raw_add_count_mae': ranking['add_count_mae_raw'],
            'cohort_evidence_factor': evidence_factor,
            'no_improvement': no_improvement,
            'learning_rate': optimizer.param_groups[0]['lr'],
            'remove_scale': calibration.remove_scale,
            'remove_bias': calibration.remove_bias,
            'add_scale': calibration.add_scale,
            'add_bias': calibration.add_bias,
            'calibration_count_mae': calibration.validation_count_mae,
            **cohort_parameter_snapshot(model),
            **{f'loss_{key}': value for key, value in training_metrics.items()},
        }
        epoch_rows.append(row)
        save_csv(run_dir / 'epoch_metrics.csv', epoch_rows)

        if config.save_last_checkpoint:
            generator = getattr(train_loader, '_editmed_generator', None)
            torch.save(
                {
                    'architecture_version': ARCHITECTURE_VERSION,
                    'model_state': model.state_dict(),
                    'optimizer_state': optimizer.state_dict(),
                    'scheduler_state': scheduler.state_dict(),
                    'scaler_state': scaler.state_dict(),
                    'epoch_index': epoch_index,
                    'best_validation_jaccard': best_validation_jaccard,
                    'patience_reference': patience_reference,
                    'best_epoch': best_epoch,
                    'no_improvement': no_improvement,
                    'epoch_rows': epoch_rows,
                    'rng_state': capture_rng_state(),
                    'train_loader_generator_state': generator.get_state() if generator is not None else None,
                },
                last_checkpoint_path,
            )

        print(
            f"[{variant.experiment_id}/seed_{seed}] epoch {epoch_index + 1:03d} | "
            f"JA {validation_jaccard:.4f} | PRAUC {row['validation_prauc']:.4f} | "
            f"Add AP {row['add_micro_ap']:.4f} | Add R@K {row['add_recall_at_true_k']:.4f} | "
            f"no improve {no_improvement}/{config.early_stopping_patience}"
        )
        if no_improvement >= config.early_stopping_patience:
            break

    checkpoint_path = run_dir / 'best_checkpoint.pt'
    if not checkpoint_path.exists():
        raise RuntimeError('Training ended without a best checkpoint')
    checkpoint = _torch_load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state'])

    validation_cache = collect_prediction_cache(
        model,
        validation_loader,
        device,
        'validation-final',
        cohort_evidence_factor=1.0,
    )
    calibration, calibration_rows = fit_cardinality_calibration_with_trace(validation_cache, config)
    validation_remove_count, validation_add_count = decode_calibrated_cardinalities(validation_cache, calibration)
    validation_prediction = decode_prescription(validation_cache, validation_remove_count, validation_add_count)
    validation_result = evaluate_predictions(
        validation_cache,
        validation_prediction,
        'validation-final',
        ddi_adjacency,
    )
    save_json(run_dir / 'calibration.json', asdict(calibration))
    save_csv(run_dir / 'validation_calibration_search.csv', calibration_rows)
    save_json(
        run_dir / 'validation_summary.json',
        {
            'global': validation_result['global_full'],
            'ranking': validation_result['ranking'],
            'diagnostics': validation_result['diagnostic_summary'],
            'calibration': asdict(calibration),
        },
    )
    save_csv(run_dir / 'validation_patient_metrics.csv', validation_result['patient_rows'])
    save_csv(run_dir / 'validation_transition_buckets.csv', validation_result['bucket_rows'])
    torch.save(validation_prediction, run_dir / 'validation_prediction.pt')

    test_cache = collect_prediction_cache(
        model,
        test_loader,
        device,
        'test',
        cohort_evidence_factor=1.0,
    )
    remove_count, add_count = decode_calibrated_cardinalities(test_cache, calibration)
    test_prediction = decode_prescription(test_cache, remove_count, add_count)
    test_result = evaluate_predictions(test_cache, test_prediction, 'test', ddi_adjacency)
    bootstrap = mrdtr_bootstrap_evaluation(
        test_cache,
        test_prediction,
        ddi_adjacency,
        repetitions=config.bootstrap_repetitions,
        sample_fraction=config.bootstrap_sample_fraction,
        seed=config.bootstrap_seed,
        replace=config.bootstrap_with_replacement,
    )

    save_csv(run_dir / 'test_patient_metrics.csv', test_result['patient_rows'])
    save_csv(run_dir / 'test_transition_buckets.csv', test_result['bucket_rows'])
    save_csv(
        run_dir / 'test_predictions.csv',
        prediction_detail_rows(test_cache, test_prediction, bundle.vocab['med']),
    )
    save_csv(
        run_dir / 'test_medication_metrics.csv',
        medication_level_rows(test_cache, test_prediction, bundle.vocab['med'], train_examples),
    )
    save_csv(
        run_dir / 'test_subgroup_metrics.csv',
        subgroup_metric_rows(test_cache, test_prediction, ddi_adjacency),
    )
    save_csv(run_dir / 'mrdtr_bootstrap_metrics.csv', bootstrap['rows'])
    np.save(run_dir / 'mrdtr_bootstrap_indices.npy', bootstrap['indices'])
    save_json(
        run_dir / 'mrdtr_bootstrap_summary.json',
        {key: value for key, value in bootstrap.items() if key not in {'rows', 'indices'}},
    )

    count_summary = test_result['diagnostic_summary']
    save_csv(
        run_dir / 'test_count_comparison.csv',
        [
            {
                'quantity': 'keep',
                'raw_expected': count_summary['raw_expected_keep_count'],
                'decoded': count_summary['decoded_keep_count'],
                'true': count_summary['true_keep_count'],
                'decoded_minus_true': count_summary['decoded_keep_count'] - count_summary['true_keep_count'],
                'decoded_mae': count_summary['keep_count_mae'],
            },
            {
                'quantity': 'add',
                'raw_expected': count_summary['raw_expected_add_count'],
                'decoded': count_summary['decoded_add_count'],
                'true': count_summary['true_add_count'],
                'decoded_minus_true': count_summary['decoded_add_count'] - count_summary['true_add_count'],
                'decoded_mae': count_summary['add_count_mae'],
            },
            {
                'quantity': 'remove',
                'raw_expected': float(test_cache['expected_remove_count'].mean().item()),
                'decoded': count_summary['decoded_remove_count'],
                'true': count_summary['true_remove_count'],
                'decoded_minus_true': count_summary['decoded_remove_count'] - count_summary['true_remove_count'],
                'decoded_mae': count_summary['remove_count_mae'],
            },
            {
                'quantity': 'current_total',
                'raw_expected': count_summary['raw_expected_keep_count'] + count_summary['raw_expected_add_count'],
                'decoded': count_summary['decoded_current_count'],
                'true': count_summary['true_current_count'],
                'decoded_minus_true': count_summary['decoded_current_count'] - count_summary['true_current_count'],
                'decoded_mae': count_summary['current_count_mae'],
            },
        ],
    )

    if config.save_full_prediction_cache:
        torch.save(validation_cache, run_dir / 'validation_cache.pt')
        torch.save(test_cache, run_dir / 'test_cache.pt')
    torch.save(test_prediction, run_dir / 'test_prediction.pt')
    save_json(run_dir / 'final_cohort_parameters.json', cohort_parameter_snapshot(model))

    summary = {
        'architecture_version': ARCHITECTURE_VERSION,
        'run_name': f'{variant.experiment_id}_seed_{seed}',
        'experiment': variant.experiment_id,
        'seed': seed,
        'best_epoch': best_epoch + 1,
        'best_validation_jaccard': best_validation_jaccard,
        'final_validation_jaccard': validation_result['global_full']['ja'],
        'calibration_protocol': 'validation_only_jaccard_first_then_frozen_on_test',
        'calibration_uses_test_labels': False,
        'test_ddi': test_result['global_full']['ddi'],
        'test_ddi_pairs_per_visit': test_result['global_full']['ddi_pairs_per_visit'],
        'test_predicted_ddi_node_coverage': test_result['global_full']['predicted_ddi_node_coverage'],
        'test_reference_ddi_node_coverage': test_result['global_full']['reference_ddi_node_coverage'],
        'test_independent_marginal_ddi_rate': test_result['global_full']['independent_marginal_ddi_rate'],
        'test_reference_ddi_pair_recall': test_result['global_full']['reference_ddi_pair_recall'],
        'test_ja': test_result['global_full']['ja'],
        'test_prauc': test_result['global_full']['prauc'],
        'test_p': test_result['global_full']['p'],
        'test_r': test_result['global_full']['r'],
        'test_f1': test_result['global_full']['f1'],
        'parameters': parameter_count(model),
        'trainable_parameters': parameter_count(model, trainable_only=True),
        'buffer_values': buffer_value_count(model),
        'tensor_storage_megabytes': tensor_storage_megabytes(model),
        'training_time_seconds': time.time() - start_time,
        'remove_scale': calibration.remove_scale,
        'remove_bias': calibration.remove_bias,
        'add_scale': calibration.add_scale,
        'add_bias': calibration.add_bias,
        'remove_probability_blend': calibration.remove_probability_blend,
        'add_probability_blend': calibration.add_probability_blend,
        'calibration_count_mae': calibration.validation_count_mae,
        **cohort_parameter_snapshot(model),
        **{f'test_{key}': value for key, value in test_result['ranking'].items()},
        **{f'test_{key}': value for key, value in test_result['diagnostic_summary'].items()},
        **{f'bootstrap_{key}_mean': value for key, value in bootstrap['mean'].items()},
        **{f'bootstrap_{key}_std': value for key, value in bootstrap['std'].items()},
    }
    save_json(run_dir / 'test_summary.json', summary)
    atomic_marker(run_dir / 'completed.marker', json.dumps({'completed_at': datetime.now().isoformat()}))
    return {'summary': summary, 'run_dir': run_dir}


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
