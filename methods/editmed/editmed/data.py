"""Canonical patient records, prescription-transition examples, and batching."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.data import Dataset

from .utils import load_pickle, save_json, save_pickle
from .config import TrainingConfig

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
