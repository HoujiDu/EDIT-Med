"""Training-only cohort transition memory and support-aware cohort evidence."""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch import nn

from .config import TrainingConfig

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
