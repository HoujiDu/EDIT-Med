"""Revision-size calibration and prescription decoding."""
from __future__ import annotations

from dataclasses import asdict
from typing import Any

import numpy as np
import torch

from .config import CardinalityCalibration, TrainingConfig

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
