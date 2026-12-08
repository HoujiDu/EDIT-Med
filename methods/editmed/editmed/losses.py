"""Directional supervision and revision-level consistency objectives."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from .config import ModelVariantConfig, TrainingConfig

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
