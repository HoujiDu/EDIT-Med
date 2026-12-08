"""The EDIT-Med model: directional Keep/Add scoring and revision-size heads."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .config import ModelVariantConfig, TrainingConfig
from .encoders import AnchorContextEncoder
from .cohort import CohortTransitionEvidence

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
