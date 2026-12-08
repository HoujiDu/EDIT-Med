"""Training configuration, model variants, and the experiment registry."""
from __future__ import annotations

import math
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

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
