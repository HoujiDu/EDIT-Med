"""Training loop, checkpoint selection, and the full train/evaluate pipeline."""
from __future__ import annotations

import json
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from .utils import (
    _device,
    _make_grad_scaler,
    _torch_load,
    atomic_marker,
    buffer_value_count,
    capture_rng_state,
    environment_manifest,
    nonfinite_tensor_names,
    parameter_count,
    progress,
    restore_rng_state,
    safe_mean,
    save_csv,
    save_json,
    set_seed,
    tensor_storage_megabytes,
)
from .config import (
    ARCHITECTURE_VERSION,
    ModelVariantConfig,
    TrainingConfig,
    adapt_cardinality_limits,
)
from .data import (
    CanonicalBundle,
    EditBatchCollator,
    MetaFeatureNormalizer,
    build_edit_examples,
    make_dataloader,
    move_batch_to_device,
    summarize_edit_examples,
)
from .cohort import (
    COHORT_RELATIONS,
    build_cohort_evidence_bank,
    estimate_direction_positive_weights,
    estimate_medication_direction_biases,
)
from .model import EditMedModel
from .losses import compute_training_objective
from .decoding import (
    decode_calibrated_cardinalities,
    decode_prescription,
    fit_cardinality_calibration,
    fit_cardinality_calibration_with_trace,
)
from .evaluation import (
    collect_prediction_cache,
    evaluate_predictions,
    medication_level_rows,
    mrdtr_bootstrap_evaluation,
    prediction_detail_rows,
    subgroup_metric_rows,
)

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
