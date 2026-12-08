"""Prediction caching, metrics, DDI diagnostics, bootstrap evaluation, and result tables."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader

from .utils import _progress, nonfinite_tensor_names
from .data import move_batch_to_device
from .model import EditMedModel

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
