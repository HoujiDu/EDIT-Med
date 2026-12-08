"""Patient-context encoders and medication-specific evidence retrieval."""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from .config import ModelVariantConfig, TrainingConfig
from .data import MetaFeatureNormalizer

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
    all diagnosis/procedure/medication visits before that target and the
    current diagnosis/procedure information; the target medication set is the
    prediction target.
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
