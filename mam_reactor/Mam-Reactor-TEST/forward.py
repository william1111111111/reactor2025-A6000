from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
from typing import Dict, Optional, Sequence
from dataclasses import dataclass
import numpy as np
from safetensors.torch import load_file
import torch.nn.functional as F
import torch
import torch.nn as nn

try:
    from mamba_ssm import Mamba

    _MAMBA_IMPORT_ERROR = None
except ImportError as exc:
    Mamba = None
    _MAMBA_IMPORT_ERROR = exc


@dataclass(frozen=True)
class QueryMambaConfig:
    num_queries: int = 10
    query_dim: int = 64
    d_model: int = 128
    d_state: int = 16
    d_conv: int = 4
    expand: int = 2
    layers: int = 2
    dropout: float = 0.0
    max_residual_logit: float = 1.5
    bidirectional: bool = True


def reverse_valid_prefix(values: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    (batch, frames, channels) = values.shape
    frame_ids = torch.arange(frames, device=values.device)
    valid = frame_ids.unsqueeze(0) < lengths.unsqueeze(1)
    reverse_ids = (lengths.unsqueeze(1) - 1 - frame_ids.unsqueeze(0)).clamp(
        min=0, max=frames - 1
    )
    reversed_values = values.gather(
        1, reverse_ids.unsqueeze(-1).expand(batch, frames, channels)
    )
    return reversed_values * valid.unsqueeze(-1).to(reversed_values)


class QueryConditionedMambaBlock(nn.Module):
    def __init__(self, config: QueryMambaConfig):
        super().__init__()
        if Mamba is None:
            raise RuntimeError(
                "mamba_ssm is required for Query-Residual Mamba"
            ) from _MAMBA_IMPORT_ERROR
        self.bidirectional = config.bidirectional
        self.norm = nn.LayerNorm(config.d_model)
        self.film = nn.Sequential(
            nn.SiLU(), nn.Linear(config.query_dim, 2 * config.d_model)
        )
        self.forward_mamba = Mamba(
            d_model=config.d_model,
            d_state=config.d_state,
            d_conv=config.d_conv,
            expand=config.expand,
        )
        if self.bidirectional:
            self.backward_mamba = Mamba(
                d_model=config.d_model,
                d_state=config.d_state,
                d_conv=config.d_conv,
                expand=config.expand,
            )
            self.direction_projection = nn.Linear(2 * config.d_model, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self, inputs: torch.Tensor, query_condition: torch.Tensor, lengths: torch.Tensor
    ) -> torch.Tensor:
        normalized = self.norm(inputs)
        (scale, shift) = self.film(query_condition).chunk(2, dim=-1)
        normalized = normalized * (
            1.0 + 0.1 * torch.tanh(scale).unsqueeze(1)
        ) + shift.unsqueeze(1)
        forward_output = self.forward_mamba(normalized)
        if self.bidirectional:
            reversed_inputs = reverse_valid_prefix(normalized, lengths)
            backward_output = self.backward_mamba(reversed_inputs)
            backward_output = reverse_valid_prefix(backward_output, lengths)
            update = self.direction_projection(
                torch.cat((forward_output, backward_output), dim=-1)
            )
        else:
            update = forward_output
        return inputs + self.dropout(update)


class QueryConditionedFrameMLPBlock(nn.Module):
    def __init__(self, config: QueryMambaConfig, hidden_dim: int = 1034):
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError("Frame-MLP hidden_dim must be positive")
        self.norm = nn.LayerNorm(config.d_model)
        self.film = nn.Sequential(
            nn.SiLU(), nn.Linear(config.query_dim, 2 * config.d_model)
        )
        self.frame_mlp = nn.Sequential(
            nn.Linear(config.d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, config.d_model),
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self, inputs: torch.Tensor, query_condition: torch.Tensor, lengths: torch.Tensor
    ) -> torch.Tensor:
        normalized = self.norm(inputs)
        (scale, shift) = self.film(query_condition).chunk(2, dim=-1)
        normalized = normalized * (
            1.0 + 0.1 * torch.tanh(scale).unsqueeze(1)
        ) + shift.unsqueeze(1)
        update = self.frame_mlp(normalized)
        frame_ids = torch.arange(inputs.shape[1], device=inputs.device)
        valid = frame_ids.unsqueeze(0) < lengths.unsqueeze(1)
        update = update * valid.unsqueeze(-1).to(update)
        return inputs + self.dropout(update)


@dataclass(frozen=True)
class ConditionalREGNNConfig:
    audio_dim: int = 768
    speaker_emotion_dim: int = 25
    speaker_3dmm_dim: int = 58
    output_dim: int = 25
    hidden_dim: int = 256
    temporal_layers: int = 4
    temporal_heads: int = 8
    graph_dim: int = 64
    graph_layers: int = 2
    graph_heads: int = 4
    dropout: float = 0.1
    max_seq_len: int = 750
    listener_3dmm: bool = False


def lengths_to_padding_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
    lengths = torch.as_tensor(lengths, dtype=torch.long)
    frame_ids = torch.arange(max_len, device=lengths.device)
    return frame_ids.unsqueeze(0) >= lengths.unsqueeze(1)


class SinusoidalPositionEncoding(nn.Module):
    def __init__(self, hidden_dim: int, max_seq_len: int):
        super().__init__()
        if hidden_dim <= 0 or max_seq_len <= 0:
            raise ValueError("hidden_dim and max_seq_len must be positive")
        positions = torch.arange(max_seq_len, dtype=torch.float32).unsqueeze(1)
        frequencies = torch.exp(
            torch.arange(0, hidden_dim, 2, dtype=torch.float32)
            * (-math.log(10000.0) / hidden_dim)
        )
        encoding = torch.zeros(max_seq_len, hidden_dim)
        encoding[:, 0::2] = torch.sin(positions * frequencies)
        if hidden_dim > 1:
            encoding[:, 1::2] = torch.cos(
                positions * frequencies[: encoding[:, 1::2].shape[1]]
            )
        self.register_buffer("encoding", encoding, persistent=False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.shape[1] > self.encoding.shape[0]:
            raise ValueError(
                f"Sequence length {inputs.shape[1]} exceeds configured maximum {self.encoding.shape[0]}"
            )
        return inputs + self.encoding[: inputs.shape[1]].to(inputs)


class ConditionFusion(nn.Module):
    def __init__(self, config: ConditionalREGNNConfig):
        super().__init__()
        hidden_dim = config.hidden_dim

        def projection(input_dim: int) -> nn.Sequential:
            return nn.Sequential(
                nn.LayerNorm(input_dim), nn.Linear(input_dim, hidden_dim), nn.GELU()
            )

        self.audio_projection = projection(config.audio_dim)
        self.emotion_projection = projection(config.speaker_emotion_dim)
        self.face_projection = projection(config.speaker_3dmm_dim)
        self.fusion = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.LayerNorm(hidden_dim),
        )

    def forward(
        self,
        speaker_audio: torch.Tensor,
        speaker_emotion: torch.Tensor,
        speaker_3dmm: torch.Tensor,
    ) -> torch.Tensor:
        expected_prefix = speaker_audio.shape[:2]
        if (
            speaker_emotion.shape[:2] != expected_prefix
            or speaker_3dmm.shape[:2] != expected_prefix
        ):
            raise ValueError("All conditional streams must share [B,T]")
        encoded = torch.cat(
            (
                self.audio_projection(speaker_audio),
                self.emotion_projection(speaker_emotion),
                self.face_projection(speaker_3dmm),
            ),
            dim=-1,
        )
        return self.fusion(encoded)


class RelationGraphBlock(nn.Module):
    def __init__(
        self,
        context_dim: int,
        output_dim: int,
        graph_dim: int,
        graph_heads: int,
        dropout: float,
    ):
        super().__init__()
        if graph_dim % graph_heads != 0:
            raise ValueError("graph_dim must be divisible by graph_heads")
        self.output_dim = output_dim
        self.node_embedding = nn.Parameter(torch.empty(output_dim, graph_dim))
        nn.init.normal_(self.node_embedding, std=0.02)
        self.context_projection = nn.Linear(context_dim, graph_dim)
        self.value_projection = nn.Linear(1, graph_dim)
        self.attention_norm = nn.LayerNorm(graph_dim)
        self.attention = nn.MultiheadAttention(
            graph_dim, graph_heads, dropout=dropout, batch_first=True
        )
        self.ffn_norm = nn.LayerNorm(graph_dim)
        self.ffn = nn.Sequential(
            nn.Linear(graph_dim, 4 * graph_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * graph_dim, graph_dim),
            nn.Dropout(dropout),
        )
        self.to_residual = nn.Linear(graph_dim, 1)
        nn.init.zeros_(self.to_residual.weight)
        nn.init.zeros_(self.to_residual.bias)

    def forward(
        self, context: torch.Tensor, values: torch.Tensor, valid_mask: torch.Tensor
    ) -> torch.Tensor:
        (batch, frames, output_dim) = values.shape
        if output_dim != self.output_dim:
            raise ValueError(
                f"Expected {self.output_dim} graph nodes, got {output_dim}"
            )
        node_states = (
            self.context_projection(context).unsqueeze(2)
            + self.value_projection(values.unsqueeze(-1))
            + self.node_embedding.view(1, 1, output_dim, -1)
        )
        flat_nodes = node_states.view(batch * frames, output_dim, -1)
        normalized = self.attention_norm(flat_nodes)
        (attended, _) = self.attention(
            normalized, normalized, normalized, need_weights=False
        )
        flat_nodes = flat_nodes + attended
        flat_nodes = flat_nodes + self.ffn(self.ffn_norm(flat_nodes))
        residual = self.to_residual(flat_nodes).view(batch, frames, output_dim)
        residual = residual * valid_mask.unsqueeze(-1).to(residual)
        return values + residual


class ConditionalREGNN(nn.Module):
    def __init__(self, config: ConditionalREGNNConfig):
        super().__init__()
        if config.output_dim != 25:
            raise ValueError("Official REACT FRC requires all 25 facial attributes")
        if config.hidden_dim % config.temporal_heads != 0:
            raise ValueError("hidden_dim must be divisible by temporal_heads")
        self.config = config
        self.condition_fusion = ConditionFusion(config)
        self.position_encoding = SinusoidalPositionEncoding(
            config.hidden_dim, config.max_seq_len
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.hidden_dim,
            nhead=config.temporal_heads,
            dim_feedforward=4 * config.hidden_dim,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config.temporal_layers,
            norm=nn.LayerNorm(config.hidden_dim),
        )
        self.to_initial_reaction = nn.Linear(config.hidden_dim, config.output_dim)
        self.to_listener_3dmm = (
            nn.Linear(config.hidden_dim, 58) if config.listener_3dmm else None
        )
        self.graph_blocks = nn.ModuleList(
            [
                RelationGraphBlock(
                    context_dim=config.hidden_dim,
                    output_dim=config.output_dim,
                    graph_dim=config.graph_dim,
                    graph_heads=config.graph_heads,
                    dropout=config.dropout,
                )
                for _ in range(config.graph_layers)
            ]
        )

    @staticmethod
    def constrain_reaction(raw_reaction: torch.Tensor) -> torch.Tensor:
        au = torch.sigmoid(raw_reaction[..., :15])
        valence_arousal = torch.tanh(raw_reaction[..., 15:17])
        expression = torch.softmax(raw_reaction[..., 17:25], dim=-1)
        return torch.cat((au, valence_arousal, expression), dim=-1)

    def forward(
        self,
        speaker_audio: torch.Tensor,
        speaker_emotion: torch.Tensor,
        speaker_3dmm: torch.Tensor,
        lengths: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        if speaker_audio.ndim != 3:
            raise ValueError("speaker_audio must have shape [B,T,768]")
        frames = speaker_audio.shape[1]
        lengths = torch.as_tensor(
            lengths, device=speaker_audio.device, dtype=torch.long
        ).clamp(min=1, max=frames)
        padding_mask = lengths_to_padding_mask(lengths, frames)
        valid_mask = ~padding_mask
        context = self.condition_fusion(speaker_audio, speaker_emotion, speaker_3dmm)
        context = self.position_encoding(context)
        context = self.temporal_encoder(context, src_key_padding_mask=padding_mask)
        context = context * valid_mask.unsqueeze(-1).to(context)
        raw_reaction = self.to_initial_reaction(context)
        for graph_block in self.graph_blocks:
            raw_reaction = graph_block(context, raw_reaction, valid_mask)
        prediction = self.constrain_reaction(raw_reaction)
        prediction = prediction * valid_mask.unsqueeze(-1).to(prediction)
        geometry = {}
        if self.to_listener_3dmm is not None:
            geometry["prediction_3dmm"] = self.to_listener_3dmm(
                context
            ) * valid_mask.unsqueeze(-1).to(context)
        return {
            **geometry,
            "prediction": prediction,
            "raw_prediction": raw_reaction,
            "context": context,
            "valid_mask": valid_mask,
        }


NUM_EMOTIONS = 8
NUM_OFFICIAL_QUERIES = 10


@dataclass(frozen=True)
class EmotionQueryMambaConfig:
    num_queries: int = NUM_OFFICIAL_QUERIES
    num_emotions: int = NUM_EMOTIONS
    query_dim: int = 64
    d_model: int = 128
    d_state: int = 16
    d_conv: int = 4
    expand: int = 2
    layers: int = 2
    dropout: float = 0.0
    max_residual_logit: float = 1.5
    bidirectional: bool = True
    temporal_backbone: str = "mamba"
    mlp_hidden_dim: int = 1034
    compatibility_mode: str = "target_support"
    compatibility_temperature: float = 1.0
    gate_temperature: float = 1.0
    gate_floor: float = 0.05
    gate_warmup_steps: int = 0
    gate_top_m: int = 0
    mixture_mode: str = "predicted_support"
    static_style_adapter: bool = False
    style_adapter_hidden: int = 128
    max_style_logit: float = 0.75
    listener_3dmm: bool = False

    @classmethod
    def from_checkpoint_payload(
        cls, payload: Dict[str, object]
    ) -> "EmotionQueryMambaConfig":
        values = dict(payload)
        if "compatibility_mode" not in values:
            values["compatibility_mode"] = "legacy_relative_softmax"
        if "gate_temperature" not in values:
            values["gate_temperature"] = values.get("compatibility_temperature", 1.0)
        values.setdefault("gate_warmup_steps", 0)
        values.setdefault("gate_top_m", 0)
        values.setdefault("mixture_mode", "predicted_support")
        values.setdefault("temporal_backbone", "mamba")
        values.setdefault("mlp_hidden_dim", 1034)
        return cls(**values)


def independent_support_probabilities(
    logits: torch.Tensor, temperature: float
) -> torch.Tensor:
    if logits.ndim != 2 or logits.shape[-1] != NUM_EMOTIONS:
        raise ValueError("logits must have shape [B,8]")
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    return torch.sigmoid(logits / temperature)


def _support_top_m_mask(support_probs: torch.Tensor, top_m: int) -> torch.Tensor:
    if not 0 <= top_m <= support_probs.shape[-1]:
        raise ValueError("top_m must be in [0,num_emotions]")
    if top_m == 0 or top_m == support_probs.shape[-1]:
        return torch.ones_like(support_probs, dtype=torch.bool)
    indices = torch.topk(
        support_probs, k=top_m, dim=-1, largest=True, sorted=False
    ).indices
    mask = torch.zeros_like(support_probs, dtype=torch.bool)
    return mask.scatter(-1, indices, True)


def normalize_support_mixture(
    support_probs: torch.Tensor, top_m: int = 0
) -> torch.Tensor:
    mask = _support_top_m_mask(support_probs, top_m)
    selected = support_probs * mask.to(support_probs)
    denominator = selected.sum(dim=-1, keepdim=True)
    uniform = torch.full_like(selected, 1.0 / selected.shape[-1])
    return torch.where(
        denominator > 1e-08, selected / denominator.clamp_min(1e-08), uniform
    )


def apply_support_gates(
    support_probs: torch.Tensor,
    gate_floor: float,
    top_m: int = 0,
) -> torch.Tensor:
    if not 0.0 <= gate_floor <= 1.0:
        raise ValueError("gate_floor must be in [0,1]")
    mask = _support_top_m_mask(support_probs, top_m)
    active_support = support_probs * mask.to(support_probs)
    predicted_gates = gate_floor + (1.0 - gate_floor) * active_support
    return 1.0 + (predicted_gates - 1.0)


class EmotionQueryResidualMamba(nn.Module):
    def __init__(
        self,
        anchor: ConditionalREGNN,
        config: EmotionQueryMambaConfig,
        freeze_anchor: bool = True,
    ):
        super().__init__()
        if config.num_emotions != NUM_EMOTIONS:
            raise ValueError("Exactly eight emotion queries are required")
        if config.num_queries != config.num_emotions + 2:
            raise ValueError("Queries must be anchor + 8 emotions + one mixture")
        if config.compatibility_mode not in {
            "target_support",
            "legacy_relative_softmax",
        }:
            raise ValueError("Unknown compatibility_mode")
        if config.gate_temperature <= 0.0:
            raise ValueError("gate_temperature must be positive")
        if not 0.0 <= config.gate_floor <= 1.0:
            raise ValueError("gate_floor must be in [0,1]")
        if config.gate_warmup_steps < 0:
            raise ValueError("gate_warmup_steps must be non-negative")
        if not 0 <= config.gate_top_m <= config.num_emotions:
            raise ValueError("gate_top_m must be in [0,num_emotions]")
        if config.mixture_mode not in {"predicted_support", "uniform"}:
            raise ValueError("Unknown mixture_mode")
        if config.style_adapter_hidden <= 0:
            raise ValueError("style_adapter_hidden must be positive")
        if config.max_style_logit < 0.0:
            raise ValueError("max_style_logit must be non-negative")
        if config.temporal_backbone not in {"mamba", "mlp"}:
            raise ValueError("temporal_backbone must be 'mamba' or 'mlp'")
        if config.mlp_hidden_dim <= 0:
            raise ValueError("mlp_hidden_dim must be positive")
        self.anchor = anchor
        self.config = config
        self.freeze_anchor = bool(freeze_anchor)
        if self.freeze_anchor:
            for parameter in self.anchor.parameters():
                parameter.requires_grad_(False)
            self.anchor.eval()
        self.emotion_embeddings = nn.Parameter(
            torch.empty(config.num_emotions, config.query_dim)
        )
        nn.init.orthogonal_(self.emotion_embeddings)
        self.speaker_style_projection = nn.Sequential(
            nn.LayerNorm(anchor.config.hidden_dim),
            nn.Linear(anchor.config.hidden_dim, config.query_dim),
            nn.Tanh(),
        )
        self.query_interaction = nn.Sequential(
            nn.Linear(3 * config.query_dim, 2 * config.query_dim),
            nn.SiLU(),
            nn.Linear(2 * config.query_dim, config.query_dim),
            nn.LayerNorm(config.query_dim),
        )
        self.compatibility_head = nn.Sequential(
            nn.LayerNorm(anchor.config.hidden_dim),
            nn.Linear(anchor.config.hidden_dim, config.num_emotions),
        )
        nn.init.zeros_(self.compatibility_head[-1].weight)
        nn.init.zeros_(self.compatibility_head[-1].bias)
        self.context_projection = nn.Linear(anchor.config.hidden_dim, config.d_model)
        self.query_input_projection = nn.Linear(config.query_dim, config.d_model)
        block_factory = (
            (lambda: QueryConditionedMambaBlock(config))
            if config.temporal_backbone == "mamba"
            else lambda: QueryConditionedFrameMLPBlock(
                config, hidden_dim=config.mlp_hidden_dim
            )
        )
        self.blocks = nn.ModuleList([block_factory() for _ in range(config.layers)])
        self.output_norm = nn.LayerNorm(config.d_model)
        self.to_3dmm = nn.Linear(config.d_model, 58) if config.listener_3dmm else None
        if self.to_3dmm is not None:
            nn.init.normal_(self.to_3dmm.weight, std=0.001)
            nn.init.zeros_(self.to_3dmm.bias)
        self.to_residual = nn.Linear(config.d_model, anchor.config.output_dim)
        nn.init.normal_(self.to_residual.weight, std=0.001)
        nn.init.zeros_(self.to_residual.bias)
        if config.static_style_adapter:
            self.static_style_adapter = nn.Sequential(
                nn.LayerNorm(config.query_dim),
                nn.Linear(config.query_dim, config.style_adapter_hidden),
                nn.SiLU(),
                nn.Linear(config.style_adapter_hidden, anchor.config.output_dim),
            )
            nn.init.zeros_(self.static_style_adapter[-1].weight)
            nn.init.zeros_(self.static_style_adapter[-1].bias)
        else:
            self.static_style_adapter = None

    def _anchor_state(
        self,
        speaker_audio: torch.Tensor,
        speaker_emotion: torch.Tensor,
        speaker_3dmm: torch.Tensor,
        lengths: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        if self.freeze_anchor:
            with torch.no_grad():
                anchor_output = self.anchor(
                    speaker_audio, speaker_emotion, speaker_3dmm, lengths
                )
            context = anchor_output["context"].detach()
            base_raw = anchor_output["raw_prediction"].detach()
            base_prediction = anchor_output["prediction"].detach()
        else:
            anchor_output = self.anchor(
                speaker_audio, speaker_emotion, speaker_3dmm, lengths
            )
            context = anchor_output["context"]
            base_raw = anchor_output["raw_prediction"]
            base_prediction = anchor_output["prediction"]
        valid_mask = anchor_output["valid_mask"]
        frames = context.shape[1]
        lengths = torch.as_tensor(
            lengths, device=context.device, dtype=torch.long
        ).clamp(min=1, max=frames)
        weights = valid_mask.unsqueeze(-1).to(context)
        pooled_context = (context * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(
            1.0
        )
        compatibility_logits = self.compatibility_head(pooled_context)
        if self.config.compatibility_mode == "legacy_relative_softmax":
            compatibility_probs = torch.softmax(
                compatibility_logits / self.config.gate_temperature, dim=-1
            )
            relative_gates = (
                compatibility_probs
                / compatibility_probs.amax(dim=-1, keepdim=True).clamp_min(1e-08)
            ).clamp(0.0, 1.0)
            relative_gates = (
                self.config.gate_floor + (1.0 - self.config.gate_floor) * relative_gates
            )
        else:
            compatibility_probs = independent_support_probabilities(
                compatibility_logits, self.config.gate_temperature
            )
            relative_gates = apply_support_gates(
                compatibility_probs,
                gate_floor=self.config.gate_floor,
                top_m=self.config.gate_top_m,
            )
        if self.config.mixture_mode == "uniform":
            mixture_weights = torch.full_like(
                compatibility_probs, 1.0 / self.config.num_emotions
            )
        else:
            mixture_weights = normalize_support_mixture(
                compatibility_probs,
                top_m=self.config.gate_top_m
                if self.config.compatibility_mode == "target_support"
                else 0,
            )
        if self.config.compatibility_mode == "target_support":
            compatibility_binary_logits = (
                compatibility_logits.float() / self.config.gate_temperature
            )
        else:
            compatibility_binary_logits = torch.logit(
                compatibility_probs.float().clamp(1e-06, 1.0 - 1e-06)
            )
        return {
            "context": context,
            "base_raw": base_raw,
            "base_prediction": base_prediction,
            "valid_mask": valid_mask,
            "lengths": lengths,
            "pooled_context": pooled_context,
            "compatibility_logits": compatibility_logits,
            "compatibility_binary_logits": compatibility_binary_logits,
            "compatibility_probs": compatibility_probs,
            "relative_gates": relative_gates,
            "mixture_weights": mixture_weights,
        }

    def _run_query_codes(
        self,
        state: Dict[str, torch.Tensor],
        query_codes: torch.Tensor,
        query_gates: torch.Tensor,
        residual_scale: float,
        style_residual_scale: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        if residual_scale < 0.0:
            raise ValueError("residual_scale must be non-negative")
        if style_residual_scale is None:
            style_residual_scale = residual_scale
        if style_residual_scale < 0.0:
            raise ValueError("style_residual_scale must be non-negative")
        if query_codes.ndim != 3:
            raise ValueError("query_codes must have shape [B,Q,D]")
        if query_gates.shape != query_codes.shape[:2]:
            raise ValueError("query_gates must have shape [B,Q]")
        context = state["context"]
        valid_mask = state["valid_mask"]
        lengths = state["lengths"]
        pooled_context = state["pooled_context"]
        (batch, queries, _) = query_codes.shape
        frames = context.shape[1]
        speaker_style = self.speaker_style_projection(pooled_context)
        speaker = speaker_style.unsqueeze(1).expand_as(query_codes)
        query_condition = self.query_interaction(
            torch.cat((query_codes, speaker, query_codes * speaker), dim=-1)
        )
        hidden = self.context_projection(context).unsqueeze(
            1
        ) + self.query_input_projection(query_condition).unsqueeze(2)
        hidden = hidden.reshape(batch * queries, frames, self.config.d_model)
        flat_query_condition = query_condition.reshape(
            batch * queries, self.config.query_dim
        )
        flat_lengths = lengths.unsqueeze(1).expand(batch, queries).reshape(-1)
        for block in self.blocks:
            hidden = block(hidden, flat_query_condition, flat_lengths)
        dynamic_residual = (
            residual_scale
            * self.config.max_residual_logit
            * torch.tanh(self.to_residual(self.output_norm(hidden)))
        )
        dynamic_residual = dynamic_residual.view(
            batch, queries, frames, self.anchor.config.output_dim
        )
        if self.static_style_adapter is None:
            style_residual = torch.zeros_like(dynamic_residual)
        else:
            style_residual = (
                (
                    style_residual_scale
                    * self.config.max_style_logit
                    * torch.tanh(self.static_style_adapter(query_condition))
                )
                .unsqueeze(2)
                .expand(batch, queries, frames, self.anchor.config.output_dim)
            )
        query_gate = query_gates[:, :, None, None].to(dynamic_residual)
        frame_mask = valid_mask[:, None, :, None].to(dynamic_residual)
        dynamic_residual = dynamic_residual * query_gate * frame_mask
        style_residual = style_residual * query_gate * frame_mask
        residual = dynamic_residual + style_residual
        residual = residual * frame_mask
        query_raw = state["base_raw"].unsqueeze(1) + residual
        geometry_output = {}
        if self.to_3dmm is not None:
            geometry_output["prediction_3dmm"] = (
                self.to_3dmm(self.output_norm(hidden)).view(batch, queries, frames, 58)
                * frame_mask
            )
        predictions = self.anchor.constrain_reaction(query_raw)
        predictions = predictions * valid_mask[:, None, :, None].to(predictions)
        return {
            "prediction": predictions,
            "raw_prediction": query_raw,
            **geometry_output,
            "residual_raw": residual,
            "dynamic_residual_raw": dynamic_residual,
            "style_residual_raw": style_residual,
            "query_condition": query_condition,
            "query_gates": query_gates,
        }

    def forward(
        self,
        speaker_audio: torch.Tensor,
        speaker_emotion: torch.Tensor,
        speaker_3dmm: torch.Tensor,
        lengths: torch.Tensor,
        residual_scale: float = 1.0,
        style_residual_scale: Optional[float] = None,
        emotion_query_gates_override: Optional[torch.Tensor] = None,
        mixture_weights_override: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        state = self._anchor_state(
            speaker_audio, speaker_emotion, speaker_3dmm, lengths
        )
        batch = speaker_audio.shape[0]
        emotion_codes = self.emotion_embeddings.unsqueeze(0).expand(batch, -1, -1)
        if mixture_weights_override is None:
            mixture_weights = state["mixture_weights"]
        else:
            mixture_weights = torch.as_tensor(
                mixture_weights_override,
                dtype=state["mixture_weights"].dtype,
                device=state["mixture_weights"].device,
            )
            if mixture_weights.shape != (batch, self.config.num_emotions):
                raise ValueError("mixture_weights_override must have shape [B,8]")
            if torch.any(mixture_weights < 0.0):
                raise ValueError("mixture_weights_override must be non-negative")
            mixture_weights = mixture_weights / mixture_weights.sum(
                dim=-1, keepdim=True
            ).clamp_min(1e-08)
        mixture_codes = (mixture_weights @ self.emotion_embeddings).unsqueeze(1)
        query_codes = torch.cat((emotion_codes, mixture_codes), dim=1)
        emotion_query_gates = state["relative_gates"]
        if emotion_query_gates_override is not None:
            emotion_query_gates = torch.as_tensor(
                emotion_query_gates_override,
                dtype=state["relative_gates"].dtype,
                device=state["relative_gates"].device,
            )
            if emotion_query_gates.shape != (batch, self.config.num_emotions):
                raise ValueError("emotion_query_gates_override must have shape [B,8]")
            if torch.any(emotion_query_gates < 0.0) or torch.any(
                emotion_query_gates > 1.0
            ):
                raise ValueError("emotion_query_gates_override must be in [0,1]")
        query_gates = torch.cat(
            (
                emotion_query_gates,
                torch.ones(
                    batch,
                    1,
                    device=speaker_audio.device,
                    dtype=state["relative_gates"].dtype,
                ),
            ),
            dim=1,
        )
        query_output = self._run_query_codes(
            state,
            query_codes,
            query_gates,
            residual_scale,
            style_residual_scale=style_residual_scale,
        )
        predictions = torch.cat(
            (state["base_prediction"].unsqueeze(1), query_output["prediction"]), dim=1
        )
        raw_predictions = torch.cat(
            (state["base_raw"].unsqueeze(1), query_output["raw_prediction"]), dim=1
        )
        return {
            **query_output,
            "prediction": predictions,
            "raw_prediction": raw_predictions,
            "base_prediction": state["base_prediction"],
            "base_raw_prediction": state["base_raw"],
            "context": state["context"],
            "valid_mask": state["valid_mask"],
            "compatibility_logits": state["compatibility_logits"],
            "compatibility_binary_logits": state["compatibility_binary_logits"],
            "compatibility_probs": state["compatibility_probs"],
            "emotion_query_gates": emotion_query_gates,
            "mixture_weights": mixture_weights,
            "original_mixture_weights": state["mixture_weights"],
        }


def apply_residual_channel_multipliers(
    model: nn.Module, output: Dict[str, torch.Tensor], multipliers: Sequence[float]
) -> torch.Tensor:
    required = (
        "base_raw_prediction",
        "base_prediction",
        "dynamic_residual_raw",
        "style_residual_raw",
    )
    missing = [name for name in required if name not in output]
    if missing:
        raise KeyError(
            f"Channel-scaled prediction requires residual outputs; missing {missing}"
        )
    scale = torch.as_tensor(
        multipliers,
        device=output["dynamic_residual_raw"].device,
        dtype=output["dynamic_residual_raw"].dtype,
    )
    output_dim = output["dynamic_residual_raw"].shape[-1]
    if scale.shape != (output_dim,):
        raise ValueError(
            f"residual_channel_multipliers must have one value per output channel, expected {output_dim}, got {tuple(scale.shape)}"
        )
    if torch.any(scale < 0.0):
        raise ValueError("Residual channel multipliers must be non-negative")
    combined_residual = (
        output["dynamic_residual_raw"] + output["style_residual_raw"]
    ) * scale
    query_raw = output["base_raw_prediction"].unsqueeze(1) + combined_residual
    query_prediction = model.anchor.constrain_reaction(query_raw)
    return torch.cat((output["base_prediction"].unsqueeze(1), query_prediction), dim=1)


def from_state(anchor_config, query_config, state):
    model = EmotionQueryResidualMamba(
        ConditionalREGNN(ConditionalREGNNConfig(**anchor_config)),
        EmotionQueryMambaConfig.from_checkpoint_payload(query_config),
    )
    model.load_state_dict(state, strict=True)
    return model.eval()


@torch.inference_mode()
def predict(model, streams, chunk=750):
    audio, attributes, face = streams
    length = len(audio)
    if length < 1 or length != len(attributes) or length != len(face):
        raise ValueError("Expected nonempty streams of equal length")
    device = next(model.parameters()).device
    lengths = torch.tensor(
        [chunk] * (length // chunk) + [length % chunk], device=device
    )

    def split(x):
        return F.pad(x, (0, 0, 0, chunk - length % chunk)).reshape(
            -1, chunk, x.shape[-1]
        )

    blocks = [split(x) for x in streams]
    outputs = []
    for start in range(0, len(lengths), 8):
        inputs = [x[start : start + 8].to(device) for x in blocks]
        raw = model(
            *inputs,
            lengths[start : start + 8],
            residual_scale=0.95,
            style_residual_scale=0.95,
        )
        y = apply_residual_channel_multipliers(
            model, raw, [1.8] * 15 + [0.4] * 2 + [1.6] * 8
        )
        outputs.append(y.float().cpu())
    y = torch.cat(outputs).transpose(0, 1).reshape(10, -1, 25)[:, :length].contiguous()
    y[..., :15] = y[..., :15].round()
    return y


def sources(split):
    base = Path(split) / "facial-attributes"
    return [
        p.relative_to(base)
        for role in ("speaker", "listener")
        for p in sorted((base / role).glob("*/*.npy"))
    ]


def _read(file, width):
    x = torch.from_numpy(np.load(file, allow_pickle=False).astype(np.float32)).reshape(
        -1, width
    )
    if not len(x) or not torch.isfinite(x).all():
        raise ValueError(f"Invalid feature array: {file.name}")
    return x


def inputs(split, source, stats):
    audio, attributes, face = (
        _read(Path(split) / key / source, d)
        for key, d in [
            ("audio-features", 768),
            ("facial-attributes", 25),
            ("coefficients", 58),
        ]
    )
    return normalize(audio, attributes, face, stats)


def normalize(audio, attributes, face, stats):
    if len({len(audio), len(attributes), len(face)}) != 1:
        raise ValueError("Unequal stream lengths")
    mean, std = (
        _read(Path(stats) / name, 58).reshape(58)
        for name in ("mean_face.npy", "std_face.npy")
    )
    return audio, attributes, (face - mean) / std.clamp_min(1e-8)


CHECKPOINTS = Path(__file__).resolve().parent / "checkpoints"


def load_model(device="cuda"):
    cfg = json.loads((CHECKPOINTS / "config.json").read_text())
    state = load_file(str(CHECKPOINTS / "model.safetensors"))
    return from_state(cfg["anchor"], cfg["queries"], state).to(device)


@torch.inference_mode()
def forward(model, audio, attributes, coefficients):
    streams = [torch.as_tensor(x, dtype=torch.float32, device="cpu") for x in
               (audio, attributes, coefficients)]
    for x, width in zip(streams, (768, 25, 58)):
        if x.ndim != 2 or x.shape[1] != width or not torch.isfinite(x).all():
            raise ValueError(f"Expected finite input of shape [T, {width}]")
    return predict(model, normalize(*streams, CHECKPOINTS))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("result.pt"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output filename")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    paths = sources(args.split)
    if args.manifest:
        paths = [Path(line.strip()).with_suffix(".npy") for line in
                 args.manifest.read_text().splitlines() if line.strip()]
    if not paths or len(paths) != len(set(paths)):
        parser.error("Expected a nonempty list of unique input paths")
    paths = paths[:args.limit]
    for path in paths:
        if path.is_absolute() or ".." in path.parts or len(path.parts) != 3:
            parser.error(f"Invalid relative path {path}")
    if not torch.cuda.is_available():
        parser.error("CUDA is required for Mamba inference")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = load_model(args.device)
    predictions = []
    for i, path in enumerate(paths, 1):
        streams = inputs(args.split, path, CHECKPOINTS)
        y = predict(model, streams)
        if y.shape != (10, len(streams[0]), 25) or not torch.isfinite(y).all():
            raise ValueError(f"Invalid output for {path}")
        predictions.append(y)
        if i == 1 or i % 100 == 0 or i == len(paths):
            print(f"{i}/{len(paths)}  {path}  {tuple(y.shape)}", flush=True)
    ids = [p.with_suffix("").as_posix() for p in paths]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"PRED": predictions, "ids": ids}, args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
