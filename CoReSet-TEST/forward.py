from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import math
from dataclasses import dataclass, field
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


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
    prediction_head: str = "linear"


def lengths_to_padding_mask(
    lengths: torch.Tensor,
    max_len: int,
) -> torch.Tensor:
    """Return a Transformer padding mask with True on padded frames."""
    lengths = torch.as_tensor(lengths, dtype=torch.long)
    frame_ids = torch.arange(max_len, device=lengths.device)
    return frame_ids.unsqueeze(0) >= lengths.unsqueeze(1)


def restrict_valid_mask_to_tail(
    valid_mask: torch.Tensor,
    tail_frames: int,
) -> torch.Tensor:
    """Restrict loss supervision to a fixed output tail of each window.

    A value of zero preserves the complete valid prefix.  For the official
    REACT2025 online geometry, a 60-frame speaker window uses ``tail_frames=30``
    so the first 30 frames remain context and only the final 30 are outputs.
    """
    if valid_mask.ndim != 2:
        raise ValueError("valid_mask must have shape [B,T]")
    if tail_frames < 0 or tail_frames > valid_mask.shape[1]:
        raise ValueError("tail_frames must be in [0,T]")
    if tail_frames == 0:
        return valid_mask
    tail_start = valid_mask.shape[1] - tail_frames
    frame_ids = torch.arange(valid_mask.shape[1], device=valid_mask.device)
    return valid_mask & (frame_ids.unsqueeze(0) >= tail_start)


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
                f"Sequence length {inputs.shape[1]} exceeds configured "
                f"maximum {self.encoding.shape[0]}"
            )
        return inputs + self.encoding[: inputs.shape[1]].to(inputs)


class ConditionFusion(nn.Module):
    """Encode the same three full-sequence conditions used by diffusion."""

    def __init__(self, config: ConditionalREGNNConfig):
        super().__init__()
        hidden_dim = config.hidden_dim

        def projection(input_dim: int) -> nn.Sequential:
            return nn.Sequential(
                nn.LayerNorm(input_dim),
                nn.Linear(input_dim, hidden_dim),
                nn.GELU(),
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
    """Learned relation reasoning among 25 facial attributes.

    The block uses full self-attention and does not encode a fixed FACS or
    anatomy-constrained adjacency.
    """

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
        self.node_embedding = nn.Parameter(
            torch.empty(output_dim, graph_dim)
        )
        nn.init.normal_(self.node_embedding, std=0.02)
        self.context_projection = nn.Linear(context_dim, graph_dim)
        self.value_projection = nn.Linear(1, graph_dim)
        self.attention_norm = nn.LayerNorm(graph_dim)
        self.attention = nn.MultiheadAttention(
            graph_dim,
            graph_heads,
            dropout=dropout,
            batch_first=True,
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
        self,
        context: torch.Tensor,
        values: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch, frames, output_dim = values.shape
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
        attended, _ = self.attention(
            normalized,
            normalized,
            normalized,
            need_weights=False,
        )
        flat_nodes = flat_nodes + attended
        flat_nodes = flat_nodes + self.ffn(self.ffn_norm(flat_nodes))
        residual = self.to_residual(flat_nodes).view(
            batch, frames, output_dim
        )
        residual = residual * valid_mask.unsqueeze(-1).to(residual)
        return values + residual


class ConditionalREGNN(nn.Module):
    """High-appropriateness deterministic listener-reaction anchor.

    This first-stage model predicts a conditional reaction mean and performs
    learned relation reasoning among facial attributes. Semantic residual
    queries are added only after this anchor is frozen.
    """

    def __init__(self, config: ConditionalREGNNConfig):
        super().__init__()
        if config.output_dim != 25:
            raise ValueError(
                "Official REACT FRC requires all 25 facial attributes"
            )
        if config.hidden_dim % config.temporal_heads != 0:
            raise ValueError(
                "hidden_dim must be divisible by temporal_heads"
            )
        if config.prediction_head not in {"linear", "mlp"}:
            raise ValueError("prediction_head must be linear or mlp")
        self.config = config
        self.condition_fusion = ConditionFusion(config)
        self.position_encoding = SinusoidalPositionEncoding(
            config.hidden_dim,
            config.max_seq_len,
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
        if config.prediction_head == "linear":
            self.to_initial_reaction = nn.Linear(
                config.hidden_dim,
                config.output_dim,
            )
        else:
            self.to_initial_reaction = nn.Sequential(
                nn.LayerNorm(config.hidden_dim),
                nn.Linear(config.hidden_dim, 128),
                nn.GELU(),
                nn.Dropout(config.dropout),
                nn.Linear(128, config.output_dim),
            )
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

    def encode_conditions(
        self,
        speaker_audio: torch.Tensor,
        speaker_emotion: torch.Tensor,
        speaker_3dmm: torch.Tensor,
        lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if speaker_audio.ndim != 3:
            raise ValueError("speaker_audio must have shape [B,T,768]")
        frames = speaker_audio.shape[1]
        lengths = torch.as_tensor(
            lengths,
            device=speaker_audio.device,
            dtype=torch.long,
        ).clamp(min=1, max=frames)
        padding_mask = lengths_to_padding_mask(lengths, frames)
        valid_mask = ~padding_mask

        context = self.condition_fusion(
            speaker_audio,
            speaker_emotion,
            speaker_3dmm,
        )
        context = self.position_encoding(context)
        context = self.temporal_encoder(
            context,
            src_key_padding_mask=padding_mask,
        )
        context = context * valid_mask.unsqueeze(-1).to(context)
        return context, valid_mask

    def decode_context(
        self,
        context: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        if context.ndim != 3 or valid_mask.shape != context.shape[:2]:
            raise ValueError("context/valid_mask shapes must be [B,T,C]/[B,T]")
        raw_reaction = self.to_initial_reaction(context)
        for graph_block in self.graph_blocks:
            raw_reaction = graph_block(
                context,
                raw_reaction,
                valid_mask,
            )
        prediction = self.constrain_reaction(raw_reaction)
        prediction = prediction * valid_mask.unsqueeze(-1).to(prediction)
        geometry = {}
        if self.to_listener_3dmm is not None:
            geometry["prediction_3dmm"] = self.to_listener_3dmm(context) * valid_mask.unsqueeze(-1).to(context)
        return {
            **geometry,
            "prediction": prediction,
            "raw_prediction": raw_reaction,
            "context": context,
            "valid_mask": valid_mask,
        }

    def forward(
        self,
        speaker_audio: torch.Tensor,
        speaker_emotion: torch.Tensor,
        speaker_3dmm: torch.Tensor,
        lengths: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        context, valid_mask = self.encode_conditions(
            speaker_audio, speaker_emotion, speaker_3dmm, lengths,
        )
        return self.decode_context(context, valid_mask)


@dataclass(frozen=True)
class ExpertStudentConfig:
    backbone: ConditionalREGNNConfig = field(default_factory=ConditionalREGNNConfig)
    num_experts: int = 10
    expert_embedding_dim: int = 64


class ExpertConditionalREGNN(nn.Module):
    """Shared encoder/decoder; expert ID modulates the encoded time sequence."""

    def __init__(self, config: ExpertStudentConfig):
        super().__init__()
        if config.num_experts < 1 or config.expert_embedding_dim < 1:
            raise ValueError("num_experts and expert_embedding_dim must be positive")
        self.config = config
        self.backbone = ConditionalREGNN(config.backbone)
        self.expert_embedding = nn.Embedding(
            config.num_experts, config.expert_embedding_dim,
        )
        self.expert_modulation = nn.Sequential(
            nn.Linear(config.expert_embedding_dim, config.backbone.hidden_dim),
            nn.GELU(),
            nn.Linear(config.backbone.hidden_dim, config.backbone.hidden_dim),
        )

    def _condition(
        self,
        context: torch.Tensor,
        expert_ids: torch.Tensor,
    ) -> torch.Tensor:
        expert_ids = torch.as_tensor(
            expert_ids, device=context.device, dtype=torch.long,
        )
        if expert_ids.shape != (context.shape[0],):
            raise ValueError("expert_ids must have shape [B]")
        if bool(((expert_ids < 0) | (expert_ids >= self.config.num_experts)).any()):
            raise ValueError("expert_ids out of range")
        offset = self.expert_modulation(self.expert_embedding(expert_ids))
        return context + offset.unsqueeze(1)

    def forward(
        self,
        speaker_audio: torch.Tensor,
        speaker_emotion: torch.Tensor,
        speaker_3dmm: torch.Tensor,
        lengths: torch.Tensor,
        expert_ids: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        context, valid_mask = self.backbone.encode_conditions(
            speaker_audio, speaker_emotion, speaker_3dmm, lengths,
        )
        return self.backbone.decode_context(
            self._condition(context, expert_ids), valid_mask,
        )

    def generate(
        self,
        speaker_audio: torch.Tensor,
        speaker_emotion: torch.Tensor,
        speaker_3dmm: torch.Tensor,
        lengths: torch.Tensor,
        expert_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Encode speakers once and decode requested expert slots in chunks."""
        context, valid_mask = self.backbone.encode_conditions(
            speaker_audio, speaker_emotion, speaker_3dmm, lengths,
        )
        batch, frames, hidden = context.shape
        if expert_ids is None:
            expert_ids = torch.arange(
                self.config.num_experts, device=context.device,
            )
        expert_ids = torch.as_tensor(
            expert_ids, device=context.device, dtype=torch.long,
        )
        if expert_ids.ndim != 1:
            raise ValueError("generate expert_ids must be a one-dimensional list")
        count = expert_ids.numel()
        expanded_context = context[:, None].expand(
            batch, count, frames, hidden,
        ).reshape(batch * count, frames, hidden)
        expanded_mask = valid_mask[:, None].expand(
            batch, count, frames,
        ).reshape(batch * count, frames)
        expanded_ids = expert_ids[None].expand(batch, count).reshape(-1)
        output = self.backbone.decode_context(
            self._condition(expanded_context, expanded_ids), expanded_mask,
        )
        result = {}
        for key, value in output.items():
            if value.shape[0] == batch * count:
                result[key] = value.reshape(batch, count, *value.shape[1:])
            else:
                result[key] = value
        result["expert_ids"] = expert_ids
        return result


def stabilize_query0_au_transitions(
    prediction: torch.Tensor,
    source_face: torch.Tensor,
    margin: int = 49,
) -> torch.Tensor:
    """Give each constant query-0 AU one source-aligned transition frame."""
    if (
        prediction.ndim != 3
        or prediction.shape[0] != 10
        or prediction.shape[2] != 25
    ):
        raise ValueError("prediction must be [10,T,25]")
    if source_face.shape != prediction.shape[1:]:
        raise ValueError("source_face must be [T,25] and match prediction")
    if margin < 0 or prediction.shape[1] <= 2 * margin:
        raise ValueError("margin leaves no interior transition frame")
    if (
        not torch.isfinite(prediction).all()
        or not torch.isfinite(source_face).all()
    ):
        raise ValueError("prediction and source_face must be finite")

    result = prediction.clone()
    source_range = source_face.amax(dim=0) - source_face.amin(dim=0)
    # A constant source dimension fixes official TLCC at its boundary lag, so
    # changing the response in those contexts would only perturb quality.
    if torch.any(source_range == 0):
        return result

    query0_aus = result[0, :, :15]
    constant = query0_aus.amax(dim=0) == query0_aus.amin(dim=0)
    interior = source_face[margin:prediction.shape[1] - margin, :15]
    for channel in torch.nonzero(constant, as_tuple=False).flatten().tolist():
        value = float(query0_aus[0, channel])
        if value not in (0.0, 1.0):
            raise ValueError(
                "query-0 AUs must be officially rounded before transition"
            )
        if value == 0.0:
            local_index = int(torch.argmax(interior[:, channel]))
            replacement = 1.0
        else:
            local_index = int(torch.argmin(interior[:, channel]))
            replacement = 0.0
        result[0, margin + local_index, channel] = replacement
    return result


DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / 'checkpoints/coreset_react2025_a0_seed1.pth'
WINDOW = 750
STRIDE = 375


def load_student(checkpoint=DEFAULT_CHECKPOINT, device='cpu'):
    """Return (student, checkpoint metadata), with strict state-dict loading."""
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    config = state['student_config']
    model = ExpertConditionalREGNN(ExpertStudentConfig(
        backbone=ConditionalREGNNConfig(**config['backbone']),
        num_experts=config['num_experts'],
        expert_embedding_dim=config['expert_embedding_dim'],
    ))
    model.load_state_dict(state['state_dict'], strict=True)
    return model.to(device).eval(), {k: v for k, v in state.items() if k != 'state_dict'}


def window_starts(length, window=WINDOW, stride=STRIDE):
    if length < 1 or window < 1 or not 1 <= stride <= window:
        raise ValueError('Need positive length/window and 1 <= stride <= window')
    if length <= window:
        return [0]
    final = length - window
    starts = list(range(0, final + 1, stride))
    if starts[-1] != final:
        starts.append(final)
    return starts


def center_weights(length):
    positions = torch.arange(length, dtype=torch.float32)
    midpoint = (length - 1) / 2.0
    return 1.0 - (positions - midpoint).abs() / ((length + 1) / 2.0)


def prepare_conditions(audio, facial_attributes, coefficients, mean, std, *, normalized=False):
    """Align pre-extracted source streams and apply the paper's 3DMM scaling."""
    streams = [torch.as_tensor(v, dtype=torch.float32).detach().cpu()
               for v in (audio, facial_attributes, coefficients)]
    if streams[2].ndim == 3 and streams[2].shape[1] == 1:
        streams[2] = streams[2][:, 0]
    for value, width in zip(streams, (768, 25, 58)):
        if value.ndim != 2 or value.shape[1] != width or len(value) < 1:
            raise ValueError(f'Expected nonempty [T,{width}], got {tuple(value.shape)}')
        if not torch.isfinite(value).all():
            raise ValueError('Input streams must be finite')
    length = min(map(len, streams))
    streams = [value[:length].contiguous() for value in streams]
    if not normalized:
        mean, std = [torch.as_tensor(v, dtype=torch.float32).reshape(-1) for v in (mean, std)]
        if mean.shape != (58,) or std.shape != (58,) or not torch.isfinite(mean).all() or not torch.isfinite(std).all():
            raise ValueError('Need finite 58-D normalization statistics')
        streams[2] = (streams[2] - mean) / std.clamp_min(1e-8)
    return streams


@torch.inference_mode()
def predict_sequence(model, streams, batch_size=1):
    """Generate [10,T,25] soft outputs with the paper's normalized w^4 fusion.

    Streams are CPU tensors with normalized 3DMM coefficients. Window inference
    uses FP32, no teacher, reference targets, output permutation, or noise.
    """
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    if len(streams) != 3 or any(v.ndim != 2 for v in streams):
        raise ValueError('Expected three [T,D] input streams')
    length = len(streams[0])
    if length < 1 or any(len(v) != length for v in streams):
        raise ValueError('Input streams must have a common nonempty timeline')
    device = next(model.parameters()).device
    model.eval()
    starts = window_starts(length)
    predictions = []
    for offset in range(0, len(starts), batch_size):
        current = starts[offset:offset + batch_size]
        lengths = torch.tensor([min(WINDOW, length - start) for start in current], device=device)
        batch = [torch.stack([F.pad(v[start:start + WINDOW],
                                   (0, 0, 0, max(0, WINDOW - len(v[start:start + WINDOW]))))
                              for start in current]).to(device) for v in streams]
        result = model.generate(*batch, lengths)['prediction']
        predictions.extend(result.detach().float().cpu())
    accumulator = torch.zeros((model.config.num_experts, length, 25), dtype=torch.float32)
    denominator = torch.zeros(length, dtype=torch.float32)
    weights = center_weights(WINDOW).pow(4)
    for prediction, start in zip(predictions, starts):
        valid = min(WINDOW, length - start)
        weight = weights[:valid]
        accumulator[:, start:start + valid] += prediction[:, :valid] * weight[None, :, None]
        denominator[start:start + valid] += weight
    if not (denominator > 0).all():
        raise ValueError('Uncovered output frames')
    return accumulator / denominator[None, :, None]


def paper_postprocess(prediction, source_facial_attributes):
    """Apply official AU rounding and the fixed query-0 transition convention.

    The transition step is defined only when T > 98. It changes one frame in
    each constant query-0 AU for eligible source clips. Keep soft outputs for
    rendering and for analysis of within-set structure.
    """
    result = prediction.clone()
    result[..., :15] = result[..., :15].round()
    if result.shape[1] > 98:
        result = stabilize_query0_au_transitions(result, source_facial_attributes)
    return result


def sources(split):
    base = Path(split) / "facial-attributes"
    return [
        p.relative_to(base)
        for role in ("speaker", "listener")
        for p in sorted((base / role).glob("*/*.npy"))
    ]



def forward(student, audio, attributes, coefficients, *, soft=False):
    model, metadata = student
    norm = metadata["normalization"]
    if len({len(audio), len(attributes), len(coefficients)}) != 1:
        raise ValueError("Unequal stream lengths")
    streams = prepare_conditions(audio, attributes, coefficients, norm["mean"], norm["std"])
    y = predict_sequence(model, streams)
    return y if soft else paper_postprocess(y, streams[1])


def read_inputs(split, path):
    return [np.load(split / name / path, allow_pickle=False).reshape(-1, width)
            for name, width in (("audio-features", 768), ("facial-attributes", 25), ("coefficients", 58))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("result.pt"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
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
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    student = load_student(device=args.device)
    predictions = []
    for i, path in enumerate(paths, 1):
        streams = read_inputs(args.split, path)
        y = forward(student, *streams)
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
