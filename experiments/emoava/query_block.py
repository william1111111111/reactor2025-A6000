"""Mam-Reactor query block and masked balanced transport for EmoAva."""
from dataclasses import dataclass

import torch
from torch import nn
from mamba_ssm import Mamba


@dataclass(frozen=True)
class QueryMambaConfig:
    query_dim: int
    d_model: int
    d_state: int
    expand: int
    d_conv: int = 4
    dropout: float = 0.0
    bidirectional: bool = True


def reverse_valid_prefix(
    values: torch.Tensor,
    lengths: torch.Tensor,
) -> torch.Tensor:
    """Reverse each valid prefix and keep padded positions at zero."""
    batch, frames, channels = values.shape
    frame_ids = torch.arange(frames, device=values.device)
    valid = frame_ids.unsqueeze(0) < lengths.unsqueeze(1)
    reverse_ids = (
        lengths.unsqueeze(1) - 1 - frame_ids.unsqueeze(0)
    ).clamp(min=0, max=frames - 1)
    reversed_values = values.gather(
        1,
        reverse_ids.unsqueeze(-1).expand(batch, frames, channels),
    )
    return reversed_values * valid.unsqueeze(-1).to(reversed_values)


class QueryConditionedMambaBlock(nn.Module):
    def __init__(
        self,
        config: QueryMambaConfig,
    ):
        super().__init__()
        self.bidirectional = config.bidirectional
        self.norm = nn.LayerNorm(config.d_model)
        self.film = nn.Sequential(
            nn.SiLU(),
            nn.Linear(config.query_dim, 2 * config.d_model),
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
            self.direction_projection = nn.Linear(
                2 * config.d_model,
                config.d_model,
            )
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        inputs: torch.Tensor,
        query_condition: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        normalized = self.norm(inputs)
        scale, shift = self.film(query_condition).chunk(2, dim=-1)
        normalized = (
            normalized
            * (1.0 + 0.1 * torch.tanh(scale).unsqueeze(1))
            + shift.unsqueeze(1)
        )
        forward_output = self.forward_mamba(normalized)
        if self.bidirectional:
            reversed_inputs = reverse_valid_prefix(normalized, lengths)
            backward_output = self.backward_mamba(reversed_inputs)
            backward_output = reverse_valid_prefix(
                backward_output,
                lengths,
            )
            update = self.direction_projection(
                torch.cat((forward_output, backward_output), dim=-1)
            )
        else:
            update = forward_output
        return inputs + self.dropout(update)


def masked_sinkhorn_transport(
    cost: torch.Tensor,
    valid_targets: torch.Tensor,
    temperature: float,
    iterations: int,
) -> torch.Tensor:
    """Balanced query transport over only the available target columns.

    Rows always carry uniform mass.  Valid target columns share uniform mass;
    unavailable target columns carry zero mass.  This supports training clips
    with fewer than ten usable same-session reactions without assigning a
    query to an invalid, maximum-cost target.
    """
    if cost.ndim != 3:
        raise ValueError("cost must have shape [B,Q,K]")
    if valid_targets.shape != (cost.shape[0], cost.shape[2]):
        raise ValueError("valid_targets must have shape [B,K]")
    if temperature <= 0.0 or iterations <= 0:
        raise ValueError("temperature and iterations must be positive")
    valid_columns = valid_targets[:, None, :]
    safe_cost = cost.masked_fill(~valid_columns, 0.0)
    log_zero = torch.full_like(safe_cost, -1e4)
    log_transport = torch.where(
        valid_columns,
        -safe_cost / temperature,
        log_zero,
    )
    log_row_mass = -torch.log(
        cost.new_full(
            (cost.shape[0], 1, 1),
            float(cost.shape[1]),
        )
    )
    valid_count = (
        valid_targets.sum(dim=-1, keepdim=True).to(cost).clamp_min(1.0)
    )
    log_column_mass = -torch.log(valid_count).unsqueeze(1)
    for _ in range(iterations):
        log_transport = (
            log_transport
            - torch.logsumexp(log_transport, dim=2, keepdim=True)
            + log_row_mass
        )
        column_logsumexp = torch.logsumexp(
            log_transport,
            dim=1,
            keepdim=True,
        )
        normalized_columns = (
            log_transport - column_logsumexp + log_column_mass
        )
        log_transport = torch.where(
            valid_columns,
            normalized_columns,
            log_zero,
        )
    return torch.exp(log_transport)
