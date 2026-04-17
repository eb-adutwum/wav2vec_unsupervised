# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# Legacy causal block kept for reference only.
# class CausalConv1d(nn.Module):
#     """Left-padded 1D convolution for causal sequence modeling."""
#
#     def __init__(
#         self,
#         in_channels: int,
#         out_channels: int,
#         kernel_size: int,
#         dilation: int = 1,
#         bias: bool = True,
#     ):
#         super().__init__()
#         self.left_padding = (kernel_size - 1) * dilation
#         self.conv = nn.Conv1d(
#             in_channels,
#             out_channels,
#             kernel_size=kernel_size,
#             padding=0,
#             dilation=dilation,
#             bias=bias,
#         )
#
#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         if self.left_padding > 0:
#             x = F.pad(x, (self.left_padding, 0))
#         return self.conv(x)


class PlainConv1d(nn.Module):
    """Non-causal 1D conv with same-length output at stride=1."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        bias: bool = True,
    ):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding="same",
            dilation=dilation,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Generator(nn.Module):
    """
    Paper-style lightweight generator:
    one non-causal 1D CNN projection from acoustic features to unit logits.

    Input: [batch, time, input_dim]
    Output: logits [batch, time, output_dim]
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        kernel_size: int = 4,
        dropout: float = 0.1,
        dilation: int = 1,
        bias: bool = False,
    ):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.proj = PlainConv1d(
            input_dim,
            output_dim,
            kernel_size=kernel_size,
            stride=1,
            dilation=dilation,
            bias=bias,
        )

    def forward(
        self, features: torch.Tensor, padding_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = self.dropout(features).transpose(1, 2)
        logits = self.proj(x).transpose(1, 2)
        return logits, padding_mask


class Discriminator(nn.Module):
    """
    Paper-style 2-layer CNN discriminator over phoneme-distribution sequences.

    Layer 1: Conv1d(input_dim -> hidden_dim, k=6)
    Layer 2: Conv1d(hidden_dim -> 1, k=6)

    Input: [batch, time, input_dim]
    Output: [batch]
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 384,
        kernel_size: int = 6,
        depth: int = 2,  # kept for config compatibility
        dropout: float = 0.0,
        max_pool: bool = False,
        dilation: int = 1,
    ):
        super().__init__()
        _ = depth
        self.max_pool = max_pool
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()

        self.in_conv = PlainConv1d(
            input_dim,
            hidden_dim,
            kernel_size=kernel_size,
            stride=1,
            dilation=dilation,
            bias=True,
        )
        self.out_conv = PlainConv1d(
            hidden_dim,
            1,
            kernel_size=kernel_size,
            stride=1,
            dilation=dilation,
            bias=True,
        )

    def forward(
        self, x: torch.Tensor, padding_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        h = self.in_conv(x.transpose(1, 2))
        h = self.dropout(self.activation(h))
        scores = self.out_conv(h).transpose(1, 2).squeeze(-1)
        if padding_mask is None:
            return scores.max(dim=-1).values if self.max_pool else scores.mean(dim=-1)

        padding_mask = padding_mask[:, : scores.size(1)]
        if self.max_pool:
            masked = scores.masked_fill(padding_mask, float("-inf"))
            pooled = masked.max(dim=-1).values
            return torch.where(torch.isfinite(pooled), pooled, torch.zeros_like(pooled))

        masked = scores.masked_fill(padding_mask, 0.0)
        denom = (~padding_mask).sum(dim=-1).clamp_min(1).to(masked.dtype)
        return masked.sum(dim=-1) / denom


class RealData(nn.Module):
    """
    Converts token IDs into one-hot distributions.
    Input tokens: [batch, time]
    Output: one-hot [batch, time, num_classes], padding mask [batch, time]
    """

    def __init__(self, num_classes: int, pad_idx: int):
        super().__init__()
        self.num_classes = num_classes
        self.pad_idx = pad_idx

    def forward(
        self, tokens: Optional[torch.Tensor]
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if tokens is None:
            return None, None

        padding_mask = tokens.eq(self.pad_idx)
        safe_tokens = tokens.clone().long()
        safe_tokens[padding_mask] = 0

        one_hot = F.one_hot(safe_tokens, num_classes=self.num_classes).float()
        one_hot[padding_mask] = 0.0
        return one_hot, padding_mask
