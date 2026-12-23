"""Classifiers for padded (batch, time, features) clips."""
import torch
from torch import nn

from preprocessing.full_slovo_features import N_INPUT
from architectures.cnn import Net
from architectures.temporal_pool import temporal_pool
from architectures.stgcn import STGCN


class TemporalBlock(nn.Module):
    """Pre-normalized, non-causal residual block for isolated signs."""

    def __init__(self, width, dilation):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(width),
                nn.GELU(),
                nn.Dropout(0.2),
            ) for _ in range(2)
        ])
        self.convs = nn.ModuleList([
            nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation)
            for _ in range(2)
        ])

    def forward(self, x, mask):
        residual = x
        for layer, conv in zip(self.layers, self.convs):
            # Mask after normalization (learnable bias) before mixing frames.
            z = layer(x).masked_fill(~mask, 0)
            x = conv(z.transpose(1, 2)).transpose(1, 2)
        return (x + residual).masked_fill(~mask, 0)


class TCN(nn.Module):
    """Five blocks cover up to 125 frames before temporal pooling."""

    def __init__(self, classes):
        super().__init__()
        width = 128
        self.input = nn.Linear(N_INPUT, width)
        self.blocks = nn.ModuleList(TemporalBlock(width, d) for d in (1, 2, 4, 8, 16))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(8 * width, 256), nn.GELU(),
            nn.Dropout(0.3), nn.Linear(256, classes),
        )

    def forward(self, x, lengths, return_features=False, return_sequence=False):
        mask = (torch.arange(x.shape[1], device=x.device)[None, :] < lengths[:, None]).unsqueeze(-1)
        x = self.input(x).masked_fill(~mask, 0)
        for block in self.blocks:
            x = block(x, mask)
        encoded = self.norm(x).masked_fill(~mask, 0)
        if return_sequence:
            return encoded
        pooled = temporal_pool(encoded, lengths)
        return pooled if return_features else self.head(pooled)


MODELS = {"cnn": Net, "tcn": TCN, "stgcn": STGCN}
