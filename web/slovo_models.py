"""Classifiers for padded (batch, time, features) clips."""
import torch
from torch import nn

from full_slovo_features import N_INPUT
from train_full_slovo import Net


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


def temporal_pool(x, lengths, bins=8):
    """Batched adaptive average pooling over each unpadded clip."""
    edges = lengths[:, None] * torch.arange(bins + 1, device=x.device)
    start = edges[:, :-1] // bins
    end = (edges[:, 1:] + bins - 1) // bins
    prefix = torch.cat([torch.zeros_like(x[:, :1]), x.cumsum(dim=1)], dim=1)
    batch = torch.arange(len(x), device=x.device)[:, None]
    return (prefix[batch, end] - prefix[batch, start]) / (end - start).unsqueeze(-1)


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

    def forward(self, x, lengths):
        mask = (torch.arange(x.shape[1], device=x.device)[None, :] < lengths[:, None]).unsqueeze(-1)
        x = self.input(x).masked_fill(~mask, 0)
        for block in self.blocks:
            x = block(x, mask)
        return self.head(temporal_pool(self.norm(x).masked_fill(~mask, 0), lengths))


MODELS = {"cnn": Net, "tcn": TCN}
