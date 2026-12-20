import torch


def temporal_pool(x, lengths, bins=8):
    """Batched adaptive average pooling over each unpadded clip."""
    edges = lengths[:, None] * torch.arange(bins + 1, device=x.device)
    start = edges[:, :-1] // bins
    end = (edges[:, 1:] + bins - 1) // bins
    prefix = torch.cat([torch.zeros_like(x[:, :1]), x.cumsum(dim=1)], dim=1)
    batch = torch.arange(len(x), device=x.device)[:, None]
    return (prefix[batch, end] - prefix[batch, start]) / (end - start).unsqueeze(-1)
