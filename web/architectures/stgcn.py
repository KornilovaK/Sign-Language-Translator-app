"""Compact spatial-temporal GCN for the prepared 225-channel Slovo clips."""
import torch
from torch import nn
from architectures.temporal_pool import temporal_pool


def adjacency():
    # Hands 0..20, 21..41; nose, shoulders and elbows 42..46.
    a = torch.zeros(47, 47)
    edges = [(42, 43), (42, 44), (43, 44), (43, 45), (44, 46)]
    for base in (0, 21):
        for finger in (1, 5, 9, 13, 17):
            edges.append((base, base + finger))
            edges.extend((base + j, base + j + 1) for j in range(finger, finger + 3))
        edges.extend((base + j, base + j + 4) for j in (5, 9, 13))
        # Detector slots are not guaranteed anatomical sides. Use weak context
        # edges to both elbows rather than inventing a left/right assignment.
        for elbow in (45, 46):
            a[base, elbow] = a[elbow, base] = 0.25
    for i, j in edges:
        a[i, j] = a[j, i] = 1
    return a


def nodes(x, lengths):
    b, t, _ = x.shape
    hands = x[..., :126].reshape(b, t, 42, 3)
    relative = x[..., 126:210].reshape(b, t, 42, 2)
    pose = x[..., 210:220].reshape(b, t, 5, 2)
    present = x[..., 220:222].repeat_interleave(21, dim=-1)
    anchored = x[..., 222:224].repeat_interleave(21, dim=-1)
    pose_ok = x[..., 224:].expand(-1, -1, 5)
    hand_features = torch.cat((hands, relative * anchored.unsqueeze(-1), anchored.unsqueeze(-1)), -1)
    body_features = torch.cat((x.new_zeros(b,t,5,3), pose, pose_ok.unsqueeze(-1)), -1)
    valid = torch.cat((present, pose_ok), -1) > 0.5
    valid &= torch.arange(t, device=x.device)[None, :, None] < lengths[:, None, None]
    return torch.cat((hand_features, body_features), 2), valid.unsqueeze(-1)


class GraphBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.mix = nn.Linear(width * 2, width)
        self.temporal = nn.Conv2d(width, width, (3, 1), padding=(dilation, 0),
                                  dilation=(dilation, 1))
        self.dropout = nn.Dropout(0.2)

    def forward(self, x, mask, graph, degree, source_weight=None):
        h = self.norm(x).masked_fill(~mask, 0)
        neighbors = torch.matmul(graph, h if source_weight is None else h * source_weight) / degree
        h = self.mix(torch.cat((h, neighbors), -1))
        h = torch.nn.functional.gelu(h).masked_fill(~mask, 0)
        h = self.temporal(h.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        return (x + self.dropout(h)).masked_fill(~mask, 0)


class STGCN(nn.Module):
    def __init__(self, classes):
        super().__init__()
        width = 32
        self.register_buffer("graph", adjacency())
        self.project = nn.Linear(6, width)
        self.identity = nn.Parameter(torch.randn(47, width) * 0.02)
        self.blocks = nn.ModuleList(GraphBlock(width, d) for d in (1, 2, 4, 8, 16, 32))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(8 * 3 * width, 256),
                                  nn.GELU(), nn.Dropout(0.3), nn.Linear(256, classes))

    def forward(self, x, lengths):
        features, mask = nodes(x, lengths)
        h = (self.project(features) + self.identity).masked_fill(~mask, 0)
        degree = torch.matmul(self.graph, mask.float()).clamp_min(1e-6)
        for block in self.blocks:
            h = block(h, mask, self.graph, degree)
        h = self.norm(h).masked_fill(~mask, 0)
        # Keep separate representations of each hand and the torso.
        streams = [part.mean(2) for part in h.split((21, 21, 5), dim=2)]
        return self.head(temporal_pool(torch.cat(streams, -1), lengths))
