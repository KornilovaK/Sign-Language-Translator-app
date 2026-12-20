"""Reconstruction of the original TFLite classifier as a trainable PyTorch model.

Uses dequantized deployment weights. Outputs raw logits for cross-entropy training.
The output label mapping remains unverified and requires original training metadata.
"""
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]

class GestureCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(126, 64, kernel_size=3)
        self.conv2 = nn.Conv1d(64, 64, kernel_size=3)
        self.pool = nn.MaxPool1d(2)
        self.dropout = nn.Dropout(0.5)
        self.dense1 = nn.Linear(512, 100)
        self.dense2 = nn.Linear(100, 16)

    def forward(self, x):
        x = x.transpose(1, 2)
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = self.pool(self.dropout(x))
        # Keras flattens temporal-major [time, channel], not PyTorch's [channel, time].
        x = x.transpose(1, 2).contiguous().flatten(1)
        return self.dense2(torch.relu(self.dense1(x)))

def load_dequantized(path=ROOT / 'models/original_recovered.npz'):
    data = np.load(path, allow_pickle=False)
    model = GestureCNN()
    with torch.no_grad():
        for module, name in [(model.conv1, 'conv1'), (model.conv2, 'conv2')]:
            module.weight.copy_(torch.from_numpy(data[name + '_kernel']).permute(0, 2, 1))
            module.bias.copy_(torch.from_numpy(data[name + '_bias']))
        for module, name in [(model.dense1, 'dense1'), (model.dense2, 'dense2')]:
            module.weight.copy_(torch.from_numpy(data[name + '_kernel']))
            module.bias.copy_(torch.from_numpy(data[name + '_bias']))
    return model
