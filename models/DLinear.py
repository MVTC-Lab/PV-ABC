"""DLinear for a single power channel."""

import torch.nn as nn
from torch.nn import functional as F


def trend(x, width=25):
    pad = width // 2
    return F.avg_pool1d(
        F.pad(x[:, None], (pad, pad), mode="replicate"), width, stride=1
    ).squeeze(1)


class Model(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.low = nn.Linear(96, h)
        self.high = nn.Linear(96, h)
        for layer in (self.low, self.high):
            nn.init.constant_(layer.weight, 1 / 96)
            nn.init.zeros_(layer.bias)

    def forward(self, x, marks):
        low = trend(x)
        return self.low(low) + self.high(x - low)
