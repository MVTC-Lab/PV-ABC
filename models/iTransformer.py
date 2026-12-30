"""Inverted attention over the historical power and calendar variables."""

import torch
from torch import nn
from .PatchTST import normalize, encoder


class Model(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(96, 256), nn.Dropout(0.2))
        self.layers = encoder(256, 8, 3, 512)
        self.head = nn.Linear(256, h)

    def forward(self, x, marks):
        x, mu, sd = normalize(x)
        tokens = torch.cat([x[:, None], marks.transpose(1, 2)], 1)
        return self.head(self.layers(self.embed(tokens))[:, 0]) * sd + mu
