"""Channel-independent patch encoder for the portable single-channel experiment."""

import math
import torch
from torch import nn
from torch.nn import functional as F


def normalize(x):
    center = x.mean(1, keepdim=True)
    scale = (x.var(1, unbiased=False, keepdim=True) + 1e-5).sqrt()
    return (x - center) / scale, center, scale


def position(tokens, width):
    phase = torch.arange(tokens)[:, None] * torch.exp(
        -math.log(10000) * torch.arange(0, width, 2) / width
    )
    return torch.stack([phase.sin(), phase.cos()], dim=-1).reshape(tokens, width)


def encoder(width, heads, depth, hidden):
    block = nn.TransformerEncoderLayer(
        width, heads, hidden, 0.2, activation="gelu", batch_first=True
    )
    return nn.TransformerEncoder(
        block, depth, norm=nn.LayerNorm(width), enable_nested_tensor=False
    )


class Model(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.embed = nn.Linear(16, 128, bias=False)
        self.register_buffer("position", position(12, 128))
        self.blocks = encoder(128, 4, 2, 256)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(12 * 128, h), nn.Dropout(0.2))

    def forward(self, x, marks):
        x, mu, sd = normalize(x)
        patches = (
            F.pad(x[:, None], (0, 8), mode="replicate").squeeze(1).unfold(1, 16, 8)
        )
        z = self.blocks(self.embed(patches) + self.position)
        return self.head(z) * sd + mu
