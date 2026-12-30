"""TimesNet with independent per-origin FFT selection and shared 2D convolutions."""

import torch
from torch import nn
from torch.nn import functional as F
from .PatchTST import normalize, position


class Inception(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.convs = nn.ModuleList(
            nn.Conv2d(i, o, k, padding=k // 2) for k in [1, 3, 5]
        )

    def forward(self, x):
        return sum(layer(x) for layer in self.convs) / len(self.convs)


class PeriodBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.conv = nn.Sequential(Inception(d, 2 * d), nn.GELU(), Inception(2 * d, d))
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        batch, length, width = x.shape
        spectrum = torch.fft.rfft(x, dim=1).abs().mean(-1)[:, 1:]
        values, idx = spectrum.topk(3, dim=1)
        periods = length // (idx + 1)
        weights = values.softmax(1)
        result = torch.zeros_like(x)
        # Only group computations. An earlier sample cannot inherit a later sample's period.
        for period in periods.unique().tolist():
            b, k = torch.where(periods == period)
            v = F.pad(x[b], (0, 0, 0, (-length) % period))
            img = v.reshape(len(b), -1, period, width).permute(0, 3, 1, 2)
            z = (
                self.conv(img)
                .permute(0, 2, 3, 1)
                .reshape(len(b), -1, width)[:, :length]
            )
            result = result.index_add(0, b, z * weights[b, k, None, None])
        return self.norm(x + result)


class Model(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.h = h
        self.embed = nn.Linear(5, 16)
        self.register_buffer("pos", position(96, 16))
        self.extend = nn.Linear(96, 96 + h)
        self.blocks = nn.Sequential(PeriodBlock(16), PeriodBlock(16))
        self.out = nn.Linear(16, 1)

    def forward(self, x, marks):
        x, mu, sd = normalize(x)
        z = self.embed(torch.cat([x[..., None], marks], 2)) + self.pos
        z = self.extend(z.transpose(1, 2)).transpose(1, 2)
        return self.out(self.blocks(z)[:, -self.h :]).squeeze(2) * sd + mu
