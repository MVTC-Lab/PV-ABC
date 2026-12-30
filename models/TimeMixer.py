"""A compact TimeMixer with bottom-up seasons and top-down trends."""

import torch
from torch import nn
from torch.nn import functional as F
from .PatchTST import normalize
from .DLinear import trend

LENGTHS = (96, 48, 24, 12)


def mapping(a, b):
    return nn.Sequential(nn.Linear(a, b), nn.GELU(), nn.Linear(b, b))


class Mixing(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.down = nn.ModuleList(mapping(a, b) for a, b in zip(LENGTHS, LENGTHS[1:]))
        self.up = nn.ModuleList(mapping(b, a) for a, b in zip(LENGTHS, LENGTHS[1:]))
        self.cross = nn.Sequential(
            nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width)
        )

    def forward(self, xs):
        slow = [trend(x.flatten(0, 1), 9).reshape_as(x) for x in xs]
        fast = [x - low for x, low in zip(xs, slow)]
        for k, down in enumerate(self.down):
            fast[k + 1] = fast[k + 1] + down(fast[k])
        for k in reversed(range(len(self.up))):
            slow[k] = slow[k] + self.up[k](slow[k + 1])
        return [
            x + self.cross((s + t).transpose(1, 2)).transpose(1, 2)
            for x, s, t in zip(xs, fast, slow)
        ]


class Model(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.embed = nn.Conv1d(1, 16, 3, padding=1, padding_mode="circular")
        self.blocks = nn.Sequential(*(Mixing(16) for _ in range(3)))
        self.heads = nn.ModuleList(nn.Linear(length, h) for length in LENGTHS)
        self.out = nn.Linear(16, 1)

    def forward(self, x, marks):
        x, mu, sd = normalize(x)
        stack = [self.embed(F.avg_pool1d(x[:, None], 96 // l)) for l in LENGTHS]
        zs = self.blocks(stack)
        y = sum(
            self.out(head(z).transpose(1, 2)).squeeze(2)
            for z, head in zip(zs, self.heads)
        )
        return y * sd + mu
