"""Endogenous patches with a global token attending to calendar covariates."""

import torch
from torch import nn
from .PatchTST import normalize, position


class Model(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.patch = nn.Linear(8, 256, bias=False)
        self.register_buffer("pos", position(12, 256))
        self.global_token = nn.Parameter(torch.randn(1, 1, 256) * 0.02)
        self.exogenous = nn.Linear(96, 256)
        self.attn = nn.MultiheadAttention(256, 8, 0.2, batch_first=True)
        self.cross = nn.MultiheadAttention(256, 8, 0.2, batch_first=True)
        self.n1, self.n2, self.n3 = [nn.LayerNorm(256) for _ in range(3)]
        self.ff = nn.Sequential(
            nn.Linear(256, 512), nn.GELU(), nn.Dropout(0.2), nn.Linear(512, 256)
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(13 * 256, h))

    def forward(self, x, marks):
        x, mu, sd = normalize(x)
        z = torch.cat(
            [
                self.patch(x.unfold(1, 8, 8)) + self.pos,
                self.global_token.expand(len(x), -1, -1),
            ],
            1,
        )
        z = self.n1(z + self.attn(z, z, z, need_weights=False)[0])
        ex = self.exogenous(marks.transpose(1, 2))
        g = z[:, -1:]
        g = self.n2(g + self.cross(g, ex, ex, need_weights=False)[0])
        z = torch.cat([z[:, :-1], g], 1)
        return self.head(self.n3(z + self.ff(z))) * sd + mu
