"""Per-origin spectral selection and the fused convolution used in the experiments."""
import torch, types
import numpy as np
from torch.nn import functional as F

def by_period(self, x):
    # Same top-k and weights as batch size one. Evaluate the convolutions
    # together only when their reshape periods match.
    B, T, C = x.shape
    f = torch.fft.rfft(x, dim=1).abs().mean(-1)
    f[:, 0] = 0.0
    amp, freq = f.topk(self.k, dim=1)
    ids = (T // freq).cpu().numpy()
    assert ids.min() > 0
    out = x.new_empty(B, self.k, T, C)
    for period in np.unique(ids):
        r, j = np.where(ids == period)
        length = ((T + int(period) - 1) // int(period)) * int(period)
        sample = torch.as_tensor(r, dtype=torch.long, device=x.device)
        cols = torch.as_tensor(j, dtype=torch.long, device=x.device)
        q = F.pad(x.index_select(0, sample), (0, 0, 0, length - T))
        q = self.conv(
            q.reshape(len(r), -1, int(period), C).permute(0, 3, 1, 2).contiguous()
        )
        out[sample, cols] = q.permute(0, 2, 3, 1).reshape(len(r), length, C)[:, :T]
    return x + (out * amp.softmax(1)[:, :, None, None]).sum(1)

def fused(self, x):
    # The six convolutions are linear and averaged before GELU.
    if not self.training and hasattr(self, "pre"):
        w, b = self.pre
    else:
        w = sum(F.pad(m.weight, [5 - i] * 4) for i, m in enumerate(self.kernels)) / 6
        b = sum(m.bias for m in self.kernels) / 6
        if not self.training and torch.is_inference_mode_enabled():
            self.pre = w, b
    i = min(x.shape[2] - 1, 5)
    j = min(x.shape[3] - 1, 5)
    return F.conv2d(
        x.contiguous(memory_format=torch.channels_last),
        w[:, :, 5 - i : 6 + i, 5 - j : 6 + j].contiguous(
            memory_format=torch.channels_last
        ),
        b,
        padding=(i, j),
    )

def fast(net, train):
    for block in net.model:
        if not train:
            block.forward = types.MethodType(by_period, block)
        for sub in [block.conv[0], block.conv[2]]:
            sub.forward = types.MethodType(fused, sub)
