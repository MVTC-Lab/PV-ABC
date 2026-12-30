"""Single-channel training and prospective rolling inference."""

from copy import deepcopy
import numpy as np
import torch
from dataset.windows import calendar, windows
from models.backbones import create


def fit_predict(d, name, h, origins, args, out):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    model = create(name, h).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scale = torch.tensor(
        (d["p"] - d["mu"]) / d["sd"], dtype=torch.float32, device=device
    )
    times = torch.tensor(calendar(d), device=device)
    lag = torch.arange(-96, 0, device=device)
    future = torch.arange(h, device=device)
    train, val, _, _ = windows(d, h)
    rng = np.random.default_rng(args.seed)

    def batches(s):
        for i in range(0, len(s), args.batch_size):
            yield torch.as_tensor(s[i : i + args.batch_size], device=device)[:, None]

    def forecast(t):
        ix = t + lag
        return model(scale[ix], times[ix])

    best = float("inf")
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for t in batches(rng.permutation(train)):
            optimizer.zero_grad(set_to_none=True)
            loss = (forecast(t) - scale[t + future]).square().mean()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            score = sum(
                (forecast(t) - scale[t + future]).square().sum().item()
                for t in batches(val)
            ) / (len(val) * h)
        if not np.isfinite(score):
            raise ValueError(f"Nonfinite validation loss for {name}")
        if score < best:
            best, best_epoch, state = score, epoch, deepcopy(model.state_dict())
        elif epoch - best_epoch >= args.patience:
            break
    model.load_state_dict(state)
    print(
        f"{name:13s} H={h:2d}  selected epoch {best_epoch:2d}  validation MSE {best:.5f}",
        flush=True,
    )
    torch.save(
        {
            "state_dict": model.cpu().state_dict(),
            "name": name,
            "h": h,
            "epoch": best_epoch,
            "mu": float(d["mu"]),
            "sd": float(d["sd"]),
        },
        out / f"{name}_{h}.pt",
    )
    model.to(device).eval()
    with torch.no_grad():
        y = torch.cat([forecast(t) for t in batches(origins)]).cpu().numpy()
    return y.astype(float) * d["sd"] + d["mu"]
