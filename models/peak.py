"""Frozen B v2.0.0. Runtime uses one left and one right width, with no outer-boundary model."""

import numpy as np
from .kernels import (
    design,
    location,
    add_peak,
    soft_peak,
    limits,
    local_peak,
    shoulder_basis,
)

VERSION = "2.0.0"


def prediction(st, p, aux, obs, params):
    """Run all p-dependent computations, including the two residual regressions.

    obs contains the six history columns defined in dataset/station.py. start is the first forecast
    target. Aux contains only model-side signals that do not depend on p.
    """
    p = np.asarray(p, dtype=float)
    if p.ndim != 2 or p.shape != aux["angle"].shape or not np.isfinite(p).all():
        raise ValueError(
            "Predictor and solar-angle matrices must be aligned and finite"
        )
    z = dict(aux)
    z["raw"] = p
    h = p.shape[1]
    sd = float(z["sigma"])
    day = z["angle"] > 10.0
    # Reconstruct all prediction-dependent profiles for this input, even for A -> B.
    T, D, b = z["tree"], z["prev"], z["weight"]
    H = (1 - b) * T + b * D
    z["H"] = H
    shape = z["shape"]
    rel = shape / np.maximum(shape.max(1, keepdims=True), 1e-9)
    top = np.where(day, p, 0.0).max(1, keepdims=True)
    ratio = np.where(day, np.maximum(p, 0.0) / np.maximum(top, 1e-9), 0.0)
    blend = 0.5 * np.maximum(ratio, rel) ** 2
    selected = p + blend * (H[:, None] * rel - p)
    background = np.where(day, 0.5 * (p + z["ordinary"]), p)
    prob = z["prob"]
    guarded = np.where(day, prob * selected + (1.0 - prob) * background, p)
    z["guarded"] = guarded
    safe = local_peak(guarded, day, H)
    near = selected + np.exp(-(np.arange(h) + 1) / 4.0) * (safe - selected)
    med = (np.cumsum(z["w"], axis=1) >= 0.5).argmax(1)
    z["near_soft"] = soft_peak(near, H, day, z["w"])
    guarded_at_peak = add_peak(guarded, H, day, med, 1)
    z["event_crest"] = guarded_at_peak + z["risk"][:, None] * (
        z["near_soft"] - guarded_at_peak
    )
    # Predict the pointwise and localized corrections together.
    (X, _, r, j), (P, _, v) = design(z, h, obs)
    base = z["event_crest"]
    center = location(base, day)
    kernel = np.exp(-0.5 * (j - center[r]) ** 2)
    joint = np.column_stack([X, P[np.searchsorted(v, r)] * kernel[:, None]])
    delta = joint @ params[st + "_joint"] * sd
    x = base.copy()
    main = np.maximum(0.0, base[r, j] + delta[:, 0])
    cautious = np.maximum(0.0, base[r, j] + delta[:, 1])
    x[r, j] = cautious + prob[r, j] * (main - cautious)
    center = location(x, day)
    old = np.where(day, base, 0.0).max(1)
    new = np.where(day, x, 0.0).max(1)
    k = np.exp(-0.5 * (np.arange(h) - center[:, None]) ** 2)
    x = x + day * np.maximum(0.0, old - new)[:, None] * k
    z["positive"] = x
    # Only modify the shoulders. Anchor the peak height and its first index.
    X, r, j = shoulder_basis(z, obs)
    if not len(r):
        return x
    peak = np.where(day, x, 0.0).max(1)
    upper = np.nextafter(peak[r], 0.0)
    a = np.clip(x[r, j] + (X @ params[st + "_plain"]) * sd, 0.0, upper)
    b = np.clip(x[r, j] + (X @ params[st + "_protect"]) * sd, 0.0, upper)
    mixture = x.copy()
    mixture[r, j] = b + prob[r, j] * (a - b)
    from .kernels import geometry

    _, dist, _, taper = geometry(z, obs, "width")
    step = np.arange(h)
    G = np.exp(-0.5 * (step[:, None] - step[None, :]) ** 2)
    correction = ((mixture - x) @ G) / np.maximum((day * taper) @ G, 1e-8) * taper
    change = day & (dist != 0) & (taper > 0)
    return np.where(
        change, np.clip(x + correction, 0.0, np.nextafter(peak[:, None], 0.0)), x
    )
