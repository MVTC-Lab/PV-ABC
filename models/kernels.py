"""Frozen B v2 feature definitions. Only width mode is supported."""

import numpy as np

LEVEL = 0.90


def location(x, day):
    return np.where(day, x, -np.inf).argmax(1)


def add_peak(x, height, day, center, width=2):
    """Move half way to the estimated height around a single estimated center."""
    delta = height - x[np.arange(len(x)), center]
    distance = np.arange(x.shape[1]) - center[:, None]
    kernel = np.exp(-0.5 * (distance / width) ** 2)
    return np.where(day, x + 0.5 * delta[:, None] * kernel, x)


def soft_peak(x, height, day, w, width=2):
    """Average local adjustments across possible peak times."""
    j = np.arange(x.shape[1])
    kernel = np.exp(-0.5 * ((j[:, None] - j[None, :]) / width) ** 2)
    correction = (w * (height[:, None] - x)) @ kernel
    return np.where(day, x + 0.5 * correction, x)


def local_peak(curve, day, height):
    """Restore half the estimated peak gap around the forecast maximum (sigma = 15 min)."""
    field = np.where(day, curve, -np.inf)
    center = np.argmax(field, axis=1)
    current = np.where(day.any(1), field.max(1), 0.0)
    kernel = np.exp(-0.5 * (np.arange(day.shape[1])[None, :] - center[:, None]) ** 2)
    return np.where(day, curve + 0.5 * (height - current)[:, None] * kernel, curve)


def design(z, h, obs):
    """Dimensionless contrasts. All history ends at the last observed interval."""
    s = z["start"]
    assert s.min() >= 96 and s.max() <= len(obs)
    sd = float(z["sigma"])
    day = z["angle"] > 10
    valid = day.any(1)
    b = z["event_crest"] / sd
    r, j = np.nonzero(day)
    c = z["clear"] / sd

    # Normalized residual cues common to both tasks.
    def top(x):
        return np.where(day, x, 0.0).max(1)

    H = top(b)
    C = top(c)
    lag = s[:, None] - np.arange(1, 97)
    p, g, f, n, u, t = (obs[lag, i] for i in range(6))
    current = z["raw"][:, 0] / sd
    prev = p[:, 0] * float(z["cap"]) / sd
    J = z["H"] / sd
    base = np.column_stack(
        [
            np.ones(len(s)),
            H - J,
            H - top(z["raw"] / sd),
            H - top(z["guarded"] / sd),
            H - C,
            H - z["prev"] / sd,
            H - z["tree"] / sd,
            z["risk"] - 0.5,
            top(z["prob"]) - 0.5,
            h / 96 * np.ones(len(s)),
            prev - current,
            np.maximum(0.0, prev - current),
            np.minimum(0.0, prev - current),
        ]
    )
    weather = np.column_stack(
        [
            H - z["peak"] / sd,
            H - top(z["point"] / sd),
            u[:, 0] - 0.5,
            u[:, 0] - u[:, 12],
            u[:, 0] - u[:, -1],
            t[:, 0] - t[:, -1],
            (g[:, :4] - n[:, :4]).mean(1),
            (g - n).mean(1),
            g[:, 0] - 0.3,
            f[:, :4].mean(1) / np.maximum(0.05, g[:, :4].mean(1)) - 0.5,
            n.mean(1) - 0.2,
            t[:, 0] - 0.3,
        ]
    )
    peakX = np.column_stack([base, weather])
    y0 = b[r, j]
    scale = np.minimum(1.0, c[r, j] / np.maximum(C[r], 0.01))
    near = np.exp(-j / 8)
    bx = np.column_stack(
        [
            base[r] * scale[:, None],
            y0 - z["raw"][r, j] / sd,
            y0 - c[r, j],
            y0 - z["guarded"][r, j] / sd,
            y0 - z["direct"][r, j] / sd,
            z["prob"][r, j] - 0.5,
            z["shape"][r, j] - 0.5,
            j / 96,
            (prev[r] - current[r]) * near,
            scale * near,
            z["w"][r, j],
            np.sign(z["angle"][r, j] - z["angle"][r, np.maximum(j - 1, 0)]) * scale,
        ]
    )
    X = np.column_stack(
        [
            bx,
            weather[r] * scale[:, None],
            y0 - z["point"][r, j] / sd,
            (y0 - z["point"][r, j] / sd) * near,
        ]
    )
    return (X, bx.shape[1], r, j), (peakX[valid], base.shape[1], np.nonzero(valid)[0])


def limits(active, center):
    """Distance in lead steps to first interruption, not counting the center."""
    j = np.arange(active.shape[1])
    c = center[:, None]
    prior = np.where((j < c) & ~active, j, -1).max(1)
    after = np.where((j > c) & ~active, j, len(j)).min(1)
    positive = active[np.arange(len(active)), center]
    return np.column_stack([center - prior - 1, after - center - 1]) * positive[:, None]


def span(curve, day, level=LEVEL):
    center = location(curve, day)
    height = curve[np.arange(len(curve)), center]
    on = day & (curve >= level * height[:, None]) & (height[:, None] > 0)
    return limits(on, center)


def geometry(z, obs, method):
    assert method == "width"
    day = z["angle"] > 10
    h = day.shape[1]
    center = location(z["positive"], day)
    room = limits(day, center)
    inner = np.minimum(z["width"], room)
    offset = np.arange(h) - center[:, None]
    side = (offset > 0).astype(int)
    w = np.take_along_axis(inner, side, 1)
    stop = 2.0 * (w + 0.5)
    scale = np.clip((stop - abs(offset)) / (stop - w - 0.5), 0.0, 1.0)
    scale *= abs(offset) <= np.take_along_axis(room, side, 1)
    return inner, offset, w, scale


def shoulder_basis(z, obs, method="width"):
    p = z["positive"]
    day = z["angle"] > 10
    sd = z["sigma"]
    h = p.shape[1]
    center = location(p, day)
    width, offset, w, scale = geometry(z, obs, method)
    d = abs(offset) / (w + 0.5)
    mask = (offset != 0) & (scale > 0) & day
    valid = p[np.arange(len(p)), center] > 0
    mask &= valid[:, None]
    r, j = np.nonzero(mask)
    if not len(r):
        return None, r, j
    height = p[r, center[r]] / sd
    point = p[r, j] / sd
    scale = scale[r, j]
    # Features known at issue time. All power and weather observations precede s.
    (X, _, rr, jj), _ = design(z, h, obs)
    idx = np.searchsorted(rr * h + jj, r * h + j)
    assert np.array_equal(rr[idx] * h + jj[idx], r * h + j)
    F = X[idx]
    lead = z["start"][r] + j
    lag = obs[lead - 96, 0] * z["cap"] / sd
    rel = d[r, j]
    sign = np.sign(offset[r, j])
    gap = height - point
    ref = height * np.power(LEVEL, rel**2)
    score = z["prob"][r, j]
    delta = np.column_stack(
        [
            height - float(z["q90"]) / sd,
            gap,
            rel,
            sign,
            sign * rel,
            point - lag,
            point - z["event_crest"][r, j] / sd,
            point - z["near_soft"][r, j] / sd,
            point - z["raw"][r, j] / sd,
            point - z["point"][r, j] / sd,
            point - ref,
            gap * score,
            gap * sign,
            point - z["clear"][r, j] / sd,
            w[r, j] / 8,
            (width[r, 1] - width[r, 0]) / 8,
        ]
    )
    return np.column_stack([delta, F]) * scale[:, None], r, j
