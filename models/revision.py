"""Dual distribution correction and three-coefficient rolling revision."""

from itertools import combinations
import numpy as np


def parts(d, s, h, ab, bank):
    t = s[:, None] + np.arange(h)
    a = d["a"][t]
    day = a > 10
    limit = 0.9 * np.where(day, ab, 0.0).max(1, keepdims=True)
    allowed = day & (ab < limit)
    upper = np.nextafter(limit, 0.0)
    mean = ab.copy()
    xv = ab[allowed]

    # Both calibrated interval suggestions, including the original half step.
    def half(k):
        p = np.clip(xv, bank["l" + k][allowed], bank["u" + k][allowed])
        return np.clip((xv + p) / 2, 0, np.broadcast_to(upper, ab.shape)[allowed])

    mean[allowed] = (half("1") + half("2")) / 2
    return t, a, allowed, upper, mean


def residual(d, s, t, allowed, mean, sub):
    u = s[1:] - 1
    idx = t[1:, :4]
    cs = np.r_[0, (d["a"] <= 10).cumsum()]
    hit = (
        (s[:-1] == u)[:, None]
        & (cs[idx + 1] == cs[u, None])
        & (d["time"][idx] - d["time"][u, None] == idx - u[:, None])
        & allowed[1:, :4]
    )
    q = (d["p"][u] - mean[:-1, 0]) / d["sky"][u]
    r = q[:, None] * d["sky"][idx]
    if sub:
        r -= mean[1:, :4] - mean[:-1, 1:5]
    return np.where(hit, r, 0.0), hit


def aligned_terms(d, s, t, allowed, curve):
    shift, mask = residual(d, s, t, allowed, curve, False)
    revise = curve[1:, :4] - curve[:-1, 1:5]
    return shift, np.where(mask, revise, 0.0), mask


def evidence(d, s, t, live, m):
    D, R, valid = aligned_terms(d, s, t, live, m)
    overlap = np.clip(R, np.minimum(0, D), np.maximum(0, D))
    u = s[1:] - 1
    v = u - 1
    ok2 = (d["a"][v] > 10) & (d["time"][u] - d["time"][v] == 1) & np.isfinite(d["p"][v])
    unit = d["sky"][t[1:, :4]]
    signed = np.sign(D)
    gaps = []
    for z in (u, v):
        scale = (d["p"][z] / d["sky"][z])[:, None]
        gaps.append(signed * (scale * unit - m[1:, :4]))
    support = np.minimum(*gaps)
    cont = np.divide(
        support, abs(D), where=valid & ok2[:, None] & (D != 0), out=np.zeros_like(D)
    ).clip(0, 1)
    assert np.isfinite(cont).all()
    return D, R, overlap, cont, valid


def simplex(H, g):
    """Exact quadratic on a three-dimensional simplex by enumerating all faces."""
    p = len(g)
    best = np.zeros(p)

    def obj(w):
        return w @ H @ w - 2 * g @ w

    for n in range(1, p + 1):
        for cols in combinations(range(p), n):
            idx = list(cols)
            A = H[np.ix_(idx, idx)]
            x = np.linalg.solve(A, g[idx])
            z = np.linalg.solve(A, np.ones(n))
            for y in (x, x - z * ((x.sum() - 1) / z.sum())):
                if y.min() >= -1e-12 and y.sum() <= 1 + 1e-12:
                    w = np.zeros(p)
                    w[idx] = np.maximum(y, 0)
                    w /= max(1.0, w.sum())
                    if obj(w) < obj(best):
                        best = w
    return best


def design(d, s, t, live, m):
    D, _, O, q, ok = evidence(d, s, t, live, m)
    residual = D - O
    return (
        np.stack(
            [residual, residual * np.arange(3, -1, -1) / 3, residual * q], axis=-1
        ),
        ok,
    )


def fit_gain(d, records):
    """Pool completed reference forecasts over requested horizons. Weight delivery times equally."""
    xs, ys, times = [], [], []
    for s, (t, _, allowed, _, mean) in records:
        X, valid = design(d, s, t, allowed, mean)
        idx = t[1:, :4][valid]
        if len(idx) and (idx.min() < d["stop"] or idx.max() >= d["cal"]):
            raise ValueError("Calibration boundary crossed")
        times.append(idx)
        xs.append(X[valid] / d["sd"])
        ys.append((d["p"][idx] - mean[1:, :4][valid]) / d["sd"])
    ids = np.concatenate(times)
    if not len(ids):
        raise ValueError("No eligible consecutive calibration origins")
    X = np.vstack(xs)
    y = np.concatenate(ys)
    weights = 1 / np.bincount(ids)[ids]
    return simplex(X.T @ (X * weights[:, None]) + np.eye(3), X.T @ (y * weights))


def apply_gain(d, s, part, coef):
    t, _, allowed, upper, mean = part
    X, valid = design(d, s, t, allowed, mean)
    out = mean.copy()
    out[1:, :4] = np.where(
        valid, np.clip(mean[1:, :4] + X @ coef, 0, upper[1:]), mean[1:, :4]
    )
    return out
