"""Original PVOD normal-equation solvers and Italian peak calibration."""
import numpy as np
from . import peak as B,kernels as K

def split_index(d):
    return d['cal']
def solve(global_m, site_m, sel, pars, support):
    weight, pk, local, weather, *extra = pars
    if local == "support":
        local = support
    mat = (1.0 - local) * global_m + local * site_m
    a = mat[0] + (weight - 1.0) * mat[1] + pk * mat[2]
    if extra:
        a = a + weight * mat[extra[0]]
    keep = np.arange(len(a) - 1) if weather else sel
    beta = np.zeros(len(a) - 1)
    reg = 0.08 * (1.0 + 0.75 * (weight - 1.0))
    beta[keep] = np.linalg.solve(
        a[np.ix_(keep, keep)] + reg * np.eye(len(keep)), a[keep, -1]
    )
    return beta



def select(M, st, d, weight, local=True):
    days = (split_index(d) - int(d["train_end"])) / 96.0
    ratio = np.clip(1.0 - 7.0 / days, 0.0, 1.0) if local else 0.0
    mat = M["shared"] * (1 - ratio) + M[st] * ratio
    G = (mat[0] + (weight - 1) * mat[1]) / (1.0 + (weight - 1) * 0.75)
    return np.linalg.solve(G[:-1, :-1] + np.eye(len(G) - 1) * 0.08, G[:-1, -1])



def subset(aux, rows):
    return {k: v[rows] if np.ndim(v) else v for k, v in aux.items()}


def fit_b(d, h, aux, p):
    # Reconstruct the published design up to the two ridge fits. Only matured calibration targets.
    z = dict(aux, raw=p)
    day = z["angle"] > 10
    if not day.any():
        raise ValueError("Calibration requires daytime targets above ten degrees.")
    s = z["start"]
    sd = z["sigma"]
    obs = d["bm"][: s.max()]
    assert s.max() + h <= d["cal"]
    y = d["p"][s[:, None] + np.arange(h)]
    H = z["H"] = (1 - z["weight"]) * z["tree"] + z["weight"] * z["prev"]
    rel = z["shape"] / np.maximum(1e-9, z["shape"].max(1, keepdims=True))
    top = np.where(day, p, 0).max(1, keepdims=True)
    ratio = np.where(day, np.maximum(p, 0) / np.maximum(top, 1e-9), 0)
    sel = p + 0.5 * np.maximum(ratio, rel) ** 2 * (H[:, None] * rel - p)
    prob = z["prob"]
    g = z["guarded"] = np.where(
        day, prob * sel + (1 - prob) * 0.5 * (p + z["ordinary"]), p
    )
    near = sel + np.exp(-(np.arange(h) + 1) / 4) * (K.local_peak(g, day, H) - sel)
    soft = z["near_soft"] = K.soft_peak(near, H, day, z["w"])
    gt = K.add_peak(g, H, day, (z["w"].cumsum(1) >= 0.5).argmax(1), 1)
    base = z["event_crest"] = gt + z["risk"][:, None] * (soft - gt)
    (F, _, r, j), (P, _, live) = K.design(z, h, obs)
    off = j - K.location(base, day)[r]
    X = np.column_stack(
        [F, P[np.searchsorted(live, r)] * np.exp(-0.5 * off**2)[:, None]]
    )
    target = (y[r, j] - base[r, j]) / sd
    v = off == 0
    height = (np.where(day[live], y[live], 0).max(1) - base[r[v], j[v]]) / sd

    def solve(X, y, weights, reg):
        return np.linalg.solve(
            X.T @ (X * weights[:, None]) + np.eye(X.shape[1]) * reg, X.T @ (y * weights)
        )

    vals = []
    for false in [False, True]:
        mask = y[r, j] < z["q90"]
        weights = 1.0 + 5 * mask + 6 * (mask & (base[r, j] >= z["q90"]) & false)
        vals.append(
            solve(
                np.vstack([X, X[v]]),
                np.r_[target, height],
                np.r_[weights, np.full(v.sum(), 8.0)],
                len(X) * 0.08 * 4.75,
            )
        )
    tag = d["st"]
    params = {tag + "_joint": np.column_stack(vals)}
    shift = X @ params[tag + "_joint"] * sd
    main, cautious = np.maximum(0, base[r, j, None] + shift).T
    out = base.copy()
    out[r, j] = cautious + prob[r, j] * (main - cautious)
    gap = np.maximum(0, np.where(day, base, 0).max(1) - np.where(day, out, 0).max(1))
    kernel = np.exp(-0.5 * (np.arange(h) - K.location(out, day)[:, None]) ** 2)
    z["positive"] = out + day * gap[:, None] * kernel
    M, r, j = K.shoulder_basis(z, obs)
    for label, value in [("plain", 1), ("protect", 4)]:
        weights = 1.0 + (value - 1) * (y[r, j] < z["q90"])
        target = (y[r, j] - z["positive"][r, j]) / sd
        params[tag + "_" + label] = solve(
            M, target, weights, max(1, len(M)) * 0.08 * (1 + 0.75 * (value - 1))
        )
    # With the two shoulder updates zeroed, the immutable runtime must match our fit basis.
    disabled = {
        k: (u if k.endswith("_joint") else np.zeros_like(u)) for k, u in params.items()
    }
    ii = np.arange(0, len(p), 41)
    np.testing.assert_allclose(
        B.prediction(tag, p[ii], subset(aux, ii), obs, disabled),
        z["positive"][ii],
        rtol=0,
        atol=2e-9,
    )
    return params
