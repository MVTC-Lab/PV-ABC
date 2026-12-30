"""Fit the height selector, peak profile and local ridge corrections."""

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from dataset.station import valid
from . import kernels as K, peak as B
from .distributions import GRID


def reg(n=40, leaf=36, seed=2021, features=0.75, depth=16):
    return ExtraTreesRegressor(
        n_estimators=n,
        min_samples_leaf=leaf,
        random_state=seed,
        n_jobs=1,
        max_features=features,
        max_depth=depth,
    )


def bx(d, s, h):
    ix = s[:, None] + np.arange(h)
    lag = s[:, None] - np.arange(1, 97)
    a = d["a"]
    day = a[ix] > 10
    ref = d["sky"][ix]
    yday = d["p"][ix - 96]
    prev = np.where(day, yday, 0).max(1)
    peak = np.where(day, ref, 0).max(1)
    v = d["obs"][lag, :9]
    features = [
        a[s - 1],
        a[s],
        a[s + h - 1],
        day.sum(1),
        a[ix].max(1),
        peak,
        prev,
        s % 96,
        np.sin(s * 2 * np.pi / 35040),
        np.cos(s * 2 * np.pi / 35040),
        v[:, 0],
        v[:, 0] - v[:, 4],
        np.where(day, yday, 0).mean(1),
        np.where(day, yday, 0).argmax(1),
        np.where(day, ref, 0).argmax(1),
    ]
    for l in [4, 16, 48, 96]:
        features.extend([v[:, :l].mean(1), v[:, :l, :3].std(1), v[:, :l, :2].max(1)])
    X = np.column_stack(features)
    assert np.isfinite(X).all()
    return X, prev, day, ix


def train_peak(d, h):
    # Later training forecasts teach when yesterday beats a tree fitted to the earlier months.
    TRAIN = d["train"]
    split = (3 * TRAIN // (4 * 96)) * 96

    def data(lo, hi):
        s = valid(d["ok"], lo, hi, h)
        X, prev, day, ix = bx(d, s, h)
        live = day.any(1)
        y = np.where(day, d["p"][ix], 0)[live]
        day = day[live]
        top = y.max(1)
        target = np.column_stack(
            [
                top / d["cap"],
                K.span(y, day) / 8,
                np.eye(h)[K.location(y, day)],
                y / d["cap"],
                y >= d["q90"],
            ]
        )
        return X[live], prev[live], target

    a, _, y = data(0, split)
    if len(a) == 0:
        raise ValueError("No daytime training windows")
    b, prev, v = data(split, TRAIN)
    if len(b) == 0:
        raise ValueError(
            "No complete daylight windows in the selector training interval."
        )
    tree = reg(48, 30, 2021, 0.55).fit(a, y[:, 0])
    test = tree.predict(b) * d["cap"]
    real = v[:, 0] * d["cap"]
    gate = reg(40, 110, 2022, 0.6).fit(
        np.column_stack([b, test]), (abs(prev - real) < abs(test - real)).astype(float)
    )
    # Refit unconditional experts with all available training windows.
    a, _, y = data(0, TRAIN)
    peak = reg(56, 32, 2021, 0.55).fit(a, y[:, 0])
    shape = reg(44, 48, 2023, 0.4, 15).fit(a, y)
    return peak, shape, gate


def auxdata(d, s, h, bank, trees):
    X, prev, day, ix = bx(d, s, h)
    peak, shape, gate = trees
    tree = peak.predict(X) * d["cap"] * day.any(1)
    weight = gate.predict(np.column_stack([X, tree]))
    values = shape.predict(X)
    w = values[:, 3 : 3 + h] * day
    w = w / (w.sum(1, keepdims=True) + 1.0e-15)
    profile = values[:, 3 + h : 3 + 2 * h] * d["cap"] * day
    rel = profile / np.maximum(1e-6, profile.max(1, keepdims=True))
    prob = values[:, 3 + 2 * h :].clip(0, 1) * day
    ids = np.searchsorted(bank["start"], s)
    np.testing.assert_array_equal(bank["start"][ids], s)
    clear = d["sky"][ix]
    direct = bank["direct"][ids, :h] * clear
    mean = (bank["mass"][ids, :h] @ GRID) * clear
    return dict(
        start=s,
        angle=d["a"][ix],
        sigma=float(d["sd"]),
        q90=d["q90"],
        cap=float(d["cap"]),
        tree=tree,
        prev=prev,
        weight=weight,
        shape=rel,
        ordinary=profile,
        prob=prob,
        w=w,
        risk=prob.max(1),
        direct=mean,
        peak=values[:, 0] * d["cap"],
        point=direct,
        clear=clear,
        width=values[:, 1:3] * 8,
    )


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
