"""History-conditioned distributions and their mean-to-median projection intervals."""

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from dataset.station import valid

STEP = 0.05
GRID = np.arange(31) * STEP


def reference(d, full=False):
    # Each index t looks back by 1..21 full calendar days. For h<=96 even
    # the last requested reference can see at most p[s-1].
    clock = d["time"]
    t = np.arange(0 if full else max(d["cal"] - 192, 0), len(clock))
    relative = clock[t, None] - 96 * np.arange(1, 22)
    idx = np.searchsorted(clock, relative)
    valid = (clock[idx] == relative) & (d["a"][idx] > 0) & np.isfinite(d["p"][idx])
    values = np.where(valid, d["p"][idx], -np.inf)
    n = valid.sum(1)
    q = np.sort(values, axis=1)[
        np.arange(len(t)), np.maximum(0, np.ceil(n * 0.9).astype(int) - 1)
    ]
    alpha = 0.75 * np.minimum(n / 14, 1)
    ref = d["sky"].copy()
    ref[t] = (1 - alpha) * ref[t] + alpha * np.maximum(q, 0)
    return np.maximum(ref, 0.25 * d["sd"])


def context(d, s):
    # Only the 96 intervals strictly preceding each origin.
    idx = s[:, None] - np.arange(1, 97)
    assert (d["time"][idx] == d["time"][s, None] - np.arange(1, 97)).all()
    power = d["p"][idx]
    assert np.isfinite(power).all()
    rel = (power / d["ref"][idx]).clip(0, 1.6)
    light = d["r"][idx].clip(0, 1.6)
    live = d["a"][idx] > 10
    now = live[:, 0]
    r = np.where(now, rel[:, 0], 0.5)
    g = np.where(now & np.isfinite(light[:, 0]), light[:, 0], r)
    hold = np.logical_and.accumulate(live, axis=1)
    duration = np.logical_and.accumulate(
        hold & ((rel > 0.6) == (r[:, None] > 0.6)), axis=1
    ).sum(1)
    ctx = [r, g, now, duration, r - g]
    for horizon in (4, 16, 96):
        m = live[:, :horizon]
        p = rel[:, :horizon]
        n = m.sum(1)
        avg = np.where(m, p, 0).sum(1) / np.maximum(n, 1)
        std = np.sqrt(np.where(m, (p - avg[:, None]) ** 2, 0).sum(1) / np.maximum(n, 1))
        ctx.extend([np.where(n, avg, 0.5), std])
        if horizon == 4:
            ctx.extend(
                [np.where((n == 4), r - avg, 0), np.where(n == 4, r - rel[:, 1], 0)]
            )
    return np.column_stack(ctx)


def features(d, s, ctx, i, j):
    prev = s[i] - 1
    t = s[i] + j
    ref = d["ref"][t]
    assert (d["time"][t] - d["time"][s[i]] == j).all()
    assert (d["time"][t] - 96 < d["time"][s[i]]).all()
    assert (d["time"][t] - d["time"][t - 96] == 96).all()
    a = d["a"]
    x = np.column_stack(
        [
            ctx[i],
            np.log1p(j),
            j / 96,
            a[prev] / 90,
            a[t] / 90,
            (a[t] - a[t - 1]),
            (a[t] - a[prev]) / 90,
            ref / d["q90"],
            ref / d["ref"][prev],
            d["p"][prev] / d["q90"],
            d["p"][t - 96] / ref,
            ref / d["sky"][t],
            (d["p"][prev] - d["p"][prev - 1]) / d["sd"],
            np.nan_to_num(d["r"][t - 96], nan=0.5).clip(0, 1.6),
        ]
    )
    assert np.isfinite(x).all()
    return x.astype(np.float32)


def fit(d, site):
    n = d["train"]
    a = {k: d[k][:n] for k in ("time", "p", "a", "sky", "r")} | dict(
        sd=d["sd"], q90=d["q90"], cal=n
    )
    a["ref"] = reference(a, True)
    s = np.arange(28 * 96, n - 95)
    bad = np.r_[0, (~np.isfinite(a["p"])).cumsum()]
    ok = (bad[s + 96] == bad[s - 96]) & (a["time"][s + 95] - a["time"][s - 96] == 191)
    s = s[ok]
    k = s[:, None] + np.arange(96)
    valid = (a["a"][k] > 10) & np.isfinite(a["r"][k])
    i, j = np.nonzero(valid)
    if not len(i):
        raise ValueError(
            "No complete daylight training windows after the 28-day warm-up."
        )
    if len(i) > 80000:
        ids = np.sort(np.random.default_rng(2021).choice(len(i), 80000, replace=False))
        i, j = i[ids], j[ids]
    x = features(a, s, context(a, s), i, j)
    t = s[i] + j
    assert t.max() < n
    z = (a["p"][t] / a["ref"][t]).clip(0, 1.6)
    weak = a["r"][t] < 0.4
    r = a["r"][t].clip(0, 1.6)
    y = np.column_stack([weak, z * weak, z * ~weak, r * weak, r * ~weak])
    model = ExtraTreesRegressor(
        n_estimators=48,
        max_depth=13,
        max_features=0.75,
        min_samples_leaf=32,
        random_state=2021,
        n_jobs=1,
    )
    model.fit(x, y)
    model.n_jobs = 1
    return model, dict(
        site=site,
        n=len(x),
        unique=len(np.unique(t)),
        train=n,
        last_target=t.max(),
        dim=x.shape[1],
    )


def encode(d, env, obs, s, h=96):
    """History is closed at s-1. The only lookahead is deterministic solar geometry."""
    assert s.min() >= 96 and s.max() <= len(obs) and h <= 96
    a = d["elevation"]
    dt = d["date"]
    idx = s[:, None] + np.arange(h)
    r, j = np.nonzero(a[idx] > 10)
    v = idx[r, j]
    hist = s[:, None] - np.arange(1, 97)
    active = a[hist] > 10
    prev = obs[s - 1]
    day = active[:, 0]
    stats = [
        prev,
        day,
        a[s - 1],
        a[s - 1] - a[s - 2],
        obs[s - 1, :4] - obs[s - 2, :4],
        obs[s - 1, 4:8] - obs[s - 5, 4:8],
    ]
    for width in [4, 16, 48, 96]:
        block = hist[:, :width]
        live = active[:, :width]
        count = live.sum(1)
        n = count.clip(min=1)
        a1 = obs[block, :6]
        mu = (a1 * live[:, :, None]).sum(1) / n[:, None]
        sigma = np.sqrt(
            np.maximum(
                0,
                (a1[:, :, :3] ** 2 * live[:, :, None]).sum(1) / n[:, None]
                - mu[:, :3] ** 2,
            )
        )
        stats.extend(
            [
                count,
                mu,
                sigma,
                obs[s - 1, 6:10] - obs[s - width, 6:10],
                (live & (a1[:, :, 1] < 0.4)).sum(1) / n,
                (live & (a1[:, :, 0] > 0.80)).sum(1) / n,
            ]
        )
    last = np.where(active.any(1), active.argmax(1), 95)
    now = obs[s - last - 1, :6]
    stats.extend([last, now])
    context = np.column_stack(stats)
    k = v - 96
    assert (k < s[r]).all()
    yday = obs[k, :6]
    same = dt[s[r] - 1].astype("datetime64[D]") == dt[v].astype("datetime64[D]")
    rel = env[v] / np.maximum(env[s[r] - 1], 0.05)
    weather = np.column_stack(
        [
            j + 1,
            a[v],
            a[v] - a[v - 1],
            env[v],
            same,
            rel,
            yday,
            obs[s[r] - 1, 6:10] - obs[k, 6:10],
        ]
    )
    X = np.column_stack([context[r], weather]).astype("float32")
    assert np.isfinite(X).all()
    return X, r, j


def distribution(models, X):
    p, direct = [m.predict(X) for m in models]
    # Ordinal labels share all splits. Nonnegative averaging preserves monotonicity.
    assert np.diff(p, axis=1).max() < 1e-8
    pmf = -np.diff(np.column_stack([np.ones(len(X)), p, np.zeros(len(X))]), axis=1)
    pmf = pmf.clip(0)
    pmf /= pmf.sum(1, keepdims=True)
    return pmf, direct


def bounds(mu, med, other=None):
    low, high = np.minimum(mu, med), np.maximum(mu, med)
    if other is not None:
        low, high = np.minimum(low, other), np.maximum(high, other)
    return low, high


def interval(mass, terms):
    # terms[k] = E[power * I{state=k}|history]; only divide for the
    # majority state unless there is a tie. Avoid rare-state singularities.
    assert (mass >= -1e-12).all() and (mass <= 1 + 1e-12).all()
    mass = np.clip(mass, 0, 1)
    pick = mass >= 0.5
    mx = np.maximum(mass, 1.0 - mass)
    med = np.where(pick, terms[:, 0], terms[:, 1]) / mx
    other = np.where(mass == 0.5, 2.0 * terms[:, 1], med)
    return bounds(terms.sum(1), med, other)


def ordinal(pr, sky, i, j, details=False):
    mu = np.empty(len(i))
    lo = mu.copy()
    hi = mu.copy()
    for a in range(0, len(i), 20000):
        z = slice(a, a + 20000)
        q = pr[i[z], j[z]].astype(float)
        q /= q.sum(1, keepdims=True)
        scale = sky[i[z], j[z]] * 0.05
        mu[z] = scale * (q @ np.arange(31))
        cum = q.cumsum(1)
        lo[z] = scale * (cum >= 0.5).argmax(1)
        hi[z] = scale * (cum > 0.5).argmax(1)
    a, b = bounds(mu, lo, hi)
    return (a, b, mu) if details else (a, b)


def train_distributions(d):
    """Fit the two-state tree and the ordinal and point models on historical rows only."""
    n = d["train"]
    state, _ = fit(d, d["st"])
    rng = np.random.default_rng(2021)
    s = valid(d["ok"], 96, n, 96)
    s = np.sort(rng.choice(s, min(3400, len(s)), replace=False))
    X, i, j = encode(d, d["sky"] / d["cap"], d["obs"][:n], s)
    t = s[i] + j
    use = (rng.random(len(j)) < 0.28 + 0.55 * np.exp(-j / 12)) & np.isfinite(d["r"][t])
    X, t = X[use], t[use]
    if len(t) == 0 or max(t) >= n:
        raise ValueError("Invalid distribution training support")
    y = d["p"][t] / d["sky"][t]
    sample = d["sky"][t] / d["sky"][t].mean()
    labels = np.clip((y[:, None] - GRID[:-1]) / STEP, 0, 1)
    trees = [
        ExtraTreesRegressor(
            n_estimators=60,
            max_depth=20,
            max_features=20,
            min_samples_leaf=36,
            n_jobs=1,
            random_state=2021,
        ).fit(X, target, sample_weight=sample)
        for target in (labels, y)
    ]
    return state, trees


def guides(d, s, h, fits):
    """Issue experts from a strict 96-step history and known geometry."""
    state, trees = fits
    X, i, j = encode(d, d["sky"] / d["cap"], d["obs"][: s[-1]], s, h)
    bank = {"start": s, "mass": np.zeros((len(s), h, len(GRID)), np.float32)}
    bank["mass"][:, :, 0] = 1
    for key in ["direct", "l1", "u1", "l2", "u2"]:
        bank[key] = np.zeros((len(s), h))
    if len(i):
        prob, point = distribution(trees, X)
        bank["mass"][i, j] = prob
        bank["direct"][i, j] = point
        out = state.predict(features(d, s, context(d, s), i, j))
        bank["l1"][i, j], bank["u1"][i, j] = interval(
            out[:, 0], out[:, 1:3] * d["ref"][s[i] + j, None]
        )
        sky = d["sky"][s[:, None] + np.arange(h)]
        bank["l2"][i, j], bank["u2"][i, j] = ordinal(bank["mass"], sky, i, j)
    return bank
