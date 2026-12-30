"""PV-ABC inference using previously fitted expert outputs and site coefficients."""

import numpy as np


def solar_adjustment(raw, angle, fit):
    """Taper raw power and the site-specific bias near sunrise and sunset."""
    intercept, slope, origin = fit
    u = np.maximum(0.0, np.sin(np.deg2rad(angle)))
    w = np.clip(u / np.sin(np.deg2rad(10.0)), 0.0, 1.0)
    bias = origin * u
    if intercept < 0 and slope > origin > 0 and 0 < -intercept / (slope - origin) <= 1:
        bias = np.minimum(bias, intercept + slope * u)
    return np.maximum(0.0, w * (np.maximum(raw, 0.0) + bias))


def reconstruct(a, z):
    """Reconstruct the daytime peak and shoulders using the supplied auxiliary predictions."""
    sigma = float(z["sigma"])
    n, H = a.shape
    j = np.arange(H)
    row = np.arange(n)
    live = z["angle"] > 10

    def top(x):
        return np.where(live, x, 0.0).max(axis=1)

    def loc(x):
        return np.where(live, x, -np.inf).argmax(axis=1)

    def daylight(x):
        return np.where(live, x, a)

    def kernel(k):
        return np.exp(-0.5 * (j[None, :] - k[:, None]) ** 2)

    # Height reference and two timing alternatives
    lam = z["weight"]
    P = (1 - lam) * z["tree"] + lam * z["prev"]
    r = z["shape"] / np.maximum(z["shape"].max(1, keepdims=True), 1e-9)
    w = (
        0.5
        * np.maximum(r, np.where(live, a / np.maximum(top(a)[:, None], 1e-9), 0.0)) ** 2
    )
    f = a + w * (P[:, None] * r - a)
    pi = z["prob"]
    g = daylight(pi * f + (1 - pi) * (a + z["ordinary"]) / 2)
    cen = loc(g)
    near = f + np.exp(-(j + 1) / 4) * (
        daylight(g + 0.5 * (P - top(g))[:, None] * kernel(cen)) - f
    )
    m = (z["w"].cumsum(1) >= 0.5).argmax(1)
    med = daylight(g + 0.5 * (P - g[row, m])[:, None] * kernel(m))
    delta = (P[:, None] - near) * z["w"]
    spread = daylight(
        near + 0.5 * delta @ np.exp(-((j[:, None] - j[None, :]) ** 2) / 8.0)
    )
    e = med + z["risk"][:, None] * (spread - med)
    # Recreate all window features from Table S21.
    E, A, G, C, V, U = [
        x / sigma for x in (e, a, g, z["clear"], z["point"], z["direct"])
    ]
    M = top(E)
    D = z["history_relative"][:, 1] * z["sky"][:, 1] / sigma - A[:, 0]
    base = np.stack(
        [
            np.ones(n),
            M - P / sigma,
            M - top(A),
            M - top(G),
            M - top(C),
            M - z["prev"] / sigma,
            M - z["tree"] / sigma,
            z["risk"] - 0.5,
            top(pi) - 0.5,
            np.full(n, H / 96),
            D,
            D.clip(min=0),
            D.clip(max=0),
        ],
        1,
    )
    other = np.column_stack([M - z["peak"] / sigma, M - top(V), z["weather_features"]])
    h = np.column_stack([base, other])
    i, k = np.nonzero(live)
    gain = (C[i, k] / np.maximum(0.01, top(C)[i])).clip(max=1)
    decay = np.exp(-k / 8)
    sign = np.sign(z["angle"][i, k] - z["angle"][i, (k - 1).clip(min=0)])
    point = np.column_stack(
        [
            base[i] * gain[:, None],
            E[i, k] - A[i, k],
            E[i, k] - C[i, k],
            E[i, k] - G[i, k],
            E[i, k] - U[i, k],
            pi[i, k] - 0.5,
            z["shape"][i, k] - 0.5,
            k / 96,
            D[i] * decay,
            gain * decay,
            z["w"][i, k],
            sign * gain,
            other[i] * gain[:, None],
            E[i, k] - V[i, k],
            (E[i, k] - V[i, k]) * decay,
        ]
    )
    assert point.shape[1] == 38 and h.shape[1] == 25
    joint = np.column_stack([point, h[i] * kernel(loc(E))[i, k, None]])
    pair = np.maximum(0.0, e[i, k, None] + sigma * (joint @ z["joint"]))
    x = e.copy()
    x[i, k] = pair[:, 1] + pi[i, k] * (pair[:, 0] - pair[:, 1])
    Z = x + live * kernel(loc(x)) * np.maximum(0.0, top(e) - top(x))[:, None]
    # Independent count of available daylight on each side.
    center = loc(Z)
    mag = top(Z)
    taper = np.zeros_like(a)
    wids = np.zeros((n, 2))
    for u in row:
        if not live[u].any():
            continue
        l = center[u]
        taper[u, l] = 1.0
        for side, direction in enumerate([-1, 1]):
            v = l + direction
            while 0 <= v < H and live[u, v]:
                v += direction
            limit = abs(v - l) - 1
            wids[u, side] = min(max(0, z["width"][u, side]), limit)
            hside = wids[u, side] + 0.5
            length = np.arange(1, limit + 1)
            taper[u, l + direction * length] = np.clip(2 - length / hside, 0, 1)
    ok = (taper[i, k] > 0) & (k != center[i]) & (mag[i] > 0)
    u, v = i[ok], k[ok]
    direction = np.sign(v - center[u])
    width = wids[u, (direction > 0).astype(int)]
    dist = abs(v - center[u]) / (width + 0.5)
    height = mag[u] / sigma
    value = Z[u, v] / sigma
    gap = height - value
    if not np.all(z["lag_mask"][u, v]):
        raise ValueError("Supply lag contrasts for the active shoulder positions.")
    extra = np.column_stack(
        [
            height - float(z["q90"]) / sigma,
            gap,
            dist,
            direction,
            direction * dist,
            value - V[u, v] + z["point_minus_lag"][u, v],
            value - E[u, v],
            value - spread[u, v] / sigma,
            value - A[u, v],
            value - V[u, v],
            value - height * 0.9 ** (dist**2),
            gap * pi[u, v],
            gap * direction,
            value - C[u, v],
            width / 8,
            (wids[u, 1] - wids[u, 0]) / 8,
        ]
    )
    assert extra.shape[1] == 16
    X = np.column_stack([extra, point[ok]]) * taper[u, v, None]

    def solve(key):
        return (Z[u, v] + sigma * (X @ z[key])).clip(0, np.nextafter(mag[u], 0))

    p0 = solve("plain")
    p1 = solve("protect")
    change = np.zeros_like(a)
    change[u, v] = p1 + pi[u, v] * (p0 - p1) - Z[u, v]
    K = np.exp(-0.5 * (j[:, None] - j[None, :]) ** 2)
    diff = (change @ K) / np.maximum(1e-8, taper @ K) * taper
    out = Z.copy()
    out[u, v] = np.clip(Z[u, v] + diff[u, v], 0, np.nextafter(mag[u], 0))
    return out


def revise(
    ab,
    mean,
    previous,
    last_two,
    sky,
    elevation,
    clock,
    coefficients,
):
    """Use two consecutive origins, only their *unrevised* double-distribution means.
    ab, mean are current full forecasts. Pass previous=None at cold start or a skipped
    issue, otherwise pass at least its first five steps. last_two=[P(s-2),P(s-1)].
    sky, elevation and clock are known geometry and absolute quarter-hour indices for
    s-2 through the last target inclusive.
    """
    out = np.asarray(mean, dtype=float).copy()
    if previous is None or not np.isfinite(last_two[1]):
        return out
    if len(previous) < 5 or len(out) < 4 or len(ab) != len(out):
        raise ValueError("forecast length")
    if min(len(sky), len(elevation), len(clock)) < len(out) + 2:
        raise ValueError("geometry grid")
    a, b, c = coefficients
    if min(a, b, c) < 0 or a + b + c > 1 + 1e-10:
        raise ValueError("invalid gain")
    top = max((v for v, e in zip(ab, elevation[2:]) if e > 10), default=0.0)
    threshold = 0.9 * top
    if threshold <= 0 or elevation[1] <= 10:
        return out
    paired = clock[1] == clock[0] + 1 and elevation[0] > 10 and np.isfinite(last_two[0])
    for j in range(4):
        t = j + 2
        if clock[t] != clock[t - 1] + 1 or elevation[t] <= 10:
            break
        if ab[j] >= threshold:
            continue
        raw = (last_two[1] - previous[0]) * sky[t] / sky[1]
        if raw == 0:
            continue
        direction = 1 if raw > 0 else -1
        used = min(abs(raw), max(0.0, direction * (mean[j] - previous[j + 1])))
        q = 0.0
        if paired:
            room = min(
                direction * (last_two[i] * sky[t] / sky[i] - mean[j]) for i in [0, 1]
            )
            q = min(1.0, max(0.0, room / abs(raw)))
        strength = a + b * (1 - j / 3) + c * q
        left = abs(raw) - used
        out[j] = min(
            np.nextafter(threshold, 0.0),
            max(0.0, mean[j] + strength * direction * left),
        )
    return out


def project_off_peak(peak, angle, intervals):
    """Move halfway to each mean-median interval, clip each estimate, then average."""
    day = angle > 10
    limit = 0.9 * max(peak[day], default=0.0)
    if limit <= 0:
        return peak.copy()
    eligible = day & (peak < limit)
    values = []
    for lo, hi in intervals:
        if np.any(lo > hi):
            raise ValueError("Reversed distribution interval")
        candidate = 0.5 * (peak + np.clip(peak, lo, hi))
        values.append(np.clip(candidate, 0, np.nextafter(limit, 0.0)))
    if len(values) != 2:
        raise ValueError("Expected an ordinal and a two-state interval")
    return np.where(eligible, 0.5 * (values[0] + values[1]), peak)


def forecast(inputs):
    """Evaluate one issue. See README for the feature contract and example limitations."""
    x = inputs
    h = len(x["p"])
    if h not in (16, 48, 96) or len(x["angle"]) != h:
        raise ValueError("Expected 16, 48 or 96 quarter-hour leads")
    a = solar_adjustment(x["p"], x["angle"], x["fit"])
    shared = {"joint", "protect", "plain", "prior", "sigma", "q90"}
    z = {key: (x[key] if key in shared else np.asarray(x[key])[None, ...]) for key in x}
    b = reconstruct(a[None, :], z)[0]
    m = project_off_peak(b, x["angle"], [(x["l1"], x["u1"]), (x["l2"], x["u2"])])
    previous = None if x.get("cold_start", False) else x["prior"]
    y = revise(
        b,
        m,
        previous,
        x["history_relative"] * x["sky"][:2],
        x["sky"],
        np.r_[x["past_angle"], x["angle"]],
        x.get("clock", np.arange(h + 2)),
        x["coef"],
    )
    return dict(solar=a, peak=b, mean=m, corrected=y)
