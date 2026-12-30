"""Single-origin NumPy inference. No fitting, station data access, or future measurements."""

import numpy as np


def revise(
    ab,
    mean,
    previous,
    last_two,
    sky,
    elevation,
    clock,
    coefficients,
    *,
    return_overlap=False
):
    """Use two consecutive origins, only their *unrevised* double-distribution means.
    ab, mean are current full forecasts. Pass previous=None at cold start or a skipped
    issue, otherwise pass at least its first five steps. last_two=[P(s-2),P(s-1)].
    sky, elevation and clock are known geometry and absolute quarter-hour indices for
    s-2 through the last target inclusive. Choose the coefficients for the variant
    and site from parameters.csv. For Scale use False, for Carry use True.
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
        if return_overlap:
            left += used * q
        out[j] = min(
            np.nextafter(threshold, 0.0),
            max(0.0, mean[j] + strength * direction * left),
        )
    return out
