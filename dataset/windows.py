"""Calendar features and chronological forecast origins."""

import numpy as np
import pandas as pd
from .station import valid


def windows(d, h):
    bounds = [96, d["train"], d["stop"], d["cal"], len(d["p"])]
    return [valid(d["ok"], lo, hi, h) for lo, hi in zip(bounds, bounds[1:])]


def calendar(d):
    times = pd.DatetimeIndex(d["date"])
    return (
        np.column_stack(
            [
                (times.hour * 4 + times.minute / 15) / 95,
                times.weekday / 6,
                (times.day - 1) / 30,
                (times.dayofyear - 1) / 365,
            ]
        ).astype("float32")
        - 0.5
    )


def targets(d, s, h):
    return d["p"][s[:, None] + np.arange(h)]
