"""Paired metrics in units of the training standard deviation."""

import numpy as np


def scores(d, y, profiles):
    for label, key in [
        ("Raw", "raw"),
        ("A", "A"),
        ("A+B", "AB"),
        ("A+B+C", "ABC"),
        ("Equal mean", "mean"),
    ]:
        err = (profiles[key] - y) / d["sd"]
        if not np.isfinite(err).all():
            raise ValueError("Invalid prediction or target")
        yield dict(
            method=label, mse=float(np.mean(err**2)), mae=float(np.mean(np.abs(err)))
        )
