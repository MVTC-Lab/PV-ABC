"""Portable raw-forecast interface. Every origin is its first target timestamp."""

import numpy as np
import pandas as pd


def columns(h):
    return [f"p{i+1}" for i in range(h)]


def save(path, d, origins, values):
    table = pd.DataFrame(values, columns=columns(values.shape[1]))
    table.insert(0, "origin", d["date"][origins])
    table.to_csv(path, index=False)


def read(path, d, origins, h):
    df = pd.read_csv(path)
    if list(df.columns) != ["origin", *columns(h)]:
        raise ValueError(f"Expected origin,p1,...,p{h} in {path}")
    df.index = pd.DatetimeIndex(pd.to_datetime(df.pop("origin"), errors="raise"))
    if not df.index.is_unique or df.index.tz is not None:
        raise ValueError("Duplicate or timezone-aware forecast origin")
    values = df.reindex(d["date"][origins]).to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError(f"Missing forecast origin or non-finite value in {path}")
    return values
