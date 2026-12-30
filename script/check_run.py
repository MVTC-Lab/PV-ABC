"""Recompute every metric and check protected regions for a completed local run."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from dataset.station import read_csv
from dataset.windows import windows, targets
from utils.metrics import scores


def check(root):
    cfg = json.loads((root / "config.json").read_text(encoding="utf8"))
    d = read_csv(
        cfg["data"],
        cfg["capacity"],
        cfg["latitude"],
        cfg["longitude"],
        cfg["utc_offset"],
        cfg["split"],
    )
    actual = pd.concat(
        [pd.read_csv(root / f) for f in ("metrics.csv", "mean_control.csv")]
    )
    want = len(cfg["models"]) * len(cfg["horizons"]) * 5
    if len(actual) != want:
        raise AssertionError("Incomplete table")
    for h in cfg["horizons"]:
        s = windows(d, h)[-1]
        day = d["a"][s[:, None] + np.arange(h)] > 10
        for name in cfg["models"]:
            with np.load(root / f"{name}_{h}.npz", allow_pickle=False) as f:
                profiles = dict(f)
            np.testing.assert_array_equal(profiles["origin"], d["date"][s])
            y = targets(d, s, h)
            np.testing.assert_array_equal(profiles["target"], y)
            b, abc, mean = [profiles[k] for k in ("AB", "ABC", "mean")]
            top = np.where(day, b, 0).max(1, keepdims=True)
            keep = (~day) | (b >= 0.9 * top)
            np.testing.assert_array_equal(abc[keep], b[keep])
            np.testing.assert_array_equal(abc[:, 4:], mean[:, 4:])
            np.testing.assert_array_equal(
                (abc >= 0.9 * top) & day, (b >= 0.9 * top) & day
            )
            cold = np.r_[True, np.diff(s) > 1]
            np.testing.assert_array_equal(abc[cold], mean[cold])
            for rec in scores(d, y, profiles):
                match = actual[
                    (actual.model == name)
                    & (actual.steps == h)
                    & (actual.method == rec["method"])
                ]
                np.testing.assert_allclose(
                    match[["mse", "mae"]].to_numpy(),
                    [[rec["mse"], rec["mae"]]],
                    rtol=1e-10,
                    atol=1e-12,
                )
    print(
        f"Checked {want} rows including controls, protected peaks, first-hour limits and resets."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    check(p.parse_args().run)
