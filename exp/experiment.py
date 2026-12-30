"""Train or import backbones, calibrate once and evaluate all paired profiles."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
from dataset.station import read_csv
from dataset.windows import windows, targets
from models.calibrator import SiteCalibrator
from utils import forecasts
from utils.metrics import scores


def run(args):
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise ValueError(
            "Choose an empty --out directory to keep earlier experiments intact."
        )
    d = read_csv(
        args.data,
        args.capacity,
        args.latitude,
        args.longitude,
        args.utc_offset,
        args.split,
    )
    out.mkdir(parents=True, exist_ok=True)
    if args.command == "train":
        from exp.train import fit_predict

        source = out / "forecasts"
        source.mkdir()
    else:
        source = Path(args.predictions)
    setup = dict(
        vars(args),
        rows=len(d["p"]),
        train_end=d["train"],
        validation_end=d["stop"],
        test_start=d["cal"],
    )
    (out / "config.json").write_text(json.dumps(setup, indent=2), encoding="utf8")
    reference = {}
    for h in args.horizons:
        _, _, cal, test = windows(d, h)
        for model in args.models:
            path = source / f"{model}_{h}.csv"
            origins = np.r_[cal, test] if model == args.reference else test
            if args.command == "train":
                values = fit_predict(d, model, h, origins, args, out)
                forecasts.save(path, d, origins, values)
            values = forecasts.read(path, d, origins, h)
            if model == args.reference:
                reference[h] = (cal, values[: len(cal)].copy())
    print(f"Fitting one station calibrator on {args.reference}...", flush=True)
    with threadpool_limits(limits=args.threads):
        fitted = SiteCalibrator.fit(d, reference)
        joblib.dump(fitted, out / "calibrator.joblib", compress=1)
        rows = []
        for h in args.horizons:
            _, _, _, s = windows(d, h)
            shared = fitted.prepare(d, s, h)
            for model in args.models:
                raw = forecasts.read(source / f"{model}_{h}.csv", d, s, h)
                profiles = fitted.predict(d, shared, raw)
                y = targets(d, s, h)
                np.savez_compressed(
                    out / f"{model}_{h}.npz", origin=d["date"][s], target=y, **profiles
                )
                for rec in scores(d, y, profiles):
                    rows.append(
                        dict(
                            model=model,
                            reference=args.reference,
                            steps=h,
                            hours=h // 4,
                            windows=len(s),
                            **rec,
                        )
                    )
    df = pd.DataFrame(rows)
    main = df[df.method != "Equal mean"]
    main.to_csv(out / "metrics.csv", index=False)
    df[df.method == "Equal mean"].to_csv(out / "mean_control.csv", index=False)
    print(main.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print(f"Saved {len(main)} rows in {out/'metrics.csv'}")
