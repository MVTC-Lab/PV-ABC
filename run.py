"""PV-ABC command line. Run from the repository root."""

import argparse
import re
import sys
from models.backbones import NAMES


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    commands.add_parser("verify", help="check the paper's derived scores")
    commands.add_parser("replay", help="replay a 96-lead forecast from Figure 1")
    for task, desc in [
        ("train", "train one or more backbones and evaluate PV-ABC"),
        ("evaluate", "calibrate and evaluate supplied forecast CSVs"),
    ]:
        q = commands.add_parser(
            task, help=desc, formatter_class=argparse.ArgumentDefaultsHelpFormatter
        )
        q.add_argument(
            "--data", default="data/example.csv", help="regular 15-minute station CSV"
        )
        q.add_argument(
            "--capacity",
            type=float,
            help="nameplate capacity in the same unit as power",
        )
        q.add_argument("--latitude", type=float)
        q.add_argument("--longitude", type=float)
        q.add_argument(
            "--utc-offset", type=float, help="fixed offset in hours east of UTC"
        )
        q.add_argument(
            "--split",
            nargs=3,
            type=float,
            default=[0.6, 0.7, 0.8],
            help="cumulative fractions for training, validation and calibration",
        )
        q.add_argument(
            "--models",
            nargs="+",
            default=["DLinear"],
            choices=NAMES if task == "train" else None,
        )
        q.add_argument(
            "--reference",
            help="model used for calibration, defaults to the first model",
        )
        q.add_argument(
            "--horizons",
            type=int,
            choices=(16, 48, 96),
            nargs="+",
            default=[16, 48, 96],
        )
        q.add_argument(
            "--out", default=f"runs/{task}", help="new or empty output folder"
        )
        q.add_argument("--threads", type=int, default=2)
        if task == "train":
            q.add_argument("--epochs", type=int, default=1, help="maximum epochs")
            q.add_argument("--batch-size", type=int, default=64)
            q.add_argument("--lr", type=float, default=0.001)
            q.add_argument("--patience", type=int, default=3)
            q.add_argument("--seed", type=int, default=2021)
            q.add_argument("--device", default="cpu", help="cpu or cuda")
        else:
            q.add_argument(
                "--predictions",
                required=True,
                help="directory containing MODEL_H.csv forecast files",
            )
    a = p.parse_args(argv or ["train"])
    if a.command in ("train", "evaluate"):
        if a.capacity is None:
            if a.data != "data/example.csv":
                p.error("Supply --capacity for your own station.")
            a.capacity = 1.0
        if a.reference is None:
            a.reference = a.models[0]
        if a.reference not in a.models:
            p.error("--reference must be one of --models")
        if any(not re.fullmatch(r"[A-Za-z0-9_-]+", x) for x in a.models):
            p.error("Use alphanumeric model IDs, hyphens or underscores")
        if len(set(m.lower() for m in a.models)) != len(a.models) or len(
            set(a.horizons)
        ) != len(a.horizons):
            p.error("Duplicate model or horizon")
        if a.threads < 1 or (
            a.command == "train" and min(a.epochs, a.batch_size, a.lr, a.patience) <= 0
        ):
            p.error("Positive training options required")
    return a


def main():
    args = parse(sys.argv[1:])
    if args.command == "verify":
        import runpy

        runpy.run_module("utils.verify_scores", run_name="__main__")
    elif args.command == "replay":
        from exp.figure_case import main as replay

        replay()
    else:
        from exp.experiment import run

        run(args)


if __name__ == "__main__":
    main()
