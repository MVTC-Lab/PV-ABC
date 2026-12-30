"""Prepare a local PV file in the portable quarter-hour format. Never fetch data."""

from argparse import ArgumentParser
from datetime import timezone, timedelta
from pathlib import Path
import numpy as np
import pandas as pd
from .station import solar_elevation


def regular(df, step="15min"):
    if not df.index.is_monotonic_increasing or df.index.has_duplicates:
        raise ValueError(
            "Resolve duplicate or unordered measurements before resampling."
        )
    grid = pd.date_range(df.index.min(), df.index.max(), freq=step)
    if not df.index.isin(grid).all():
        raise ValueError(f"Expected timestamps aligned to {step}")
    return df.reindex(grid)


def station(p, g, lat, lon, offset, shift=0):
    clock = pd.DatetimeIndex(p.index)
    el = solar_elevation(clock + pd.Timedelta(minutes=shift), lat, lon, offset)
    return pd.DataFrame(
        dict(date=clock, power=p.to_numpy(), irradiance=g.to_numpy(), elevation=el)
    )


def sat(path, rows=None):
    """Three complete 5-minute records per interval. Solar angle at the middle reading."""
    power = "System.Active_Power.kW"
    irr = "Tracker1.Pyranometer_Gpoa.W/m2"
    df = pd.read_csv(path, usecols=["time", power, irr], nrows=rows)
    df.index = pd.to_datetime(df.pop("time"), utc=True).dt.tz_localize(None)
    df = regular(df, "5min")
    df[power] = df[power].where(df[power] >= 0)
    df[irr] = df[irr].where(df[irr].between(-10, 1600)).clip(lower=0)
    bins = df.resample("15min")
    q = bins.mean().where(bins.count() == 3)
    return station(q[power], q[irr], 46.4758, 11.3302, 0, 5)


def q2(path, rows=None):
    """Estimate array DC power from three voltages and eight string currents."""
    df = pd.read_csv(path, nrows=rows)
    dt = pd.DatetimeIndex(
        pd.to_datetime(df.date.astype(str) + df.time, format="%Y%m%d%H:%M:%S")
    )
    local = dt.tz_localize("Europe/Rome", ambiguous="NaT", nonexistent="NaT")
    df.index = local.tz_convert(timezone(timedelta(hours=1))).tz_localize(None)
    df = regular(df.loc[df.index.notna()])
    power = sum(
        df[f"inv{i}_volt"]
        * sum(df[f"inv{i}_str{j}_curr"] for j in range(1, n + 1))
        / 1000
        for i, n in enumerate((3, 3, 2), 1)
    )
    return station(
        power.where(power.between(0, 15.9 * 1.25)),
        df.irradiance.where(df.irradiance.between(0, 1600)),
        45.64413722052132,
        13.850041741818321,
        1,
    )


def pvod(path, lat, lon, rows=None):
    """Read a PVOD station on the UTC+8 clock, keeping all calendar gaps."""
    df = pd.read_csv(path, nrows=rows)
    df.index = pd.DatetimeIndex(pd.to_datetime(df.pop("date")))
    df = regular(df)
    if "__valid__" in df:
        df = df.where(df["__valid__"] == 1)
    return station(df.power, df.lmd_totalirrad, lat, lon, 8)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("source", choices=["sat", "q2", "pvod"])
    p.add_argument("file")
    p.add_argument("output", type=Path)
    p.add_argument("--latitude", type=float)
    p.add_argument("--longitude", type=float)
    p.add_argument(
        "--rows",
        type=int,
        help="Optional number of source rows from the beginning of the file",
    )
    args = p.parse_args()
    if args.source == "pvod":
        if None in (args.latitude, args.longitude):
            p.error("Pass station --latitude and --longitude")
        result = pvod(args.file, args.latitude, args.longitude, args.rows)
    else:
        result = {"sat": sat, "q2": q2}[args.source](args.file, args.rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False, mode="x")
    print(f"Prepared {len(result)} quarter hours in {args.output}")


if __name__ == "__main__":
    main()
