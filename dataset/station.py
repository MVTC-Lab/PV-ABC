"""One fixed-offset, quarter-hour station. All scale and envelope fits end at train."""

import numpy as np
import pandas as pd


def solar_elevation(dates, latitude, longitude, utc_offset):
    """Approximate solar elevation at each recorded timestamp on a fixed local clock."""
    if not (
        -90 <= latitude <= 90 and -180 <= longitude <= 180 and -12 <= utc_offset <= 14
    ):
        raise ValueError("Invalid coordinates or UTC offset")
    stamp = pd.DatetimeIndex(dates)
    hours = np.asarray(stamp.hour + stamp.minute / 60, dtype=float)
    phase = (
        2
        * np.pi
        * (stamp.dayofyear.to_numpy() - 1 + (hours - 12) / 24)
        / np.where(stamp.is_leap_year, 366, 365)
    )
    sin, cos = np.sin, np.cos
    equation = 229.18 * (
        0.000075
        + 0.001868 * cos(phase)
        - 0.032077 * sin(phase)
        - 0.014615 * cos(2 * phase)
        - 0.040849 * sin(2 * phase)
    )
    declination = (
        0.006918
        - 0.399912 * cos(phase)
        + 0.070257 * sin(phase)
        - 0.006758 * cos(2 * phase)
        + 0.000907 * sin(2 * phase)
        - 0.002697 * cos(3 * phase)
        + 0.00148 * sin(3 * phase)
    )
    hour_angle = np.radians(
        hours * 15 + equation / 4 + longitude - utc_offset * 15 - 180
    )
    lat = np.radians(latitude)
    return np.degrees(
        np.arcsin(
            np.clip(
                sin(lat) * sin(declination)
                + cos(lat) * cos(declination) * cos(hour_angle),
                -1,
                1,
            )
        )
    )


def valid(ok, lo, hi, h):
    s = np.arange(max(96, lo), hi - h + 1, dtype=int)
    bad = np.r_[0, (~ok).cumsum()]
    return s[bad[s - 96] == bad[s + h]]


def read_csv(
    path,
    capacity,
    latitude=None,
    longitude=None,
    utc_offset=None,
    split=(0.60, 0.70, 0.80),
):
    frame = pd.read_csv(path).rename(
        columns={"timestamp": "date", "lmd_totalirrad": "irradiance"}
    )
    if (
        not {"date", "irradiance", "power"} <= set(frame.columns)
        or frame.columns.duplicated().any()
    ):
        raise ValueError("Provide one date, power and irradiance column.")
    dates = pd.DatetimeIndex(pd.to_datetime(frame.date, errors="raise"))
    if dates.tz is not None or not dates.is_monotonic_increasing or not dates.is_unique:
        raise ValueError(
            "Use unique, increasing timestamps in fixed local time without timezone suffixes."
        )
    if not np.all(np.diff(dates.to_numpy()) == np.timedelta64(15, "m")):
        raise ValueError(
            "Reindex to a regular 15-minute grid. Mark missing rows with empty measurements."
        )
    p = frame.power.to_numpy(float)
    g = frame.irradiance.to_numpy(float)
    if "elevation" in frame:
        a = frame.elevation.to_numpy(float)
    else:
        if None in (latitude, longitude, utc_offset):
            raise ValueError("Supply elevation or --latitude --longitude --utc-offset")
        a = solar_elevation(dates, latitude, longitude, utc_offset)
    if not (
        len(a)
        and np.isfinite(a).all()
        and np.max(abs(a)) <= 90
        and np.isfinite(capacity)
        and capacity > 0
    ):
        raise ValueError("Invalid elevation or capacity")
    if not 0 < split[0] < split[1] < split[2] < 1:
        raise ValueError(
            "Expected ordered train, validation and calibration boundaries."
        )
    n, stop, cal = [int(len(p) * f) for f in split]
    if n < 32 * 96 or min(stop - n, cal - stop, len(p) - cal) < 2 * 96:
        raise ValueError(
            "Need at least 32 training days and 2 days per remaining partition"
        )
    ok = np.isfinite(p) & np.isfinite(g)
    if "__valid__" in frame:
        ok &= frame["__valid__"].to_numpy() == 1
    p = np.where(ok, p, np.nan)
    g = np.where(ok, g, np.nan)

    def envelope(v):
        q = pd.Series(v[:n]).groupby(np.floor(a[:n] / 2)).quantile(0.95).dropna()
        return np.interp(a, 2 * q.index + 1, q.values)

    if not (ok[:n] & (a[:n] > 10)).any():
        raise ValueError("Training contains no valid daylight")
    sky = np.maximum(0.15 * np.nanquantile(p[:n], 0.99), envelope(p))
    sd = np.nanstd(p[:n])
    q90 = np.nanquantile(p[:n][a[:n] > 10], 0.9)
    if min(sky.min(), sd, q90) <= 0:
        raise ValueError(
            "Need nonconstant daytime power and a positive training envelope"
        )
    irr = np.maximum(50.0, envelope(g))
    rel = (g / irr).clip(0, 2)
    gap = (1 - rel).clip(0, 1) * (a > 10)
    norm = g / 1000
    zeros = np.zeros_like(g)
    obs = np.column_stack(
        [
            (p / sky).clip(0, 2),
            rel,
            gap,
            norm,
            irr / 1000,
            (g - irr) / 1000,
            zeros,
            zeros,
            zeros,
            zeros,
            ~ok,
            zeros,
        ]
    )
    bm = np.column_stack(
        [p / capacity, norm, norm * gap, irr / 1000, zeros + 0.5, zeros + 0.3]
    )
    d = dict(
        st="site",
        time=np.arange(len(p)),
        date=dates.to_numpy(),
        p=p,
        a=a,
        elevation=a,
        ok=ok,
        cap=capacity,
        mu=np.nanmean(p[:n]),
        sd=sd,
        q90=q90,
        sky=sky,
        obs=obs,
        bm=bm,
        r=g / irr,
        train=n,
        stop=stop,
        cal=cal,
    )
    from models.distributions import reference

    d["ref"] = reference(d, full=True)
    for h in (16, 48, 96):
        for lo, hi in ((96, n), (n, stop), (stop, cal), (cal, len(p))):
            if not len(valid(ok, lo, hi, h)):
                raise ValueError(
                    "No complete windows for one partition. Check measurements."
                )
    return d
