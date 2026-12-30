# PV-ABC station preparation. See NOTICE.md for provenance.
"""Deterministic solar-position features for known forecast timestamps.

The implementation uses the vectorized NOAA fractional-year approximation.  It
depends only on timestamp, latitude and longitude; no future measured variable
is used.
"""

import numpy as np
import pandas as pd


SOLAR_FEATURE_NAMES = (
    'sin_elevation',
    'cos_elevation',
    'daylight_sin_azimuth',
    'daylight_cos_azimuth',
    'daylight',
)


def _localized_datetime_index(timestamps, timezone):
    """Parse timestamps and return a timezone-aware DatetimeIndex."""
    parsed = pd.DatetimeIndex(pd.to_datetime(timestamps, errors='coerce'))
    if parsed.isna().any():
        bad_count = int(parsed.isna().sum())
        raise ValueError('solar geometry requires valid timestamps; found {} invalid values'.format(
            bad_count))

    timezone_aliases = {
        'UTC+8': 'Asia/Shanghai',
        'UTC+08:00': 'Asia/Shanghai',
        'Beijing': 'Asia/Shanghai',
    }
    timezone = timezone_aliases.get(timezone, timezone)

    if parsed.tz is None:
        if not timezone:
            raise ValueError('timestamp_timezone is required for naive timestamps')
        parsed = parsed.tz_localize(timezone)
    elif timezone:
        parsed = parsed.tz_convert(timezone)
    return parsed


def solar_position(timestamps, latitude, longitude, timezone='Asia/Shanghai'):
    """Return geometric solar elevation and azimuth in degrees.

    Azimuth follows the common convention of degrees clockwise from north:
    north=0, east=90, south=180, west=270.
    """
    latitude = float(latitude)
    longitude = float(longitude)
    if not -90.0 <= latitude <= 90.0:
        raise ValueError('latitude must be in [-90, 90], got {}'.format(latitude))
    if not -180.0 <= longitude <= 180.0:
        raise ValueError('longitude must be in [-180, 180], got {}'.format(longitude))

    local_times = _localized_datetime_index(timestamps, timezone)
    utc_times = local_times.tz_convert('UTC')

    # NOAA's fractional-year approximation is expressed in local standard
    # time.  The UTC index is still used below for the longitude-corrected
    # true-solar-time term, so a timezone boundary cannot shift the sun by 8 h.
    day_of_year = local_times.dayofyear.to_numpy(dtype=np.float64)
    days_in_year = np.where(
        np.asarray(local_times.is_leap_year, dtype=bool), 366.0, 365.0)
    utc_hour = (
        utc_times.hour.to_numpy(dtype=np.float64)
        + utc_times.minute.to_numpy(dtype=np.float64) / 60.0
        + utc_times.second.to_numpy(dtype=np.float64) / 3600.0
        + utc_times.microsecond.to_numpy(dtype=np.float64) / 3.6e9
    )
    local_hour = (
        local_times.hour.to_numpy(dtype=np.float64)
        + local_times.minute.to_numpy(dtype=np.float64) / 60.0
        + local_times.second.to_numpy(dtype=np.float64) / 3600.0
        + local_times.microsecond.to_numpy(dtype=np.float64) / 3.6e9
    )

    fractional_year = 2.0 * np.pi / days_in_year * (
        day_of_year - 1.0 + (local_hour - 12.0) / 24.0
    )
    equation_of_time = 229.18 * (
        0.000075
        + 0.001868 * np.cos(fractional_year)
        - 0.032077 * np.sin(fractional_year)
        - 0.014615 * np.cos(2.0 * fractional_year)
        - 0.040849 * np.sin(2.0 * fractional_year)
    )
    declination = (
        0.006918
        - 0.399912 * np.cos(fractional_year)
        + 0.070257 * np.sin(fractional_year)
        - 0.006758 * np.cos(2.0 * fractional_year)
        + 0.000907 * np.sin(2.0 * fractional_year)
        - 0.002697 * np.cos(3.0 * fractional_year)
        + 0.001480 * np.sin(3.0 * fractional_year)
    )

    utc_minutes = utc_hour * 60.0
    true_solar_minutes = np.mod(
        utc_minutes + equation_of_time + 4.0 * longitude,
        1440.0,
    )
    hour_angle = np.deg2rad(true_solar_minutes / 4.0 - 180.0)
    latitude_rad = np.deg2rad(latitude)

    sin_elevation = (
        np.sin(latitude_rad) * np.sin(declination)
        + np.cos(latitude_rad) * np.cos(declination) * np.cos(hour_angle)
    )
    sin_elevation = np.clip(sin_elevation, -1.0, 1.0)
    elevation_rad = np.arcsin(sin_elevation)

    azimuth_rad = np.arctan2(
        np.sin(hour_angle),
        np.cos(hour_angle) * np.sin(latitude_rad)
        - np.tan(declination) * np.cos(latitude_rad),
    )
    azimuth_deg = np.mod(np.rad2deg(azimuth_rad) + 180.0, 360.0)
    elevation_deg = np.rad2deg(elevation_rad)
    return elevation_deg, azimuth_deg


def solar_geometry_features(timestamps, latitude, longitude,
                            timezone='Asia/Shanghai'):
    """Encode solar elevation/azimuth without angular wrap discontinuities."""
    elevation_deg, azimuth_deg = solar_position(
        timestamps=timestamps,
        latitude=latitude,
        longitude=longitude,
        timezone=timezone,
    )
    elevation_rad = np.deg2rad(elevation_deg)
    azimuth_rad = np.deg2rad(azimuth_deg)
    daylight = (elevation_deg > 0.0).astype(np.float64)

    features = np.stack([
        np.sin(elevation_rad),
        np.cos(elevation_rad),
        daylight * np.sin(azimuth_rad),
        daylight * np.cos(azimuth_rad),
        daylight,
    ], axis=-1)
    return features.astype(np.float32)
