"""Generate a deterministic, fictional 1 MW plant for testing the training workflow."""

from pathlib import Path
import numpy as np
import pandas as pd
from .station import solar_elevation


def generate(path, days=60):
    dates = pd.date_range("2023-03-01", periods=days * 96, freq="15min")
    angle = solar_elevation(dates, 35.0, 105.0, 8.0)
    rng = np.random.default_rng(2021)
    cloud = np.zeros(len(dates))
    for i in range(1, len(dates)):
        cloud[i] = np.clip(0.91 * cloud[i - 1] + 0.14 * rng.normal() + 0.033, 0, 0.95)
    light = np.maximum(0, np.sin(np.radians(angle)))
    irr = 1100 * light * (1 - 0.85 * cloud)
    power = np.clip(
        (irr / 1000) ** 1.07 * (0.93 + 0.025 * rng.normal(size=len(irr))), 0, 1
    )
    pd.DataFrame(dict(date=dates, power=power, irradiance=irr, elevation=angle)).to_csv(
        Path(path), index=False, float_format="%.7f"
    )
