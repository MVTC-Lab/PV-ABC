"""Solar elevation calibration of PV power forecasts, version 1.0.0.

Inputs are 2D (issue times, forecast steps). Power must be in a single
physical unit and elevations in degrees. Fit only on fully observed forecasts.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

__version__ = "1.0.0"


def _inputs(pred, angle):
    p = np.asarray(pred, dtype=float)
    a = np.asarray(angle, dtype=float)
    if p.ndim != 2 or p.shape != a.shape or not p.size:
        raise ValueError(
            "Use two aligned nonempty (issue times, forecast steps) arrays."
        )
    if not np.isfinite(p).all() or not np.isfinite(a).all() or np.any(np.abs(a) > 90):
        raise ValueError(
            "Use finite power and solar elevation in degrees in [-90, 90]."
        )
    u = np.maximum(0.0, np.sin(np.deg2rad(a)))
    w = np.clip(u / np.sin(np.deg2rad(10.0)), 0.0, 1.0)
    return w * np.maximum(0.0, p), u, w


@dataclass(frozen=True)
class AngleCorrection:
    """Fit on the reference model and reuse at this site and forecast horizon."""

    horizon: int
    intercept: float
    slope: float
    origin_slope: float

    @classmethod
    def fit(cls, pred, angle, observed):
        q, u, w = _inputs(pred, angle)
        y = np.asarray(observed, dtype=float)
        if y.shape != q.shape or not np.isfinite(y).all():
            raise ValueError("Supply finite, aligned historical observations.")
        valid = w > 0
        if not valid.any():
            raise ValueError("Calibration requires daylight observations.")
        residual = (y - q)[valid]
        design = np.column_stack((w[valid], (w * u)[valid]))
        a, b = np.linalg.lstsq(design, residual, rcond=None)[0]
        x = design[:, 1]
        c = (x * residual).sum() / (x * x).sum()
        return cls(q.shape[1], float(a), float(b), float(c))

    @property
    def switch_deg(self) -> Optional[float]:
        """Intersection of the fitted corrections, if the local branch is used."""
        if self.intercept < 0 and self.slope > self.origin_slope > 0:
            x = -self.intercept / (self.slope - self.origin_slope)
            if 0 < x <= 1:
                return float(np.degrees(np.arcsin(x)))
        return None

    def predict(self, pred, angle):
        """Apply the fixed piecewise rule without updating any parameters."""
        q, u, w = _inputs(pred, angle)
        if q.shape[1] != self.horizon:
            raise ValueError("Forecast horizon differs from calibration.")
        delta = self.origin_slope * u
        if self.switch_deg is not None:
            delta = np.minimum(delta, self.intercept + self.slope * u)
        return np.maximum(0.0, q + w * delta)
