"""Fit one station on a reference model. Reuse its parameters for recipient forecasts."""

from dataclasses import dataclass
import numpy as np
from .solar import AngleCorrection
from .distributions import guides, train_distributions
from .fit_peak import train_peak, auxdata, fit_b
from .peak import prediction
from .revision import parts, fit_gain, apply_gain


def signals(d, s, h, experts, peaks):
    """Precompute backbone-independent signals in bounded batches."""
    rows = []
    for i in range(0, len(s), 256):
        start = s[i : i + 256]
        bank = guides(d, start, h, experts)
        aux = auxdata(d, start, h, bank, peaks)
        rows.append({**aux, **{k: bank[k] for k in ("l1", "u1", "l2", "u2")}})
    return {
        key: np.concatenate([r[key] for r in rows]) if np.ndim(v) else v
        for key, v in rows[0].items()
    }


def profile(d, aux, solar, params, raw):
    s = aux["start"]
    a = solar.predict(raw, aux["angle"])
    b = prediction(d["st"], a, aux, d["bm"][: s[-1]], params)
    part = parts(d, s, solar.horizon, b, aux)
    return a, b, part


@dataclass
class SiteCalibrator:
    experts: tuple
    peaks: dict
    solar: dict
    params: dict
    gain: np.ndarray

    @classmethod
    def fit(cls, d, reference):
        """reference maps H to (ordered calibration origins, raw power matrix)."""
        if not reference:
            raise ValueError("Provide reference forecasts for at least one horizon.")
        for h, (s, raw) in reference.items():
            if (
                h not in (16, 48, 96)
                or not len(s)
                or not np.all(np.diff(s) > 0)
                or s[0] < d["stop"]
                or s[-1] + h > d["cal"]
                or raw.shape != (len(s), h)
            ):
                raise ValueError(
                    "Provide only complete, chronological calibration windows."
                )
        experts = train_distributions(d)
        records = []
        peaks, solar, params = {}, {}, {}
        for h, (s, raw) in reference.items():
            peaks[h] = train_peak(d, h)
            aux = signals(d, s, h, experts, peaks[h])
            y = d["p"][s[:, None] + np.arange(h)]
            solar[h] = AngleCorrection.fit(raw, aux["angle"], y)
            a = solar[h].predict(raw, aux["angle"])
            params[h] = fit_b(d, h, aux, a)
            _, _, part = profile(d, aux, solar[h], params[h], raw)
            records.append((s, part))
        return cls(experts, peaks, solar, params, fit_gain(d, records))

    def prepare(self, d, s, h):
        """Prepare common features once for all recipients at this horizon."""
        if (
            h not in self.solar
            or not len(s)
            or not np.all(np.diff(s) > 0)
            or s[0] < d["cal"]
            or s[-1] + h > len(d["p"])
        ):
            raise ValueError("Invalid test origins or missing horizon fit.")
        return signals(d, s, h, self.experts, self.peaks[h])

    def predict(self, d, aux, raw):
        """Apply to a single model stream. A gap resets the previous-forecast comparison."""
        h = raw.shape[1]
        a, b, part = profile(d, aux, self.solar[h], self.params[h], raw)
        _, _, allowed, _, mean = part
        abc = apply_gain(d, aux["start"], part, self.gain)
        np.testing.assert_array_equal(abc[~allowed], b[~allowed])
        np.testing.assert_array_equal(abc[:, 4:], mean[:, 4:])
        if not np.isfinite(abc).all():
            raise ValueError("Nonfinite corrected forecast")
        return dict(raw=raw, A=a, AB=b, mean=mean, ABC=abc)
