"""Small CPU tests for the forecast contract and time boundaries."""

from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from dataset.station import read_csv, valid
from dataset.windows import windows
from models.distributions import encode, features, context, reference
from models.fit_peak import bx
from models.revision import parts, apply_gain, aligned_terms
from models.solar import AngleCorrection
from utils.forecasts import read, save

EXAMPLE = Path(__file__).resolve().parents[1] / "data" / "example.csv"


class TestStation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = read_csv(EXAMPLE, 1.0)

    def test_boundaries(self):
        for h in (16, 48, 96):
            tr, va, ca, te = windows(self.d, h)
            for before, after in ((tr, va), (va, ca), (ca, te)):
                self.assertLess(before[-1] + h - 1, after[0])
        ok = self.d["ok"].copy()
        ok[155] = False
        starts = valid(ok, 96, 720, 16)
        self.assertFalse(np.any((starts - 96 <= 155) & (starts + 16 > 155)))

    def test_forecast_csv(self):
        d = self.d
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.csv"
            ids = np.array([105, 127])
            raw = np.arange(32).reshape(2, 16)
            save(path, d, ids[::-1], raw[::-1])
            np.testing.assert_array_equal(read(path, d, ids, 16), raw)
            with self.assertRaises(ValueError):
                read(path, d, ids + 1, 16)

    def test_history_only(self):
        d = self.d
        s = np.array([d["cal"] + 48])

        def inputs(x):
            x["ref"] = reference(x, True)
            encoded, i, j = encode(x, x["sky"] / x["cap"], x["obs"], s)
            return (
                bx(x, s, 96)[0],
                encoded,
                features(x, s, context(x, s), i, j),
                x["ref"][s[0] : s[0] + 96],
            )

        hidden = dict(d)
        for key in ["p", "r", "obs", "bm"]:
            hidden[key] = d[key].copy()
            hidden[key][s[0] :] = np.nan
        for a, b in zip(inputs(dict(d)), inputs(hidden)):
            np.testing.assert_array_equal(a, b)

    def test_duplicate_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            frame = pd.read_csv(EXAMPLE)
            frame.loc[2, "date"] = frame.loc[1, "date"]
            path = Path(folder) / "duplicate.csv"
            frame.to_csv(path, index=False)
            with self.assertRaises(ValueError):
                read_csv(path, 1.0)

    def test_solar_taper(self):
        model = AngleCorrection(4, 0.0, 0.0, 0.0)
        z = model.predict(np.ones((1, 4)), np.array([[-5, 0, 5, 15]]))[0]
        np.testing.assert_array_equal(z[[0, 1, 3]], [0, 0, 1])
        self.assertTrue(0 < z[2] < 1)

    def test_revision_bounds_and_gap(self):
        s = np.array([100, 101, 103])
        d = dict(
            a=np.full(150, 45.0),
            p=np.full(150, 0.9),
            sky=np.ones(150),
            time=np.arange(150),
        )
        b = np.tile(np.array([0.3, 0.4, 0.5, 0.6, 0.9, 1, 0.8, 0.6]), (len(s), 1))
        bank = {k: np.full_like(b, 0.2) for k in ("l1", "u1", "l2", "u2")}
        part = parts(d, s, 8, b, bank)
        t, _, active, _, mean = part
        _, _, ok = aligned_terms(d, s, t, active, mean)
        self.assertTrue(ok[0].all() and not ok[1].any())
        out = apply_gain(d, s, part, np.array([1.0, 0.0, 0.0]))
        np.testing.assert_array_equal(out[:, 4:], mean[:, 4:])
        np.testing.assert_array_equal(out[[0, 2]], mean[[0, 2]])
        np.testing.assert_array_equal(out[~active], b[~active])
        self.assertTrue(np.all(out[active] < 0.9))
        self.assertTrue(np.any(out[1] != mean[1]))


class TestBackbones(unittest.TestCase):
    def test_independent_origins(self):
        import torch
        from models.backbones import SHAPE, create
        from models.periods import fast

        torch.set_num_threads(1)
        torch.manual_seed(2021)
        x = torch.randn(3, 96, 1)
        marks = torch.randn(3, 96, 4)
        with torch.no_grad():
            for name in SHAPE:
                with self.subTest(model=name):
                    model = create(name, 16, pvod=False).eval()
                    if name == 'TimesNet':
                        fast(model, False)
                    out = model(x, marks, None, None)[:, :, -1]
                    self.assertEqual(out.shape, (3, 16))
                    torch.testing.assert_close(
                        out[0], model(x[:1], marks[:1], None, None)[0, :, -1], rtol=2e-5, atol=2e-5
                    )


if __name__ == "__main__":
    unittest.main()
