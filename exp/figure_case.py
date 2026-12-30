"""Replay the Figure 1 forecast and check every intermediate profile."""

from pathlib import Path
import numpy as np
from models.figure_case import forecast

ROOT = Path(__file__).resolve().parents[1] / "data"


def main():
    with np.load(ROOT / "S01_inputs.npz", allow_pickle=False) as f:
        inputs = dict(f)
    result = forecast(inputs)
    # The reference CSV is only read after inference.
    expected = np.genfromtxt(ROOT / "S01_expected.csv", names=True, delimiter=",")
    for name, values in {"raw": inputs["p"], **result}.items():
        np.testing.assert_allclose(values, expected[name], rtol=0, atol=1e-8)
        print(
            f"{name:>10}  peak {np.max(values):7.3f} MW  first lead {values[0]:6.3f} MW"
        )
    b = result["peak"]
    keep = (inputs["angle"] <= 10) | (b >= 0.9 * max(b[inputs["angle"] > 10]))
    np.testing.assert_array_equal(result["corrected"][keep], b[keep])
    np.testing.assert_array_equal(result["corrected"][4:], result["mean"][4:])
    inputs.pop("prior")
    cold = forecast(dict(inputs, cold_start=True))
    np.testing.assert_array_equal(cold["corrected"], cold["mean"])
    print("Verified 96 leads, peak protection and the cold-start fallback.")


if __name__ == "__main__":
    main()
