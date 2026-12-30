# PV-ABC

**Plug-and-play correction of rolling photovoltaic power forecasts using solar elevation, peak shape and successive forecast revisions**

Zhongyuan Lv, Liejun Wang and Feng Yan  
School of Computer Science and Technology, Xinjiang University

A photovoltaic plant that changes forecast providers may have little historical output from the incoming model. PV-ABC fits a correction to one forecaster at a given site and horizon, then applies the same fitted correction to forecasts from other models. It takes the issued power forecast as input, so the backbone can stay frozen.

![PV-ABC workflow showing the six backbone choices, solar adjustment, peak reconstruction and off-peak revision](Figure_1.png)

## Quick start

Run the example from the repository root. It uses Python and NumPy on a CPU. We tested it with Python 3.12 and NumPy 2.3.5.

```bash
git clone https://github.com/MVTC-Lab/PV-ABC.git
cd PV-ABC
python -m pip install -r requirements.txt
python demo.py
python verify_scores.py
```

If you downloaded the repository as a ZIP, extract it and run the last three commands from the folder that contains `demo.py`. Keep `scores.zip` compressed. The score check uses only the Python standard library and can run independently of the forecast example.

## Replay Figure 1

The example starts with a 24-hour PatchTST forecast for PVOD station S01, issued at 07:30 on 6 April 2019 (UTC+8). Each lead spans 15 minutes. The three steps use the following information.

1. **Solar adjustment.** Solar elevation tapers both the forecast and the fitted site bias near sunrise and sunset.
2. **Peak reconstruction.** A blend of a tree estimate and the previous day's matching hours guides the peak height. A timing distribution and separate rise and fall widths shape the peak within the forecast window.
3. **Off-peak revision.** Two predictive distributions guide corrections below 90% of the reconstructed daylight peak. For eligible first-hour leads, the update deducts the same-direction change already present in the latest forecast for the same delivery time.

| Forecast | First lead (MW) | Window maximum (MW) |
| --- | ---: | ---: |
| Raw PatchTST | 2.424 | 11.649 |
| After solar adjustment | 3.108 | 15.006 |
| After peak reconstruction | 3.282 | 15.649 |
| After averaging the two updates | 3.274 | 15.649 |
| Final forecast | 2.682 | 15.649 |

These values describe one forecast. Use the paired scores below to evaluate accuracy. The demo checks all 96 leads against the archived profiles with an absolute tolerance of 1e-8 MW. It also checks that the protected region stays fixed and that a missing previous issue disables the first-hour revision.

## Use the correction in Python

```python
import numpy as np
from pvabc import forecast

with np.load("S01_inputs.npz", allow_pickle=False) as archive:
    inputs = dict(archive)
profiles = forecast(inputs)
print(profiles["corrected"][:4])
```

`pvabc.py` implements inference given fitted site parameters and auxiliary predictions. The example includes derived inputs for one forecast origin. It runs offline without station files, GPU checkpoints or future observations. The reference profiles in `S01_expected.csv` are read only during verification.

| Input group | Contents |
| --- | --- |
| Forecast and geometry | `p` holds raw power in MW. `angle` gives the solar elevation in degrees at each target. `fit` holds the solar bias coefficients. |
| Peak features | `tree`, `prev`, `weight`, `shape`, `w`, `risk` and `width` encode the candidate peak heights, profile, timing and shoulder estimates. The remaining auxiliary forecasts and history contrasts feed the joint fit. |
| Local coefficients | `joint`, `plain` and `protect` contain the peak regression weights. `coef` contains the three revision gains. |
| Distributional inputs | The pairs `l1/u1` and `l2/u2` bound the mean–median intervals for the ordinal and two-state power distributions. |
| Rolling state | `prior` holds the first five provisional values from the previous issue. `history_relative`, `past_angle` and `sky` support the residual and persistence calculation. |

For a new forecast, supply matching expert outputs, history features, geometry and fitted coefficients. The sample contains lag contrasts only for the active shoulders of this case. Changing the forecast can change which contrasts are needed. A live system must keep a separate provisional history for each site, model and horizon. Cache the first five values of `profiles["mean"]` before applying the next revision.

## Check the reported results

`verify_scores.py` reads the CSV files inside `scores.zip`. It recomputes the site averages, relative error reductions and paired win counts. The four PV evaluation periods, six backbones and three horizons give 72 comparisons. Both MSE and MAE decreased in 72 of 72 comparisons with the raw forecast and 67 of 72 with the equal-weight update alone. These counts aggregate over sites and do not imply that every station or operating condition improved.

The backbones are PatchTST, TimeMixer, iTransformer, DLinear, TimeXer and TimesNet. The PV horizons are 4, 12 and 24 hours (16, 48 and 96 steps). The two Trieste periods cover successive years at one plant. Only Q2-II was held out in time for the original correction.

- `Table_2_full.csv` gives model-level paired scores for the PV periods and the exploratory hourly comparisons. Check the calibration column for the ETTh runs.
- `Table_6_full.csv` gives the uniform hourly comparison on ETTh1 and ETTh2. Each step is one hour. The hourly adaptation replaces solar geometry with calendar features.
- `tables/` contains the derived per-site, paired, horizon, seed, gain and transfer tables used by the verification script. PVOD scores weight the nine stations equally. `SAT` denotes Bolzano, `Q2` denotes Q2-I and `Q2new` denotes Q2-II.

## Data and reproducibility

The release contains inference code, one worked example and selected derived results. Repeating the full training and calibration study requires the underlying datasets, trained backbones and auxiliary model fitting pipelines. These are outside the scope of this release.

- [PVOD dataset description](https://doi.org/10.1016/j.solener.2021.09.050)
- [TRUST-PV, Bolzano](https://doi.org/10.5281/zenodo.14766289)
- [Trieste Q2](https://doi.org/10.5281/zenodo.7115550)
- [ETTh1 and ETTh2](https://github.com/zhouhaoyi/ETDataset)

Please follow the terms of each data provider when obtaining or reusing source data.

## Citation

```bibtex
@misc{lv_pvabc,
  author = {Lv, Zhongyuan and Wang, Liejun and Yan, Feng},
  title  = {Plug-and-play correction of rolling photovoltaic power forecasts using solar elevation, peak shape and successive forecast revisions},
  note   = {Research code and derived results},
  url    = {https://github.com/MVTC-Lab/PV-ABC}
}
```
