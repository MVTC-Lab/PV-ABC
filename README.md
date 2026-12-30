# PV-ABC

**Plug-and-play correction of rolling photovoltaic power forecasts using solar elevation, peak shape and successive forecast revisions**

Zhongyuan Lv, Liejun Wang and Feng Yan  
School of Computer Science and Technology, Xinjiang University

[Quick start](#quick-start) · [Station data](data/README.md) · [Experiment guide](README-EN.md) · [Paper results](#paper-results)

PV-ABC corrects a power forecast after a backbone has issued it. At a given plant, the calibration step uses forecasts from one reference model. A new model can then use the fitted correction without providing a historical archive of its own predictions.

![PV-ABC workflow with the input site, frozen forecasters and rolling calibration](figures/Figure_1.png)

## Quick start

Use Python 3.11–3.13 in a fresh environment. The example runs on a CPU. We tested the training workflow with Python 3.13, PyTorch 2.8 and scikit-learn 1.6.

```bash
git clone https://github.com/MVTC-Lab/PV-ABC.git
cd PV-ABC
python -m pip install -r requirements.txt
python run.py train
python -m script.check_run runs/train
```

The default run trains DLinear on a synthetic 60-day station and fits PV-ABC for 4, 12 and 24 hours. Open `runs/train/metrics.csv` to compare the raw forecast with each cumulative correction. Use a fresh `--out` directory for another run.

To try the plug-and-play setting, train PatchTST and TimeMixer, then fit the correction on PatchTST and apply it to both.

```bash
python run.py train --models PatchTST TimeMixer --reference PatchTST --horizons 16 48 96 --out runs/transfer
```

### All six backbones

| Platform | Command |
| --- | --- |
| Windows PowerShell | `.\script\all.ps1` |
| Linux or macOS | `bash script/all.sh` |
| Any platform | `python run.py train --models PatchTST TimeMixer iTransformer DLinear TimeXer TimesNet --reference PatchTST --out runs/all_PatchTST` |

The six-model run writes 72 rows to `metrics.csv` and 18 equal-weight control rows to `mean_control.csv`. The [experiment guide](README-EN.md) explains how to switch the reference or supply forecasts from your own model without retraining any backbone.

## How the correction works

| Stage | Purpose | Implementation |
| --- | --- | --- |
| A · Solar adjustment | Taper power and fit a site bias as a function of solar elevation near sunrise and sunset. | [solar.py](models/solar.py) |
| B · Peak reconstruction | Blend the prior-day peak with a tree estimate, then adjust peak timing and the two shoulders. | [fit_peak.py](models/fit_peak.py) · [peak.py](models/peak.py) |
| C · Rolling revision | Combine ordinal and irradiance-conditioned power distributions below the protected peak. At first-hour leads, subtract the part of a recent error already addressed by a new forecast. | [distributions.py](models/distributions.py) · [revision.py](models/revision.py) |

[SiteCalibrator](models/calibrator.py) fits the three stages and shares them across backbones. Each model keeps its own sequence of provisional forecasts.

## Paper results

Two checks run directly from the archived research outputs. Neither requires training.

```bash
python run.py replay
python run.py verify
```

- `replay` uses NumPy to reconstruct a 24-hour PatchTST forecast at PVOD S01, issued at 07:30 on 6 April 2019 (UTC+8). It checks every intermediate profile over 96 leads against the reference CSV, with an absolute tolerance of 1e-8 MW.
- `verify` uses the Python standard library to recompute paired comparisons from the derived score tables. Across four PV evaluation periods, six backbones and three horizons, both MSE and MAE decreased in 72 of 72 comparisons against raw forecasts and 67 of 72 against the equal-weight update. These comparisons aggregate sites within a period.

[Paired scores](data/Table_2_full.csv) · [Per-site results](data/by_site.csv) · [Transfer to Bolzano](data/transfer_SAT.csv) · [Hourly ETTh comparison](data/Table_6_full.csv)

The training workflow uses compact PyTorch implementations and a common station interface. The paper used dataset-specific inputs, including a 14-channel PVOD setup, and previously trained checkpoints. Fresh training on `data/example.csv` demonstrates the procedure. The archived results above come from the paper experiments. The release excludes original station records and trained checkpoints.

## Repository layout

| Path | Contents |
| --- | --- |
| [data/](data/) | Synthetic station, derived Figure 1 inputs and score tables |
| [dataset/](dataset/) | PVOD, TRUST-PV and Trieste Q2 converters, station features and window construction |
| [models/](models/) | Six trainable backbones and the PV-ABC calibration code |
| [exp/](exp/) | Training, early stopping, shared calibration, evaluation and figure replay |
| [script/](script/) | Six-model launchers and output checks |
| [utils/](utils/) | Forecast interchange, metrics and verification of paper scores |
| [tests/](tests/) | Time boundaries, missing intervals, protected peaks and batch independence |
| [figures/](figures/) | Framework diagram |
| [run.py](run.py) | Command-line entry point |

## Citation

```bibtex
@misc{lv_pvabc,
  author = {Lv, Zhongyuan and Wang, Liejun and Yan, Feng},
  title  = {Plug-and-play correction of rolling photovoltaic power forecasts using solar elevation, peak shape and successive forecast revisions},
  note   = {Research code and derived results},
  url    = {https://github.com/MVTC-Lab/PV-ABC}
}
```
