# Experiment guide

Start with the [data instructions](data/README.md). The [release manifest](data/artifacts.json) records each asset's exact byte count and SHA-256 digest. Place the required files in `artifacts/` without unpacking them. All paths are relative to the repository root.

| Command | Required ZIPs, with prefix PV-ABC- | What it computes |
| --- | --- | --- |
| `python run.py score` | forecasts, signals | Reapply the three corrections to issued forecasts, then recompute the photovoltaic results |
| `python run.py infer` | weights, signals | Generate the raw forecasts with the original six model implementations and checkpoints before correction |
| `python run.py refit` | calibration, signals | Refit the solar, peak and first-hour coefficients and check them against frozen values |
| `python run.py train` | signals | Train a new backbone and apply the frozen station correction |

The first row is sufficient to reconstruct the photovoltaic table. The other rows use optional assets. For model inference or training, install `python -m pip install -r requirements-models.txt`. We tested Python 3.13.5 with PyTorch 2.8.0. To use a GPU, install a compatible PyTorch build and add `--device cuda`.

## Evaluation

```bash
python run.py score --sites station01 --models PatchTST --horizons 96 --out runs/s01
python run.py infer --sites SAT --models PatchTST TimeMixer --horizons 16 --out runs/sat_infer
python run.py refit --sites SAT Q2 --out runs/italy_fit
python -m script.check_weights
```

`check_weights` needs weights and forecasts. It loads 198 distinct state dictionaries strictly and checks five origins in each of 216 runs. Q2-II reuses the Q2-I weights. The three commands above it illustrate subsets. Omit selection flags to run the full score, inference or coefficient check. Add `--profiles` to score or infer to retain individual forecasts. PVOD aggregate rows appear only when all nine plants are present.

Power errors are divided by each site's training standard deviation. The metric averages over matched origin and lead pairs. PVOD gives each site equal weight. Avg gives each horizon equal weight. MSE and MAE are checked before rounding. The default absolute tolerances are 1e-8 for archived forecasts and 1e-4 for fresh network inference.

## Fitting and training

The calibration archive contains earlier PatchTST forecasts and auxiliary predictions. PVOD peak fitting starts from the original pooled and local regression cross-products. The Italian peak regressions use the calibration windows directly. The revision gain pools the three horizons with equal weight per distinct target time. `refit` writes its recovered parameters to separate files. The score command always uses the archived coefficients. The release retains the fitted predictions of the auxiliary trees and distributions. It does not retrain those experts from scratch.

```bash
python run.py train --sites SAT --models DLinear --horizons 16 --epochs 1 --out runs/smoke
python run.py train --sites station01 --models PatchTST --horizons 16 48 96 --out runs/new_patch
```

Training defaults to SAT, DLinear and 16 steps. PVOD uses the original training loop, Adam, the type-1 learning rate schedule and up to 20 epochs. Italian sites use Adam and cosine decay for up to 10 epochs. Validation patience is three. A fresh run can vary with numerical kernels, data-loader order and hardware. It writes `new_runs.csv` separately from paper scores.

## Code map

- [dataset](dataset/) implements the published station transformations and chronological windows.
- [models](models/) and [layers](layers/) contain the six backbone definitions, A/B/C and the original single-origin revision.
- [exp](exp/) implements scoring, inference, parameter fitting and training.
- [script](script/) contains the downloader and checkpoint audit.
- [utils](utils/) reads verified artifacts and checks derived tables.
- [data](data/) holds manifests and derived results. [figures](figures/) contains the framework diagram.
