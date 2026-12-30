# PV-ABC

**Plug-and-play correction of rolling photovoltaic power forecasts using solar elevation, peak shape and successive forecast revisions**

Zhongyuan Lv, Liejun Wang and Feng Yan  
School of Computer Science and Technology, Xinjiang University

[Data sources](data/README.md) · [Release files](https://github.com/MVTC-Lab/PV-ABC/releases) · [Experiments](README-EN.md) · [Paired scores](data/Table_2_full.csv)

PV-ABC calibrates the forecasts issued by one model at a plant and transfers the correction to five other frozen forecasters. It adjusts the daylight profile, reconstructs the peak and revises off-peak predictions using the latest observed power and changes between successive forecasts.

![PV-ABC framework](figures/Figure_1.png)

## Reproduce the PV results

Use Python 3.11–3.13 and run commands from the repository root. The fastest path uses archived raw backbone forecasts and the fitted auxiliary predictions. It recalculates A, A+B and A+B+C, reads measured targets from the original provider files and scores each forecast.

1. Download **PV-ABC-forecasts.zip** and **PV-ABC-signals.zip** from [Releases](https://github.com/MVTC-Lab/PV-ABC/releases). Place both ZIPs in `artifacts/` and keep them compressed.
2. Install dependencies and download the two public Italian station files.

```bash
python -m pip install -r requirements.txt
python -m script.download
python run.py score --sites SAT Q2 Q2new --out runs/italy
```

3. For the full photovoltaic table, place the nine [PVOD station CSVs](data/README.md) in `local_data/` and run the following command.

```bash
python run.py score
```

Open `runs/score/paired.csv` for 72 horizon-specific comparisons and 24 averages. `runs/score/sites.csv` contains the 216 individual runs, including solar adjustment, peak reconstruction, the equal-weight control and the final correction. The script compares unrounded scores with the archived results. Each run needs a fresh output folder.

| Period | Site coverage | Evaluation interval |
| --- | --- | --- |
| PVOD | Nine stations, equally weighted | Last 20% of each station record |
| SAT | Bolzano | November–December 2024 |
| Q2-I | Trieste | October 2016–September 2017 |
| Q2-II | Same Trieste plant | October 2017–September 2018 |

The six backbones are PatchTST, TimeMixer, iTransformer, DLinear, TimeXer and TimesNet. Each uses 96 historical steps to forecast 16, 48 or 96 quarter hours. The [experiment guide](README-EN.md) covers original checkpoint inference, coefficient fitting and new training runs.

## Quick checks without station downloads

```bash
python run.py replay
python run.py verify
```

The first command replays all 96 leads in the S01 example using NumPy. The second checks the archived aggregate tables using the Python standard library. The hourly ETTh comparisons are provided as [derived tables](data/Table_6_full.csv). The reproduction commands above cover the PV experiments.

## Citation

```bibtex
@misc{lv_pvabc,
  author = {Lv, Zhongyuan and Wang, Liejun and Yan, Feng},
  title  = {Plug-and-play correction of rolling photovoltaic power forecasts using solar elevation, peak shape and successive forecast revisions},
  url    = {https://github.com/MVTC-Lab/PV-ABC}
}
```

See [source acknowledgments](NOTICE.md) for third-party implementations.
