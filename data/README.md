# Original station data

The project reads measurements from `local_data/`. Original provider files are excluded from the repository. Keep the original names, columns, timestamps and precision.

## PVOD

The [authors' dataset instructions](https://github.com/yaotc/PVODataset/tree/main/datasets) direct readers to the supplementary material of the [Solar Energy article](https://doi.org/10.1016/j.solener.2021.09.050). Obtain the original station CSVs there, observe the authors' research-use instructions and cite the source. Copy these nine files directly into `local_data/`.

```text
station00.csv   station01.csv   station02.csv
station04.csv   station05.csv   station06.csv
station07.csv   station08.csv   station09.csv
```

The paper cohort excludes station03. The [original preprocessing procedure](../dataset/preprocess_pvod.py) converts UTC to UTC+8, repairs isolated timestamp anomalies, encodes wind components and retains calendar gaps. Run it through `python run.py score`. The loader creates `local_data/processed/` and excludes windows crossing gaps or invalid rows. The model consumes 14 historical channels with power last.

## Italian plants

Run `python -m script.download` from the repository root. The downloader verifies the two source files against [SHA-256 fingerprints](sources.json). For manual downloads use the links below.

| Source | File | Power |
| --- | --- | --- |
| [TRUST-PV SAT](https://zenodo.org/records/14766289) | [TRUSTPV_2024_Zenodo.csv](https://zenodo.org/records/14766289/files/TRUSTPV_2024_Zenodo.csv?download=1) | System active power, three 5-minute readings averaged per UTC quarter hour |
| [Trieste Q2](https://zenodo.org/records/7115550) | [PV_Q2.csv](https://zenodo.org/records/7115550/files/PV_Q2.csv?download=1) | Estimated DC power from three inverter voltages and eight string currents |

Both Italian backbones use a single power channel with model-specific calendar inputs. Calibration also uses measured plane-of-array irradiance. Q2 civil time is converted to a fixed UTC+1 grid. The two Q2 years share weights and have disjoint target periods. [manifest.csv](manifest.csv) gives the precise endpoints and number of windows for each run.

## Verification

The source hashes check the data before scoring. If a file differs, obtain the original CSV again and check the source version. Do not edit timestamps in a spreadsheet. [sites.csv](sites.csv) and [Table_2_full.csv](Table_2_full.csv) provide comparison targets only. No evaluation scores enter the correction.
