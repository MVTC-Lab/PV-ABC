# Station data and archived results

## Start with the example

[example.csv](example.csv) contains 5,760 synthetic quarter hours at a fictional 1 MW plant. The [generator](../dataset/synthetic.py) uses solar elevation, a correlated cloud process and a fixed random seed. Recreate it from the repository root with the following command.

```bash
python -c "from dataset.synthetic import generate; generate('data/example.csv')"
```

## Bring your own station

Use one CSV per plant. Supply nominal capacity in the same unit as power. Keep all files you obtain from providers under `local_data/`. That directory is ignored by Git.

| Field | Meaning |
| --- | --- |
| `date` | First timestamp of the interval on a fixed-offset clock. Use `YYYY-MM-DD HH:MM:SS` without a time-zone suffix. `timestamp` is an alias. |
| `power` | Measured PV power in kW or MW. |
| `irradiance` | Measured irradiance in W/m². `lmd_totalirrad` is an alias. Choose one consistent sensor for a plant. |
| `elevation` | Solar elevation in degrees, including at night. Omit if latitude, longitude and fixed UTC offset are supplied. |
| `__valid__` | Optional quality flag, 1 for valid rows and 0 for excluded rows. |

Keep the clock strictly increasing at 15-minute intervals. Insert missing timestamps and leave their measurements empty. The experiment excludes windows crossing an invalid history or evaluation interval. The loader requires at least 32 training days, two days per subsequent partition and enough complete daylight windows to fit each expert. The default split works with 60 complete days.

```bash
python run.py train --data local_data/station.csv --capacity 20 --latitude 38.18306 --longitude 117.45722 --utc-offset 8 --models PatchTST DLinear --out runs/station
```

Use the coordinates and capacity of your own plant. The example above illustrates the S01 settings. For supplied elevation, omit the three location arguments.

## Prepare locally obtained source files

Obtain the source data under each provider's terms. Run the converters from the repository root. They create new files and preserve missing periods on the calendar grid. The optional `--rows` limit counts source rows.

### PVOD

[Dataset description](https://doi.org/10.1016/j.solener.2021.09.050). Use a station CSV with `date`, `power` and `lmd_totalirrad` on the UTC+8 clock. The converter also honors `__valid__`. Supply coordinates for that station. The portable experiment uses power and observed irradiance for calibration.

```bash
python -m dataset.prepare pvod local_data/station01_prep_uv.csv local_data/s01.csv --latitude 38.18306 --longitude 117.45722
python run.py train --data local_data/s01.csv --capacity 20 --out runs/s01
```

### TRUST-PV, Bolzano

[Zenodo record](https://doi.org/10.5281/zenodo.14766289). The converter averages three complete five-minute readings in UTC. It uses system active power in kW and front-plane irradiance. Solar elevation is evaluated at the middle reading. For a small example, use the first 17,280 input rows.

```bash
python -m dataset.prepare sat local_data/TRUSTPV_2024_Zenodo.csv local_data/sat.csv --rows 17280
python run.py train --data local_data/sat.csv --capacity 17.64 --out runs/sat
```

### Trieste Q2

[Zenodo record](https://doi.org/10.5281/zenodo.7115550). The converter estimates DC power in kW by multiplying each inverter voltage by the sum of its parallel string currents. The three contributions are summed. It interprets source timestamps as Europe/Rome civil time and converts them to a fixed UTC+1 clock. Ambiguous or nonexistent timestamps leave gaps.

```bash
python -m dataset.prepare q2 local_data/PV_Q2.csv local_data/q2.csv --rows 5760
python run.py train --data local_data/q2.csv --capacity 15.9 --out runs/q2
```

Remove `--rows` for the full source files. The command-line experiment uses the chronological split specified by `--split`. The article used source-specific dates. A short training example cannot be compared directly with the article's scores.

## Derived files

| File | Use |
| --- | --- |
| `S01_inputs.npz` | Derived expert signals, fitted coefficients, prior provisional forecasts and solar geometry for one issue |
| `S01_expected.csv` | Reference profiles checked only after replay |
| `Table_2_full.csv` | Paired PV and exploratory hourly comparisons with step units and calibration settings |
| `Table_6_full.csv` | Uniform hourly comparison on [ETTh1 and ETTh2](https://github.com/zhouhaoyi/ETDataset) |
| `by_site.csv`, `primary_pairs.csv` | Site-level and period-level error comparisons |
| `wins_by_horizon.csv` | Paired improvements at each horizon |
| `seed_comparison.csv`, `update_coefficients.csv`, `transfer_SAT.csv` | Seed sensitivity, revision coefficients and site transfer |

PVOD averages give nine stations equal weight. SAT refers to Bolzano. Q2 and Q2new denote successive Trieste periods Q2-I and Q2-II. The ETTh files report the hourly calendar adaptation. The station training command implements the photovoltaic setting.
