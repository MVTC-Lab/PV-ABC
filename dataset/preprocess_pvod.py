# PV-ABC station preparation. See NOTICE.md for provenance.
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = [
    'date',
    'nwp_globalirrad',
    'nwp_directirrad',
    'nwp_temperature',
    'nwp_humidity',
    'nwp_windspeed',
    'nwp_winddirection',
    'nwp_pressure',
    'lmd_totalirrad',
    'lmd_diffuseirrad',
    'lmd_temperature',
    'lmd_pressure',
    'lmd_winddirection',
    'lmd_windspeed',
    'power',
]

OUTPUT_COLUMNS = [
    'date',
    'nwp_globalirrad',
    'nwp_directirrad',
    'nwp_temperature',
    'nwp_humidity',
    'nwp_windspeed',
    'nwp_winddirection_sin',
    'nwp_winddirection_cos',
    'nwp_pressure',
    'lmd_totalirrad',
    'lmd_diffuseirrad',
    'lmd_temperature',
    'lmd_pressure',
    'lmd_winddirection_sin',
    'lmd_winddirection_cos',
    'lmd_windspeed',
    'time_of_day_sin',
    'time_of_day_cos',
    'day_of_year_sin',
    'day_of_year_cos',
    'power',
]

IRRADIANCE_COLUMNS = [
    'nwp_globalirrad',
    'nwp_directirrad',
    'lmd_totalirrad',
    'lmd_diffuseirrad',
]


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def repair_isolated_timestamp_anomalies(timestamps):
    """Repair an isolated timestamp that disagrees with both neighbors.

    This is intentionally opt-in.  It only repairs a row when the previous
    and next timestamps are exactly two modal sampling intervals apart, so the
    missing middle timestamp is unambiguous.  The raw CSV is never modified.
    """
    timestamps = pd.Series(pd.to_datetime(timestamps, errors='raise'))
    positive_deltas = timestamps.diff()
    positive_deltas = positive_deltas[positive_deltas > pd.Timedelta(0)]
    if positive_deltas.empty:
        return timestamps, []
    expected_delta = positive_deltas.mode().iloc[0]

    repaired = timestamps.copy()
    corrections = []
    for index in range(1, len(repaired) - 1):
        previous = repaired.iloc[index - 1]
        current = repaired.iloc[index]
        following = repaired.iloc[index + 1]
        if pd.isna(previous) or pd.isna(current) or pd.isna(following):
            continue
        expected = previous + expected_delta
        if following - previous == 2 * expected_delta and current != expected:
            corrections.append({
                'row_index': int(index),
                'original_timestamp': str(current),
                'corrected_timestamp': str(expected),
                'rule': 'isolated_midpoint_at_modal_interval',
            })
            repaired.iloc[index] = expected
    return repaired, corrections


def validate_source(df, source, timestamps=None):
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing_columns:
        raise ValueError(f'{source}: missing columns: {missing_columns}')
    if list(df.columns) != REQUIRED_COLUMNS:
        raise ValueError(f'{source}: unexpected column order or extra columns')

    if timestamps is None:
        timestamps = pd.to_datetime(df['date'], errors='raise')
    if timestamps.duplicated().any():
        raise ValueError(f'{source}: duplicate timestamps are not allowed')
    if not timestamps.is_monotonic_increasing:
        raise ValueError(f'{source}: timestamps must be strictly increasing')

    numeric = df.drop(columns=['date']).apply(pd.to_numeric, errors='raise')
    values = numeric.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f'{source}: numeric data contains NaN or infinity')
    return timestamps, numeric


def cyclic_direction(degrees):
    radians = np.deg2rad(np.mod(degrees, 360.0))
    return np.sin(radians), np.cos(radians)


def detect_nonzero_flatlines(power, timestamps, minimum_length, minimum_power):
    values = power.to_numpy(dtype=np.float64)
    run_start_flags = np.concatenate(([True], values[1:] != values[:-1]))
    starts = np.flatnonzero(run_start_flags)
    ends = np.concatenate((starts[1:], [len(values)]))
    valid = np.ones(len(values), dtype=bool)
    ranges = []
    for start, end in zip(starts, ends):
        length = int(end - start)
        value = float(values[start])
        if length >= minimum_length and value > minimum_power:
            valid[start:end] = False
            ranges.append({
                'start_index': int(start),
                'end_index': int(end - 1),
                'length': length,
                'constant_power': value,
                'start_time_utc': str(timestamps.iloc[start]),
                'end_time_utc': str(timestamps.iloc[end - 1]),
            })
    return valid, ranges


def select_output_columns(wind_encoding, time_features):
    columns = list(OUTPUT_COLUMNS)
    if wind_encoding == 'raw':
        nwp_index = columns.index('nwp_winddirection_sin')
        columns[nwp_index:nwp_index + 2] = ['nwp_winddirection']
        lmd_index = columns.index('lmd_winddirection_sin')
        columns[lmd_index:lmd_index + 2] = ['lmd_winddirection']
    elif wind_encoding == 'uv':
        nwp_start = columns.index('nwp_windspeed')
        columns[nwp_start:nwp_start + 3] = ['nwp_wind_u', 'nwp_wind_v']
        lmd_direction_start = columns.index('lmd_winddirection_sin')
        columns[lmd_direction_start:lmd_direction_start + 3] = ['lmd_wind_u', 'lmd_wind_v']
    if time_features == 'none':
        columns = [column for column in columns if not column.startswith(('time_of_day_', 'day_of_year_'))]
    return columns


def preprocess(source, destination, utc_offset_hours, dark_nwp_limit, dark_lmd_limit,
               wind_encoding='uv', time_features='none',
               flatline_min_length=16, flatline_min_power=0.1,
               flatline_policy='report_only',
               repair_timestamp_anomalies=False):
    raw = pd.read_csv(source)
    source_timestamps = pd.to_datetime(raw['date'], errors='raise')
    timestamp_repairs = []
    if repair_timestamp_anomalies:
        source_timestamps, timestamp_repairs = repair_isolated_timestamp_anomalies(
            source_timestamps)
    utc_time, numeric = validate_source(raw, source, timestamps=source_timestamps)
    data = numeric.copy()

    negative_irradiance = {}
    for column in IRRADIANCE_COLUMNS:
        negative_irradiance[column] = int((data[column] < 0).sum())
        data[column] = data[column].clip(lower=0.0)

    local_time = utc_time + pd.Timedelta(hours=utc_offset_hours)
    detected_valid, flatline_ranges = detect_nonzero_flatlines(
        data['power'], utc_time, flatline_min_length, flatline_min_power
    )
    row_valid = detected_valid if flatline_policy == 'mark' else np.ones(len(data), dtype=bool)

    nwp_sin, nwp_cos = cyclic_direction(data['nwp_winddirection'])
    lmd_sin, lmd_cos = cyclic_direction(data['lmd_winddirection'])
    data['nwp_winddirection_sin'] = nwp_sin
    data['nwp_winddirection_cos'] = nwp_cos
    data['lmd_winddirection_sin'] = lmd_sin
    data['lmd_winddirection_cos'] = lmd_cos
    # Meteorological direction denotes where wind comes from.
    data['nwp_wind_u'] = -data['nwp_windspeed'] * nwp_sin
    data['nwp_wind_v'] = -data['nwp_windspeed'] * nwp_cos
    data['lmd_wind_u'] = -data['lmd_windspeed'] * lmd_sin
    data['lmd_wind_v'] = -data['lmd_windspeed'] * lmd_cos

    minute_of_day = local_time.dt.hour * 60 + local_time.dt.minute
    day_phase = 2.0 * np.pi * minute_of_day / (24.0 * 60.0)
    fractional_day_of_year = (
        local_time.dt.dayofyear.astype(np.float64) - 1.0
        + minute_of_day / (24.0 * 60.0)
    )
    year_phase = 2.0 * np.pi * fractional_day_of_year / 365.2425
    data['time_of_day_sin'] = np.sin(day_phase)
    data['time_of_day_cos'] = np.cos(day_phase)
    data['day_of_year_sin'] = np.sin(year_phase)
    data['day_of_year_cos'] = np.cos(year_phase)

    # A conservative physics rule: PV output must be zero when both weather
    # sources report essentially no irradiance. Bright zero-power rows are kept
    # because they may represent genuine curtailment or equipment outages.
    dark_mask = (
        (data[['nwp_globalirrad', 'nwp_directirrad']].max(axis=1) <= dark_nwp_limit)
        & (data[['lmd_totalirrad', 'lmd_diffuseirrad']].max(axis=1) <= dark_lmd_limit)
    )
    corrected_night_mask = dark_mask & row_valid & (data['power'] > 0.0)
    corrected_night_count = int(corrected_night_mask.sum())
    corrected_night_max_power = (
        float(data.loc[corrected_night_mask, 'power'].max())
        if corrected_night_count else 0.0
    )
    data.loc[dark_mask & row_valid, 'power'] = 0.0

    output_columns = select_output_columns(wind_encoding, time_features)
    processed = pd.DataFrame({'date': local_time.dt.strftime('%Y-%m-%d %H:%M:%S')})
    for column in output_columns[1:]:
        processed[column] = data[column].to_numpy()
    processed['__valid__'] = row_valid.astype(np.int8)

    if list(processed.columns) != output_columns + ['__valid__']:
        raise AssertionError('processed columns do not match the declared schema')
    if not np.isfinite(processed.iloc[:, 1:].to_numpy(dtype=np.float64)).all():
        raise AssertionError('processed data contains NaN or infinity')

    destination.parent.mkdir(parents=True, exist_ok=True)
    processed.to_csv(destination, index=False, float_format='%.10g')

    deltas = local_time.diff()
    positive_deltas = deltas[deltas > pd.Timedelta(0)]
    expected_delta = positive_deltas.mode().iloc[0]
    metadata = {
        'source_file': str(source.resolve()),
        'source_sha256': sha256(source),
        'output_file': str(destination.resolve()),
        'output_sha256': sha256(destination),
        'rows': len(processed),
        'numeric_dimensions': len(output_columns) - 1,
        'target_column': 'power',
        'target_index': -1,
        'source_time_interpretation': 'UTC',
        'timestamp_repair_policy': (
            'repair isolated midpoint anomalies at modal interval'
            if repair_timestamp_anomalies else 'none'
        ),
        'timestamp_repairs': timestamp_repairs,
        'output_time_zone': f'UTC{utc_offset_hours:+d}',
        'utc_offset_hours': utc_offset_hours,
        'expected_interval': str(expected_delta),
        'gap_transitions_retained': int((deltas > expected_delta).sum()),
        'gap_policy': 'retain gaps and filter any model window crossing a gap',
        'invalid_row_policy': 'retain rows and filter every model window touching an invalid row',
        'flatline_detection': {
            'minimum_consecutive_points': flatline_min_length,
            'minimum_nonzero_power': flatline_min_power,
            'policy': flatline_policy,
            'detected_rows': int((~detected_valid).sum()),
            'applied_invalid_rows': int((~row_valid).sum()),
            'ranges': flatline_ranges,
        },
        'wind_direction_policy': (
            'replace raw degrees with sine and cosine pairs'
            if wind_encoding == 'cyclic'
            else ('replace speed/direction with u/v components'
                  if wind_encoding == 'uv' else 'retain raw degrees')
        ),
        'time_features': (
            ['time_of_day_sin', 'time_of_day_cos', 'day_of_year_sin', 'day_of_year_cos']
            if time_features == 'cyclic' else []
        ),
        'negative_irradiance_values_clipped': negative_irradiance,
        'night_rule': {
            'nwp_max_irradiance_limit': dark_nwp_limit,
            'lmd_max_irradiance_limit': dark_lmd_limit,
            'corrected_positive_power_rows': corrected_night_count,
            'maximum_corrected_power': corrected_night_max_power,
        },
        'bright_zero_power_policy': 'retained',
        'output_columns': output_columns,
        'validity_column': '__valid__',
    }
    metadata_path = destination.with_suffix('.metadata.json')
    with metadata_path.open('w', encoding='utf-8') as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)

    print(
        f'{source.name} -> {destination.name}: rows={len(processed)}, '
        f'dim={len(output_columns) - 1}, gaps={metadata["gap_transitions_retained"]}, '
        f'flatline_detected={int((~detected_valid).sum())}, '
        f'flatline_applied={int((~row_valid).sum())}, '
        f'night_power_corrected={corrected_night_count}'
    )


def main():
    parser = argparse.ArgumentParser(description='Preprocess PVOD station data without overwriting raw CSV files.')
    parser.add_argument('--input_dir', type=Path, required=True)
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--stations', nargs='+', default=['station01', 'station02'])
    parser.add_argument('--utc_offset_hours', type=int, default=8)
    parser.add_argument('--dark_nwp_limit', type=float, default=1.0)
    parser.add_argument('--dark_lmd_limit', type=float, default=5.0)
    parser.add_argument('--wind_encoding', choices=['cyclic', 'raw', 'uv'], default='uv')
    parser.add_argument('--time_features', choices=['cyclic', 'none'], default='none')
    parser.add_argument('--output_suffix', default='prep_uv')
    parser.add_argument('--flatline_min_length', type=int, default=16)
    parser.add_argument('--flatline_min_power', type=float, default=0.1)
    parser.add_argument('--flatline_policy', choices=['report_only', 'mark'], default='report_only')
    parser.add_argument('--repair_timestamp_anomalies', action='store_true',
                        help='repair only unambiguous isolated timestamp midpoint errors; raw CSV is unchanged')
    args = parser.parse_args()

    for station in args.stations:
        source = args.input_dir / f'{station}.csv'
        destination = args.output_dir / f'{station}_{args.output_suffix}.csv'
        preprocess(
            source=source,
            destination=destination,
            utc_offset_hours=args.utc_offset_hours,
            dark_nwp_limit=args.dark_nwp_limit,
            dark_lmd_limit=args.dark_lmd_limit,
            wind_encoding=args.wind_encoding,
            time_features=args.time_features,
            flatline_min_length=args.flatline_min_length,
            flatline_min_power=args.flatline_min_power,
            flatline_policy=args.flatline_policy,
            repair_timestamp_anomalies=args.repair_timestamp_anomalies,
        )


if __name__ == '__main__':
    main()
