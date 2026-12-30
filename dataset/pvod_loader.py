"""PVOD adapter matching the frozen Crossformer sample protocol."""

import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

from utils.timefeatures import time_features


class Dataset_PVOD(Dataset):
    """MS forecasting loader with 70/10/20 split and gap-safe windows.

    The ``__valid__`` audit column is never exposed as a model input.  Scaling
    is fitted on valid training rows only, exactly as in Crossformer's PVOD
    loader.  Validation and test retain the input-history overlap while every
    candidate window is rejected if it crosses a timestamp gap or invalid row.
    """

    def __init__(self, args, root_path, flag='train', size=None,
                 features='MS', data_path='station01_prep_uv.csv',
                 target='power', scale=True, timeenc=0, freq='h',
                 seasonal_patterns=None):
        del seasonal_patterns
        if size is None:
            size = (96, 48, 16)
        self.args = args
        self.seq_len, self.label_len, self.pred_len = map(int, size)
        if flag not in ('train', 'val', 'test'):
            raise ValueError('unsupported split: {}'.format(flag))
        self.flag = flag
        self.set_type = {'train': 0, 'val': 1, 'test': 2}[flag]
        self.features = features
        self.target = target
        self.scale = bool(scale)
        self.timeenc = int(timeenc)
        self.freq = freq
        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        path = os.path.join(self.root_path, self.data_path)
        frame = pd.read_csv(path)
        if 'date' not in frame or self.target not in frame:
            raise ValueError('PVOD requires date and {} columns'.format(
                self.target))
        timestamps = pd.to_datetime(frame['date'], errors='coerce')
        if timestamps.isna().any():
            raise ValueError('PVOD contains invalid timestamps')

        if '__valid__' in frame:
            validity = pd.to_numeric(
                frame['__valid__'], errors='raise').to_numpy()
            if not np.isin(validity, (0, 1)).all():
                raise ValueError('__valid__ must contain only 0/1')
            row_valid = validity.astype(bool)
        else:
            row_valid = np.ones(len(frame), dtype=bool)

        feature_columns = [
            column for column in frame.columns
            if column not in ('date', '__valid__', self.target)
        ]
        ordered = feature_columns + [self.target]
        if self.features in ('M', 'MS'):
            data_frame = frame[ordered]
        elif self.features == 'S':
            data_frame = frame[[self.target]]
        else:
            raise ValueError('unsupported features mode: {}'.format(
                self.features))

        train_count = int(len(frame) * 0.7)
        test_count = int(len(frame) * 0.2)
        val_count = len(frame) - train_count - test_count
        border1s = (
            0,
            train_count - self.seq_len,
            train_count + val_count - self.seq_len,
        )
        border2s = (
            train_count,
            train_count + val_count,
            train_count + val_count + test_count,
        )
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        self.scaler = StandardScaler()
        values = data_frame.to_numpy(dtype=np.float64)
        if self.scale:
            train_values = values[:train_count]
            train_values = train_values[row_valid[:train_count]]
            self.scaler.fit(train_values)
            values = self.scaler.transform(values)

        self.data_x = values[border1:border2]
        self.data_y = values[border1:border2]
        stamp = timestamps.iloc[border1:border2]
        if self.timeenc == 0:
            self.data_stamp = np.stack((
                stamp.dt.month.to_numpy(),
                stamp.dt.day.to_numpy(),
                stamp.dt.dayofweek.to_numpy(),
                stamp.dt.hour.to_numpy(),
            ), axis=1)
        else:
            self.data_stamp = time_features(
                pd.DatetimeIndex(stamp.to_numpy()),
                freq=self.freq).transpose(1, 0)

        window_count = max(
            0, len(self.data_x) - self.seq_len - self.pred_len + 1)
        candidate = np.arange(window_count, dtype=np.int64)
        positive = timestamps.diff().dropna()
        positive = positive[positive > pd.Timedelta(0)]
        if not positive.empty and candidate.size:
            expected = positive.mode().iloc[0]
            bad_transition = np.zeros(len(frame), dtype=np.int64)
            bad_transition[1:] = (
                timestamps.diff().iloc[1:] != expected).to_numpy(
                    dtype=np.int64)
            bad_prefix = np.cumsum(bad_transition)
            invalid_prefix = np.concatenate((
                np.zeros(1, dtype=np.int64),
                np.cumsum(~row_valid, dtype=np.int64),
            ))
            full_length = self.seq_len + self.pred_len
            kept = []
            for local_index in candidate:
                start = border1 + int(local_index)
                end = start + full_length - 1
                if bad_prefix[end] - bad_prefix[start] != 0:
                    continue
                if invalid_prefix[end + 1] - invalid_prefix[start] != 0:
                    continue
                kept.append(local_index)
            self.valid_indices = np.asarray(kept, dtype=np.int64)
        else:
            self.valid_indices = candidate

        removed = window_count - len(self.valid_indices)
        if removed:
            print('{} {}: filtered {} invalid/gap windows'.format(
                self.data_path, self.flag, removed))

    def __getitem__(self, item):
        index = int(self.valid_indices[item])
        seq_begin = index
        seq_end = seq_begin + self.seq_len
        target_begin = seq_end - self.label_len
        target_end = seq_end + self.pred_len
        return (
            self.data_x[seq_begin:seq_end],
            self.data_y[target_begin:target_end],
            self.data_stamp[seq_begin:seq_end],
            self.data_stamp[target_begin:target_end],
        )

    def __len__(self):
        return len(self.valid_indices)

    def inverse_transform(self, data):
        if data.shape[-1] == self.scaler.mean_.shape[0]:
            return self.scaler.inverse_transform(data)
        return data * self.scaler.scale_[-1] + self.scaler.mean_[-1]
