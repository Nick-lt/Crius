"""
Multi-horizon dataset for Crius — same window, 3 targets (1d/5d/8d).

Reuses macro window building from dataset_macro.py but emits
a vector of returns per stock instead of a scalar.
"""
import torch
import numpy as np
import pandas as pd
from finetune.dataset_macro import MACRO_SYMBOLS, _build_macro_window


class StockMacroDatasetMulti(torch.utils.data.Dataset):
    """
    horizons: list of pred_lens, e.g. [1,5,8]
    Each sample: (x [lookback,36], stock_idx, target_vec [n_horizons])
    """
    def __init__(self, macro_data, vix_series, micro_data_dict,
                 lookback=120, horizons=None):
        self.lookback = lookback
        self.horizons = horizons or [1, 5, 8]
        self.max_horizon = max(self.horizons)

        # macro common index
        common_idx = vix_series.index
        for sym in MACRO_SYMBOLS:
            common_idx = common_idx.intersection(macro_data[sym].index)
        common_idx = common_idx.sort_values()

        n_windows = len(common_idx) - lookback
        n_features = len(MACRO_SYMBOLS) * 5 + 1
        all_features = np.zeros((n_windows, lookback, n_features), dtype=np.float32)
        for i in range(n_windows):
            all_features[i] = _build_macro_window(
                macro_data, vix_series, common_idx, i, lookback).numpy()

        self.symbol_names = list(micro_data_dict.keys())
        self._all_features = all_features
        self._common_idx = common_idx

        self._stock_idxs = []
        self._window_idxs = []
        self._targets = []  # list of vectors

        for stock_idx, sym in enumerate(self.symbol_names):
            close = micro_data_dict[sym]['close'].dropna()
            aligned = common_idx.intersection(close.index).sort_values()
            n = len(aligned) - lookback - self.max_horizon - 1
            for i in range(n):
                window_end = aligned[i + lookback]
                vec = []
                for h in self.horizons:
                    fut = aligned[i + lookback + h]
                    vec.append(float(close.loc[fut] / close.loc[window_end] - 1))
                window_pos = common_idx.get_loc(aligned[i])
                self._stock_idxs.append(stock_idx)
                self._window_idxs.append(window_pos)
                self._targets.append(vec)

    def __len__(self):
        return len(self._stock_idxs)

    def __getitem__(self, idx):
        x = torch.from_numpy(self._all_features[self._window_idxs[idx]])
        return x, self._stock_idxs[idx], torch.tensor(self._targets[idx], dtype=torch.float32)
