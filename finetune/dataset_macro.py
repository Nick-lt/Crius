# finetune/dataset_macro.py
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from finetune.item_cache import cached_item

MACRO_SYMBOLS = ['SPY', 'IWM', 'TLT', 'IEF', 'HYG', 'GLD', 'UUP']
WEIGHTS = {'SPY': 0.30, 'IWM': 0.15, 'TLT': -0.10, 'IEF': -0.05, 'HYG': 0.15, 'GLD': 0.10, 'UUP': -0.10}


def _build_macro_window(macro_data, vix_series, common_idx, start_idx, lookback):
    """
    Build the [lookback, 36] feature tensor for a window starting at
    common_idx[start_idx].  Replicates run_model.build_feature_tensor logic
    but for an arbitrary window position.
    """
    t = common_idx[start_idx]
    end_t = common_idx[start_idx + lookback]

    parts = []
    for sym in MACRO_SYMBOLS:
        df = macro_data[sym].loc[t:end_t].iloc[:-1][['open', 'high', 'low', 'close', 'volume']]
        chunk = (df - df.mean()) / (df.std() + 1e-8)
        parts.append(chunk.values)

    x = np.concatenate(parts, axis=1)

    vix_window = vix_series.loc[t:end_t].iloc[:-1].values.reshape(-1, 1)
    vix_norm = (vix_window - vix_window.mean()) / (vix_window.std() + 1e-8)
    x = np.concatenate([x, vix_norm], axis=1)

    return torch.tensor(x, dtype=torch.float32)


class MacroDataset(Dataset):
    def __init__(self, data_dict, vix_series, lookback=120, pred_len=8):
        """
        data_dict: dict {symbol: DataFrame['open','high','low','close','volume']}
        vix_series: pd.Series z wartością VIX (indeksy muszą się zgadzać z data_dict)
        """
        self.data = data_dict
        self.vix = vix_series
        self.lookback = lookback
        self.pred_len = pred_len

        common_idx = self.vix.index
        for sym in MACRO_SYMBOLS:
            common_idx = common_idx.intersection(self.data[sym].index)

        self.common_idx = common_idx.sort_values()

        self.samples = [
            type('Sample', (), {'end_date': self.common_idx[i + self.lookback + self.pred_len]})()
            for i in range(len(self.common_idx) - self.lookback - self.pred_len - 1)
        ]

    def __len__(self):
        return len(self.common_idx) - self.lookback - self.pred_len - 1

    def build_sample(self, t_idx):
        t = self.common_idx[t_idx]
        end_t = self.common_idx[t_idx + self.lookback]
        future_end = self.common_idx[t_idx + self.lookback + self.pred_len]

        x = _build_macro_window(self.data, self.vix, self.common_idx, t_idx, self.lookback)

        returns = {}
        for sym in MACRO_SYMBOLS:
            curr_close = self.data[sym].loc[end_t, 'close']
            fut_close = self.data[sym].loc[future_end, 'close']
            returns[sym] = (fut_close / curr_close) - 1

        y_raw = sum(returns[s] * w for s, w in WEIGHTS.items())
        y = np.tanh(y_raw * 20)

        return x, torch.tensor(y, dtype=torch.float32)

    @cached_item
    def __getitem__(self, idx):
        return self.build_sample(idx)


class StockMacroDataset(Dataset):
    """
    Multi-task dataset for per-stock return prediction.

    Pre-builds ALL feature tensors at init (one-time cost) so __getitem__
    is a simple array index — no pandas overhead during training.
    """
    def __init__(self, macro_data, vix_series, micro_data_dict,
                 lookback=120, pred_len=8):
        self.lookback = lookback
        self.pred_len = pred_len

        # Macro common index
        common_idx = vix_series.index
        for sym in MACRO_SYMBOLS:
            common_idx = common_idx.intersection(macro_data[sym].index)
        common_idx = common_idx.sort_values()

        # Pre-allocate memory for numpy feature tensor
        n_windows = len(common_idx) - lookback
        n_features = len(MACRO_SYMBOLS) * 5 + 1  # 36
        all_features = np.zeros((n_windows, lookback, n_features), dtype=np.float32)

        # Build each window once — all symbols share the same windows
        for i in range(n_windows):
            all_features[i] = _build_macro_window(
                macro_data, vix_series, common_idx, i, lookback).numpy()

        # Per-stock samples
        self.symbol_names = list(micro_data_dict.keys())
        self._all_features = all_features
        self._common_idx = common_idx

        self._stock_idxs = []
        self._window_idxs = []
        self._targets = []

        for stock_idx, sym in enumerate(self.symbol_names):
            close = micro_data_dict[sym]['close'].dropna()
            aligned = common_idx.intersection(close.index).sort_values()

            n = len(aligned) - lookback - pred_len - 1
            for i in range(n):
                window_end = aligned[i + lookback]
                future_date = aligned[i + lookback + pred_len]
                target = (close.loc[future_date] / close.loc[window_end]) - 1
                window_pos = common_idx.get_loc(aligned[i])
                self._stock_idxs.append(stock_idx)
                self._window_idxs.append(window_pos)
                self._targets.append(float(target))

    def __len__(self):
        return len(self._stock_idxs)

    def __getitem__(self, idx):
        x = torch.from_numpy(self._all_features[self._window_idxs[idx]])
        return x, self._stock_idxs[idx], torch.tensor(self._targets[idx], dtype=torch.float32)