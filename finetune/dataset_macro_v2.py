# dataset_macro_v2.py — enriched features: OHLCV + returns
"""
V2 features: 7 symbols × 6 (OHLCV + daily return) + VIX + VIX return = 44? Wait.
We keep 36 compatible but add 7 returns + 1 VIX return = 8 extra => 44 features.
But to keep it simple: 7*6 + 1 = 43 (VIX only close, no volume). Let's do 43:
  - per symbol: open,high,low,close,volume,ret (6)
  - VIX: close ret normalized? Actually VIX series only has close, so we add vix_ret as 2nd VIX feature.

So n_features = 7*6 + 2 = 44.
Check: 7*6=42 + VIX(1) + VIX_ret(1) =44.

This is breaking change — requires retraining MacroForecaster with n_features=44.
"""
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from finetune.item_cache import cached_item

MACRO_SYMBOLS = ['SPY', 'IWM', 'TLT', 'IEF', 'HYG', 'GLD', 'UUP']
WEIGHTS = {'SPY': 0.30, 'IWM': 0.15, 'TLT': -0.10, 'IEF': -0.05, 'HYG': 0.15, 'GLD': 0.10, 'UUP': -0.10}

N_FEATURES_V2 = len(MACRO_SYMBOLS) * 6 + 2  # 44


def _build_macro_window_v2(macro_data, vix_series, common_idx, start_idx, lookback):
    """
    Builds [lookback, 44] tensor.
    For each symbol: 5 OHLCV z-scored per window + return z-scored.
    For VIX: VIX level z-scored + VIX return z-scored.
    Return = pct_change of close, first NaN filled with 0.
    """
    parts = []
    t = common_idx[start_idx]
    end_t = common_idx[start_idx + lookback]
    for sym in MACRO_SYMBOLS:
        df = macro_data[sym].loc[t:end_t].iloc[:-1][['open', 'high', 'low', 'close', 'volume']]
        # OHLCV block
        chunk = (df - df.mean()) / (df.std() + 1e-8)
        parts.append(chunk.values)  # [lookback,5]
        # return block
        ret = macro_data[sym].loc[t:end_t].iloc[:-1]['close'].pct_change().fillna(0)
        # z-score returns over window as well (captures vol regime)
        ret_vals = ret.values.reshape(-1, 1)
        ret_norm = (ret_vals - ret_vals.mean()) / (ret_vals.std() + 1e-8)
        parts.append(ret_norm)  # [lookback,1] per symbol — will interleave, but we concat all at end for simplicity
        # Actually above appends per-symbol returns separately; we will concatenate later as extra columns
        # Simpler: collect returns blocks and concat after OHLCV

    # Rebuild cleanly: collect OHLCV and returns separately then concat
    # For efficiency, redo correctly:
    ohlcv_parts = []
    ret_parts = []
    for sym in MACRO_SYMBOLS:
        df = macro_data[sym].loc[t:end_t].iloc[:-1][['open', 'high', 'low', 'close', 'volume']]
        ohlcv_parts.append(((df - df.mean()) / (df.std() + 1e-8)).values)
        ret = macro_data[sym].loc[t:end_t].iloc[:-1]['close'].pct_change().fillna(0).values.reshape(-1, 1)
        ret_norm = (ret - ret.mean()) / (ret.std() + 1e-8)
        ret_parts.append(ret_norm)

    x_ohlcv = np.concatenate(ohlcv_parts, axis=1)  # [lookback, 35]
    x_ret = np.concatenate(ret_parts, axis=1)  # [lookback, 7]
    x = np.concatenate([x_ohlcv, x_ret], axis=1)  # [lookback, 42]

    vix_window = vix_series.loc[t:end_t].iloc[:-1].values.reshape(-1, 1)
    vix_norm = (vix_window - vix_window.mean()) / (vix_window.std() + 1e-8)
    vix_ret = pd.Series(vix_window.flatten()).pct_change().fillna(0).values.reshape(-1, 1)
    vix_ret_norm = (vix_ret - vix_ret.mean()) / (vix_ret.std() + 1e-8)
    x = np.concatenate([x, vix_norm, vix_ret_norm], axis=1)  # [lookback, 44]

    return torch.tensor(x, dtype=torch.float32)


class MacroDatasetV2(Dataset):
    def __init__(self, data_dict, vix_series, lookback=120, pred_len=8):
        self.data = data_dict
        self.vix = vix_series
        self.lookback = lookback
        self.pred_len = pred_len
        common_idx = self.vix.index
        for sym in MACRO_SYMBOLS:
            common_idx = common_idx.intersection(self.data[sym].index)
        self.common_idx = common_idx.sort_values()
        self.samples = [type('Sample', (), {'end_date': self.common_idx[i + self.lookback + self.pred_len]})() for i in range(len(self.common_idx) - self.lookback - self.pred_len - 1)]

    def __len__(self):
        return len(self.common_idx) - self.lookback - self.pred_len - 1

    def build_sample(self, t_idx):
        t = self.common_idx[t_idx]
        end_t = self.common_idx[t_idx + self.lookback]
        future_end = self.common_idx[t_idx + self.lookback + self.pred_len]
        x = _build_macro_window_v2(self.data, self.vix, self.common_idx, t_idx, self.lookback)
        returns = {}
        for sym in MACRO_SYMBOLS:
            curr = self.data[sym].loc[end_t, 'close']
            fut = self.data[sym].loc[future_end, 'close']
            returns[sym] = (fut / curr) - 1
        y_raw = sum(returns[s] * w for s, w in WEIGHTS.items())
        y = np.tanh(y_raw * 20)
        return x, torch.tensor(y, dtype=torch.float32)

    @cached_item
    def __getitem__(self, idx):
        return self.build_sample(idx)
