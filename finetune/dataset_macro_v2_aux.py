"""Dataset V2 with auxiliary SPY/IWM direction labels for macro-head."""
import torch, numpy as np, pandas as pd
from torch.utils.data import Dataset
from finetune.item_cache import cached_item
from .dataset_macro_v2 import N_FEATURES_V2, _build_macro_window_v2, MACRO_SYMBOLS, WEIGHTS

class MacroDatasetV2Aux(Dataset):
    def __init__(self, data_dict, vix_series, lookback=120, pred_len=8):
        self.data=data_dict; self.vix=vix_series; self.lookback=lookback; self.pred_len=pred_len
        common=vix_series.index
        for s in MACRO_SYMBOLS: common=common.intersection(data_dict[s].index)
        self.common_idx=common.sort_values()
        self.samples=[None]* (len(self.common_idx)-lookback-pred_len-1)
    def __len__(self): return len(self.common_idx)-self.lookback-self.pred_len-1
    @cached_item
    def __getitem__(self, idx):
        t_idx=idx
        t=self.common_idx[t_idx]; end_t=self.common_idx[t_idx+self.lookback]; fut=self.common_idx[t_idx+self.lookback+self.pred_len]
        x=_build_macro_window_v2(self.data, self.vix, self.common_idx, t_idx, self.lookback)
        # main signal (weighted)
        rets={s: (self.data[s].loc[fut,'close']/self.data[s].loc[end_t,'close']-1) for s in MACRO_SYMBOLS}
        y_raw=sum(rets[s]*w for s,w in WEIGHTS.items()); y=np.tanh(y_raw*20)
        # aux: SPY dir, IWM dir (1 if up)
        y_spy = 1.0 if rets['SPY']>0 else 0.0
        y_iwm = 1.0 if rets['IWM']>0 else 0.0
        return x, torch.tensor(y, dtype=torch.float32), torch.tensor([y_spy, y_iwm], dtype=torch.float32)
