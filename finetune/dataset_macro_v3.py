"""Dataset V3 — 50 macro feats + 8 rolling corr feats = 58, balanced (60d window, nie za losowo)."""
import torch, numpy as np, pandas as pd
from torch.utils.data import Dataset
from finetune.item_cache import cached_item

MACRO_SYMBOLS = ['SPY','IWM','TLT','IEF','HYG','GLD','UUP','XLE']
WEIGHTS = {'SPY':0.30,'IWM':0.15,'TLT':-0.10,'IEF':-0.05,'HYG':0.15,'GLD':0.10,'UUP':-0.10,'XLE':0.08}
N_FEATURES_V3 = 58  # 8*6=48 OHLCV+ret (42+6? actually 8*6=48) +2 VIX +8 corr =58
# 8 symbols *6 =48, + VIX 2 =50, +8 corr =58

_GLOBAL_CORR_CACHE = {}
def _get_global_corr(macro_data, common_idx, corr_window=60):
    # length alone is not enough: the same-length window one day later would hit stale data
    key = (common_idx[0], common_idx[-1], len(common_idx), corr_window,
           tuple(float(macro_data[s]['close'].loc[common_idx].sum()) for s in MACRO_SYMBOLS))
    if key in _GLOBAL_CORR_CACHE:
        return _GLOBAL_CORR_CACHE[key]
    # raw daily returns aligned to common_idx
    import pandas as pd
    rets = {}
    for sym in MACRO_SYMBOLS:
        rets[sym] = macro_data[sym].loc[common_idx]['close'].pct_change().fillna(0)
    df = pd.DataFrame(rets, index=common_idx)
    # rolling 60d corr vs SPY, soft *0.7, not too rigid, not too noisy
    corr_df = pd.DataFrame(index=common_idx, dtype=float)
    spy = df['SPY']
    for sym in MACRO_SYMBOLS:
        if sym == 'SPY':
            corr_df[sym] = 1.0
        else:
            # pandas rolling corr needs pair; use rolling window
            corr = df[sym].rolling(corr_window, min_periods=20).corr(spy)
            corr = corr.fillna(0).clip(-1, 1) * 0.7
            corr_df[sym] = corr
    _GLOBAL_CORR_CACHE[key] = corr_df
    return corr_df

def _build_macro_window_v3(macro_data, vix_series, common_idx, start_idx, lookback, corr_window=60):
    # 1) base 50 feats (same as V2 but 8 symbols)
    ohlcv_parts=[]; ret_parts=[]
    t=common_idx[start_idx]; end_t=common_idx[start_idx+lookback]
    for sym in MACRO_SYMBOLS:
        df=macro_data[sym].loc[t:end_t].iloc[:-1][['open','high','low','close','volume']]
        ohlcv_parts.append(((df-df.mean())/(df.std()+1e-8)).values)
        ret=macro_data[sym].loc[t:end_t].iloc[:-1]['close'].pct_change().fillna(0).values.reshape(-1,1)
        ret_parts.append((ret-ret.mean())/(ret.std()+1e-8))
    x_ohlcv=np.concatenate(ohlcv_parts, axis=1)  # [L,40] actually 8*5=40
    x_ret=np.concatenate(ret_parts, axis=1)      # [L,8]
    x_base=np.concatenate([x_ohlcv, x_ret], axis=1)  # [L,48]
    vix_w=vix_series.loc[t:end_t].iloc[:-1].values.reshape(-1,1)
    vix_n=(vix_w-vix_w.mean())/(vix_w.std()+1e-8)
    vix_ret=pd.Series(vix_w.flatten()).pct_change().fillna(0).values.reshape(-1,1)
    vix_ret_n=(vix_ret-vix_ret.mean())/(vix_ret.std()+1e-8)
    x_base=np.concatenate([x_base, vix_n, vix_ret_n], axis=1)  # [L,50]
    # 2) corr feats — fast: slice from precomputed global rolling corr (60d, soft 0.7)
    corr_df = _get_global_corr(macro_data, common_idx, corr_window)
    # window corresponds to common_idx[start_idx : start_idx+lookback]
    corr_slice = corr_df.iloc[start_idx:start_idx+lookback].values  # [L,8]
    # if cache still building (edge), fallback to zeros
    if corr_slice.shape[0] != lookback:
        corr_slice = np.zeros((lookback, len(MACRO_SYMBOLS)), dtype=np.float32)
    x=np.concatenate([x_base, corr_slice.astype(np.float32)], axis=1)  # [L,58]
    return torch.tensor(x, dtype=torch.float32)

def admission_corr(micro_ret_series, macro_ret_dict, window=60, thr=0.25):
    """Check if small symbol is correlated enough with any large — for admission gate."""
    # micro_ret_series: pd.Series of micro close pct_change
    # macro_ret_dict: dict sym->ret series
    best=0; best_sym=None
    for sym, mr in macro_ret_dict.items():
        # align
        common=micro_ret_series.index.intersection(mr.index)
        if len(common)<window: continue
        a=micro_ret_series.loc[common].tail(window).values
        b=mr.loc[common].tail(window).values
        if a.std()<1e-8 or b.std()<1e-8: continue
        corr=np.corrcoef(a,b)[0,1]
        if abs(corr) > abs(best):
            best=corr; best_sym=sym
    return best, best_sym, abs(best) >= thr

class MacroDatasetV3(Dataset):
    def __init__(self, data_dict, vix_series, lookback=120, pred_len=8):
        self.data=data_dict; self.vix=vix_series; self.lookback=lookback; self.pred_len=pred_len
        common=vix_series.index
        for s in MACRO_SYMBOLS: common=common.intersection(data_dict[s].index)
        self.common_idx=common.sort_values()
    def __len__(self): return len(self.common_idx)-self.lookback-self.pred_len-1
    @cached_item
    def __getitem__(self, idx):
        t_idx=idx; end_t=self.common_idx[t_idx+self.lookback]; fut=self.common_idx[t_idx+self.lookback+self.pred_len]
        x=_build_macro_window_v3(self.data, self.vix, self.common_idx, t_idx, self.lookback)
        rets={s: (self.data[s].loc[fut,'close']/self.data[s].loc[end_t,'close']-1) for s in MACRO_SYMBOLS}
        y_raw=sum(rets[s]*w for s,w in WEIGHTS.items()); y=np.tanh(y_raw*20)
        # aux SPY/IWM dir
        y_aux=np.array([1.0 if rets['SPY']>0 else 0.0, 1.0 if rets['IWM']>0 else 0.0], dtype=np.float32)
        return x, torch.tensor(y, dtype=torch.float32), torch.tensor(y_aux, dtype=torch.float32)
