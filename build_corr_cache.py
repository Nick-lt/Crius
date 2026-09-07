"""Build per-(micro, date) rolling 60d correlations vs 8 macro anchors."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pickle, pandas as pd, numpy as np
import fetch_data, config

print("Fetching macro + micro (1800d)...")
macro_data, vix = fetch_data.fetch_macro_data(lookback_days=1800)
common_idx = vix.index
for s in config.MACRO_SYMBOLS:
    common_idx = common_idx.intersection(macro_data[s].index)
common_idx = common_idx.sort_values()
print(f"common {len(common_idx)} {common_idx[0].date()}->{common_idx[-1].date()}")

micro_data = {s: fetch_data.fetch_micro_data(s, lookback_days=1800) for s in config.MICRO_SYMBOLS}
micro_data = {k:v for k,v in micro_data.items() if len(v)>60}
print(f"micro {list(micro_data.keys())}")

# daily returns aligned to common_idx
macro_rets = {}
for s in config.MACRO_SYMBOLS:
    macro_rets[s] = macro_data[s].loc[common_idx]['close'].pct_change()

micro_rets = {}
for s, df in micro_data.items():
    # align to common_idx (inner)
    ser = df['close'].pct_change()
    # reindex to common_idx, keep NaN for missing?
    micro_rets[s] = ser.reindex(common_idx)

# rolling 60d corr per (sym, date, macro) -> corr
import datetime as _dt
dates = [d for d in common_idx.date if _dt.date(2024,1,1) <= d <= _dt.date(2026,8,21)]
# restrict to where rolling window exists
dates = [d for d in dates if common_idx.get_loc(pd.Timestamp(d)) >= 60]

corr_cache = {}  # (sym, date) -> {macro: corr}
window=60
for sym in micro_data.keys():
    mr = micro_rets[sym]
    for d in dates:
        pos = common_idx.get_loc(pd.Timestamp(d))
        lo = pos - window + 1
        hi = pos + 1  # exclusive, includes d
        # slice
        a = mr.iloc[lo:hi].values
        # need at least 20 non-NaN
        out = {}
        for macro_sym, macro_ser in macro_rets.items():
            b = macro_ser.iloc[lo:hi].values
            # mask NaNs
            mask = ~(np.isnan(a) | np.isnan(b))
            if mask.sum() < 20:
                corr = 0.0
            else:
                av = a[mask]; bv = b[mask]
                if av.std() < 1e-8 or bv.std() < 1e-8:
                    corr = 0.0
                else:
                    corr = float(np.corrcoef(av, bv)[0,1])
                    if np.isnan(corr): corr = 0.0
                    corr = float(np.clip(corr, -1, 1))
            out[macro_sym] = corr
        corr_cache[(sym, d)] = out

print(f"corr_cache {len(corr_cache)} entries (should be {len(micro_data)*len(dates)})")
# stats
all_corrs = []
for v in corr_cache.values():
    all_corrs.extend([abs(x) for x in v.values()])
all_corrs = np.array(all_corrs)
print(f"|corr| mean {all_corrs.mean():.2f} p50 {np.median(all_corrs):.2f} >0.25 {(all_corrs>0.25).mean()*100:.1f}% >0.40 {(all_corrs>0.40).mean()*100:.1f}%")
# per macro best
for macro_sym in config.MACRO_SYMBOLS:
    vals = [abs(v[macro_sym]) for v in corr_cache.values()]
    print(f" {macro_sym:4} mean|corr| {np.mean(vals):.2f} >0.25 {np.mean(np.array(vals)>0.25)*100:.0f}%")

with open("corr_cache_v3.pkl","wb") as f:
    pickle.dump(corr_cache, f)
print("saved corr_cache_v3.pkl ->", Path("corr_cache_v3.pkl").stat().st_size)

# also quick admission sanity per sym (max |corr| per date averaged)
for sym in micro_data.keys():
    maxcs = [max(abs(x) for x in corr_cache[(sym,d)].values()) for d in dates]
    print(f"{sym:5} max|corr| avg {np.mean(maxcs):.2f} min {np.min(maxcs):.2f} -> {'OFTEN ADMITTED' if np.mean(np.array(maxcs)>0.25)>0.5 else 'OFTEN REJECTED'}")
