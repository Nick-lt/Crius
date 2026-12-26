"""Build per-(micro, date) rolling 60d correlations vs 8 macro anchors, with p-values."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import datetime as dt
import pickle, numpy as np
import fetch_data, config
from corr_verify import ALPHA, CORR_THR, WINDOW, returns_frame, verify_link

START = dt.date(2024, 1, 1)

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

macro_rets = returns_frame({s: macro_data[s] for s in config.MACRO_SYMBOLS}, common_idx)
micro_rets = returns_frame(micro_data, common_idx)

# Every date with a full window, up to the latest bar. (A hard-coded end date used
# to leave the gate silently open for everything after it.)
corr_cache, p_cache = {}, {}   # (sym, date) -> {anchor: r}   and   -> p-value
for pos in range(WINDOW + 1, len(common_idx) + 1):
    d = common_idx[pos - 1].date()
    if d < START:
        continue
    block = macro_rets.iloc[pos - WINDOW:pos]
    for sym in micro_rets:
        v = verify_link(micro_rets[sym].iloc[pos - WINDOW:pos], block)
        if v.anchor is not None:
            corr_cache[(sym, d)], p_cache[(sym, d)] = v.corrs, v.p_value

for name, obj in (("corr_cache_v3.pkl", corr_cache), ("corr_pvalues_v1.pkl", p_cache)):
    with open(Path(__file__).resolve().parent / name, "wb") as f:
        pickle.dump(obj, f)
print(f"saved {len(corr_cache)} entries, last date {max(d for _, d in corr_cache)}")

for sym in micro_rets:
    keys = [k for k in corr_cache if k[0] == sym]
    best = np.array([max(map(abs, corr_cache[k].values())) for k in keys])
    ok = np.array([p_cache[k] <= ALPHA for k in keys]) & (best >= CORR_THR)
    print(f"{sym:5} max|corr| avg {best.mean():.2f}  old gate {np.mean(best >= CORR_THR)*100:5.1f}%"
          f"  verified {ok.mean()*100:5.1f}%")
