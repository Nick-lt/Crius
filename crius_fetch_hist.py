"""
Precompute Crius signal time series for DT1 validation.
Reads the out-of-sample signals written by build_forecast_cache.py (and runs it once
if they are missing).
Also exposes crius_mult_for(sym, asof_date) for DT1 gate.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pickle, pandas as pd
from datetime import timedelta
from corr_verify import ALPHA, gate_multiplier

# cache file
CACHE_CSV = Path(__file__).resolve().parent / "crius_signals_v4.csv"
_SIGNALS = None
_SIGNALS_DICT = None

def _load_or_build(_built=False):
    global _SIGNALS, _SIGNALS_DICT
    if _SIGNALS is not None:
        return _SIGNALS
    if CACHE_CSV.exists():
        try:
            df = pd.read_csv(CACHE_CSV, parse_dates=["date"])
            df["date"] = pd.to_datetime(df["date"]).dt.date
            _SIGNALS = df
            _SIGNALS_DICT = dict(zip(df["date"].astype(str), df["signal"]))
            print(f"[crius_fetch_hist] loaded {len(df)} signals from {CACHE_CSV.name}")
            return _SIGNALS
        except Exception as e:
            print(f"[crius_fetch_hist] cache load failed {e}, rebuilding")
    if _built:
        raise RuntimeError(f"cannot read {CACHE_CSV}")
    import build_forecast_cache
    build_forecast_cache.build()
    return _load_or_build(_built=True)

def _signal_for_date(d):
    _load_or_build()
    # nearest prior date <= d
    s = str(d)
    if s in _SIGNALS_DICT:
        return _SIGNALS_DICT[s]
    # find closest earlier
    df = _SIGNALS
    mask = df["date"].astype(str) <= s
    if mask.any():
        last = df.loc[mask, "date"].iloc[-1]
        if (pd.Timestamp(s) - pd.Timestamp(last)).days > 5:
            _warn_once(f"macro signal is stale (last {last}). Run build_forecast_cache.py")
        return float(df.loc[mask, "signal"].iloc[-1])
    return 0.0

_CACHES = {}
_WARNED = set()


def _warn_once(msg):
    if msg not in _WARNED:
        _WARNED.add(msg)
        print(f"[crius gate] WARNING: {msg}")


def _cache(name):
    if name not in _CACHES:
        path = Path(__file__).resolve().parent / name
        if path.exists():
            with open(path, "rb") as f:
                _CACHES[name] = pickle.load(f)
        else:
            _CACHES[name] = {}
            _warn_once(f"{name} missing, that part of the gate is OFF")
    return _CACHES[name]


def _lookup(cache, sym, asof_date, max_age_days=5):
    """Entry for asof_date, or the latest one before it (weekend, holiday)."""
    for back in range(max_age_days + 1):
        hit = cache.get((sym, asof_date - timedelta(days=back)))
        if hit is not None:
            return hit
    return None


def crius_mult_for(sym: str, asof_date, thr=0.012, conf_thr=0.60, corr_thr=0.25,
                   alpha=ALPHA):
    """
    Long-only size multiplier for (sym, date).

    1. Macro regime sets the base: bear 0, neutral 0.5, bull 1.
    2. Link: the largest |60d corr| over 8 anchors must reach corr_thr AND have a
       family-wise p-value <= alpha (sign-flip test, see corr_verify.py).
    3. Direction: the stock's own predicted return must be >= thr. Skipped, with a
       warning, when the model has no usable signal: "I don't know" is not "down".
    4. Size: base * (0.7 + 0.3 |corr|).

    No data for the date -> base (fail-open, as before), but with a warning.
    """
    sig = _signal_for_date(asof_date)
    base = 0.0 if sig < -0.20 else (0.5 if sig < 0.20 else 1.0)
    if base == 0.0:
        return 0.0

    pred = _lookup(_cache("micro_cache_v4.pkl"), sym, asof_date)
    pred = None if pred is None else float(pred)
    if pred is None:
        _warn_once("no usable stock forecast: direction NOT checked, size comes from "
                   "the macro regime and the correlation only")
    corrs = _lookup(_cache("corr_cache_v3.pkl"), sym, asof_date)
    if corrs is None:
        _warn_once(f"no correlations for {sym} near {asof_date}: link not checked. "
                   "Run build_corr_cache.py")
        return 0.0 if pred is not None and pred < thr else base

    corr = float(max(corrs.values(), key=abs))
    p_value = _lookup(_cache("corr_pvalues_v1.pkl"), sym, asof_date)
    admitted = abs(corr) >= corr_thr and (p_value is None or p_value <= alpha)
    return gate_multiplier(pred, corr, admitted, base, thr)

if __name__ == "__main__":
    _load_or_build()
    df = _SIGNALS
    print(df.tail())
    print(f"bull {(df.signal>0.2).mean()*100:.1f}% bear {(df.signal<-0.2).mean()*100:.1f}% neutral {((df.signal>=-0.2)&(df.signal<=0.2)).mean()*100:.1f}%")
