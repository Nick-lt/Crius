"""
Precompute Crius signal time series for DT1 validation.
Builds rolling 120d windows from yfinance daily macro data and runs encoder.
Saves to crius_signals.csv: date,signal
Also exposes crius_mult_for(sym, asof_date) for DT1 gate.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import os, pickle, pandas as pd, numpy as np, torch
from datetime import timedelta
import config
from corr_verify import ALPHA, gate_multiplier

# cache file
CACHE_CSV = Path(__file__).resolve().parent / "crius_signals_v2.csv"
_SIGNALS = None
_SIGNALS_DICT = None

def _load_or_build():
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
    # build
    print("[crius_fetch_hist] building signal series (yfinance 5y)...")
    import fetch_data, run_model
    from model.macro_forecaster import MacroForecaster
    from finetune.dataset_macro_v2 import N_FEATURES_V2, _build_macro_window_v2
    # try V3 -> V2 -> V1
    if os.path.exists("outputs/models/macro_forecaster/best_v3_aux.pt"):
        from model.macro_forecaster_aux import MacroForecasterAux as _Enc
        from finetune.dataset_macro_v3 import N_FEATURES_V3, _build_macro_window_v3 as _build_v3
        model_path = "outputs/models/macro_forecaster/best_v3_aux.pt"
        n_feat = N_FEATURES_V3
        build_fn = _build_v3
        print(f"[crius_fetch_hist] using V3 {n_feat} feat {model_path}")
    elif os.path.exists("outputs/models/macro_forecaster/best_v2.pt"):
        model_path = "outputs/models/macro_forecaster/best_v2.pt"
        n_feat = N_FEATURES_V2
        build_fn = _build_macro_window_v2
        print(f"[crius_fetch_hist] using V2 {n_feat} feat {model_path}")
    else:
        model_path = config.MODEL_PATH
        n_feat = 36
        from finetune.dataset_macro import _build_macro_window as _build_v1
        build_fn = _build_v1
        print("[crius_fetch_hist] V1 not found, using V1 36 feat")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if "best_v3" in model_path:
        model = _Enc(n_features=n_feat, lookback=120, pred_len=8)
    else:
        model = MacroForecaster(n_features=n_feat, lookback=120, pred_len=8)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device).eval()

    # fetch 5y macro
    macro_data, vix = fetch_data.fetch_macro_data(lookback_days=1800)
    common_idx = vix.index
    for sym in config.MACRO_SYMBOLS:
        common_idx = common_idx.intersection(macro_data[sym].index)
    common_idx = common_idx.sort_values()
    print(f"[crius_fetch_hist] common {len(common_idx)} days {common_idx[0].date()}->{common_idx[-1].date()}")
    rows=[]
    with torch.no_grad():
        for i in range(120, len(common_idx)):
            end_date = common_idx[i]
            # build window ending at i-1
            start = i-120
            # need to ensure we have data for that window
            try:
                x = build_fn(macro_data, vix, common_idx, start, 120).unsqueeze(0).to(device)
                sig = float(model(x).squeeze().item())
                sig = float(np.clip(sig, -1, 1))
                rows.append((end_date.date(), sig))
            except Exception as e:
                continue
    df = pd.DataFrame(rows, columns=["date","signal"])
    df.to_csv(CACHE_CSV, index=False)
    print(f"[crius_fetch_hist] saved {len(df)} to {CACHE_CSV}")
    _SIGNALS = df
    _SIGNALS_DICT = dict(zip(df["date"].astype(str), df["signal"]))
    return _SIGNALS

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
            _warn_once(f"macro signal is stale (last {last}). Delete {CACHE_CSV.name} to rebuild")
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
    3. Direction: the stock's own predicted return must be >= thr.
    4. Size: base * (0.7 + 0.3 |corr|).

    No data for the date -> base (fail-open, as before), but with a warning.
    """
    sig = _signal_for_date(asof_date)
    base = 0.0 if sig < -0.20 else (0.5 if sig < 0.20 else 1.0)
    if base == 0.0:
        return 0.0

    pred = _lookup(_cache("micro_cache_v2.pkl"), sym, asof_date)
    pred = None if pred is None else float(pred)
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
