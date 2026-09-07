"""
Precompute Crius signal time series for DT1 validation.
Builds rolling 120d windows from yfinance daily macro data and runs encoder.
Saves to crius_signals.csv: date,signal
Also exposes crius_mult_for(sym, asof_date) for DT1 gate.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import os, pandas as pd, numpy as np, torch
import config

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
        return float(df.loc[mask, "signal"].iloc[-1])
    return 0.0

def crius_mult_for(sym: str, asof_date, thr=0.012, conf_thr=0.60, corr_thr=0.25):
    """
    Dynamic gate: jeśli |korelacja 60d vs dowolny duży anchor| < corr_thr -> veto (odrzucamy).
    W przeciwnym razie: signed_score = best_corr * pred_8d, pozytywny -> skaluj base, negatywny -> veto.
    Nie stałe korelacje — rolling 60d per (sym, date) z corr_cache_v3.pkl.
    """
    sig = _signal_for_date(asof_date)
    if sig < -0.20:
        base = 0.0
    elif sig < 0.20:
        base = 0.5
    else:
        base = 1.0
    if base == 0.0:
        return 0.0
    try:
        import pickle
        # corr cache (per micro vs 8 macro, 60d rolling) + micro pred cache
        corr_path = Path(__file__).resolve().parent / "corr_cache_v3.pkl"
        micro_path = Path(__file__).resolve().parent / "micro_cache_v2.pkl"
        global _MICRO_CACHE, _CORR_CACHE
        try:
            _MICRO_CACHE
        except NameError:
            _MICRO_CACHE = pickle.load(open(micro_path,"rb")) if micro_path.exists() else {}
        try:
            _CORR_CACHE
        except NameError:
            _CORR_CACHE = pickle.load(open(corr_path,"rb")) if corr_path.exists() else {}
        key = (sym, asof_date)
        pred = _MICRO_CACHE.get(key, None)
        corr_dict = _CORR_CACHE.get(key, None)
        # 1) dynamic correlation gate
        if corr_dict is not None:
            best_macro, best_corr = max(corr_dict.items(), key=lambda kv: abs(kv[1]))
            if abs(float(best_corr)) < corr_thr:
                return 0.0  # poniżej progu — odrzucamy dla danego indeksu
            # 2) signed score: korelacja * pred -> pozytywny/negatywny dla kupna
            if pred is not None:
                # słaby pred -> veto (jak wcześniej)
                if abs(float(pred)) < thr:
                    return 0.0
                score = float(best_corr) * float(pred)
                if score <= 0:
                    return 0.0  # negatywny score dla longa -> veto
                # pozytywny score -> skaluj base siłą korelacji (0.7..1.0 * base)
                return float(base * (0.7 + 0.3 * abs(float(best_corr))))
            else:
                # brak pred, ale korelacja OK -> zwróć base skalowane korelacją
                return float(base * (0.7 + 0.3 * abs(float(best_corr))))
        # fallback: brak corr_cache -> stary gate |pred|>thr
        if pred is not None and abs(float(pred)) < thr:
            return 0.0
    except Exception:
        pass
    return base

if __name__ == "__main__":
    _load_or_build()
    df = _SIGNALS
    print(df.tail())
    print(f"bull {(df.signal>0.2).mean()*100:.1f}% bear {(df.signal<-0.2).mean()*100:.1f}% neutral {((df.signal>=-0.2)&(df.signal<=0.2)).mean()*100:.1f}%")
