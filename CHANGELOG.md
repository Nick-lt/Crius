# Changelog

## [V3] — 2026-09-07 — 58-feat + dynamic correlation gate + Linear UI

### Macro
- 7 → 8 anchors: `+ XLE` (Energy). `config.MACRO_SYMBOLS` = SPY/IWM/TLT/IEF/HYG/GLD/UUP/XLE.
- Features: 50 macro (8×6 OHLCV+ret + VIX 2) + 8× rolling 60d corr vs SPY ×0.7 soft = **58** (`finetune/dataset_macro_v3.py`, `N_FEATURES_V3=58`). 60d smooths noise, ×0.7 averts rigidity.

### Encoder
- `MacroForecasterAux` (164k, `model/macro_forecaster_aux.py`): MSELoss + 0.3× BCE SPY dir + 0.2× BCE IWM dir. `best_v3_aux.pt` (665K, val 0.20989 vs V2 0.21004).

### Micro / cross-symbol
- `XYZ → IYT` (Transport) + `SECTOR_MAP`.
- `StockHeadGraph` (30k, `model/stock_head_graph.py`): cross-attention 18×18, time-major split (honest, no leakage). `graph_v3_aux.pt`.

### Dynamic correlation gate
- `build_corr_cache.py` → `corr_cache_v3.pkl` (11 916 entries, per `(micro, date)` 60d rolling vs 8 anchors).
- Stats: |corr| mean 0.26, >0.25 42.4%; SPY mean|corr| 0.51 (86% >0.25), XLE 0.21 (30%).
- `crius_fetch_hist.crius_mult_for(sym, date, thr=0.012, corr_thr=0.25)`: `max|corr|<0.25 → veto (0)`, else `score=best_corr×pred_8d` → `>0` scales `base×(0.7+0.3|corr|)`, `≤0` veto. Not fixed correlations — dynamic per `(sym,date)`.

### DT1
- `daytrader_1.py`: `DT1_CORR_THR=0.25` env (default), `crius_gate` → `crius_mult_for(..., corr_thr)`. `DT1_CRIUS_VETO=0` OFF fail-open.

### Estetyka
- `visualize.py`: Linear palette (#08090a, #5e6ad2/#7170ff), pill badges, 200dpi.
- `app.py`: Streamlit Linear — Inter/JetBrains Mono, cards, metrics VIX/pred/top corr, expander `ADMITTED/REJECTED (thr 0.25)` + `score=corr×pred`.

### Backtest
- V3 (2024-01→2026-08, 11 916 pairs, 8D, time-major): overall 56.8% (+1.0 vs V2), thr 0.012 → 59.2% (+2.2), IYT 52.7%→55.9%, CRM 45.6%→62.8%.
- Admission: `IYT 0.61 OK / NVDA 0.60 OK / JPM 0.26 OK` vs `GME 0.09 REJECT / AMC 0.22 REJECT / UNH 0.25 borderline` — balanced.

### Repo
- `.gitignore`: `outputs/`, `*.pkl`, `crius_signals_v2.csv` — models/caches via Release, not repo.
- `.git` was corrupt (`bad tree object HEAD`); re-init required.


