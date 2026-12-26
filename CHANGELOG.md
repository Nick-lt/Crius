# Changelog

## [V4] — 2026-12-26 — ridge regression replaces the Transformer

### Changed
- `forecaster.py` + `model/ridge.py` now drive the CLI, API, app, `crius_risk` and the DT1 gate. Train with
  `python finetune/train_ridge.py`. Old checkpoints are no longer read.
- The model says whether it has a usable signal (`informed`, `pred_informed`). If not, its forecast is the long-run
  average, and neither the gate nor `crius_risk` treats it as a direction. **On current data it never has one**, so
  the macro regime is always neutral: `crius_risk` gives 0.375 size, the gate 0.39-0.5 for verified links, else 0.
- `crius_signals_v4.csv` and `micro_cache_v4.pkl` replace the v2 files. `build_forecast_cache.py` writes both (nothing in
  the repo could build the old micro cache). An entry dated d uses only data from before d.
- `backtest.py` scores the model in use, refitted quarterly on past data. `--mse` is gone, `--start` is new.
- `CriusRisk.evaluate_for_tensor(tensor, ...)` → `evaluate_data(symbol, macro_data, vix, micro_df)`; `use_multi` is gone.
- `pred_dist` no longer has `samples`; `pred_confidence` is None when there is no usable signal.

## [V3.1] — 2026-12-26 — correlation verification


### Fixed
- Gate went long on predicted falls when the strongest anchor correlation was negative (`corr × pred > 0`).
- Gate admitted 45% of pure noise; it now also needs a family-wise p-value ≤ 0.05.
- Correlation cache stopped at a hard-coded 2026-08-21, after which the gate silently let everything through.
- Encoder early-stopped on the heads' test set. All trainers now share `finetune/splits.py`.
- `backtest_crius_rider.py` and `sweep_params.py` fed 41 features to a 36-feature model and hid the error, so
  the Crius signal was always 0. Sharpe was also overstated by √3 (3-day steps annualised as daily).
- `sweep_params.py` correlated price levels instead of returns, and tuned on training dates.
- V3 graph head used raw returns as logits, which inflated `pred_8d`; the 0.012 threshold did not mean 1.2%.
- `crius_risk`: a strongly negative 1-day forecast raised long size instead of blocking it.
- App labelled V1 output as V3, and judged admission on the full history instead of 60 days.

### Added
- `verify_correlations.py`, `walk_forward.py`, `corr_verify.py`, `eval_stats.py`, 18 tests.

- Macro datasets build each window once instead of once per epoch.

### Why the Transformer had to go: it is too big for the data
Retrained on 2017-12..2026-12, both encoders beat a constant forecast on validation but lose to it on
the untouched test block (MSE ratio 1.03 for V1, 1.12 for V3); so do all stock heads (1.04-1.12).
This is not only a lack of signal: on three simulated markets with a strong, known trend the V3 recipe
scored 0.97, 1.55 and 1.04, a plain ridge 0.63, 1.03 and 0.54. A higher learning rate and simpler inputs did not help.

### Withdrawn
- V3 hit rates below (56.8%, 59.2%, IYT, CRM): 54% of that sample was training data. Out of sample V3 hits 51.2%, always-up 52.8%.

### Changed
- `backtest.py --purged` is gone: the split is always purged.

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


