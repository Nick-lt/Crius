# AGENTS.md — Crius Macro/Micro Forecaster

## Project Overview
Python project for live macro/micro market visualization. Fetches live data via yfinance, runs a trained PyTorch Transformer model (MacroForecaster) for a macro signal [-1, +1], then generates two charts:
1. Macro overview (z-score normalized OHLCV for 7 macro symbols + VIX)
2. Micro projection (historical + signal-informed momentum projection for a single stock)

Two modes via `config.MODE`:
- `"standalone"` — `python main.py` runs interactive CLI
- `"support"` — `from main import get_signal, get_charts, get_full_analysis` for library use (matplotlib headless)

## Key Commands
```bash
# Install deps
pip install -r requirements.txt

# Train the macro forecaster (must run first)
python finetune/train_macro_forecaster.py

# Train stock multi-task head (requires macro forecaster trained)
python finetune/train_stock_heads.py

# Run standalone visualizer (config.MODE = "standalone")
python main.py

# Use as library (config.MODE = "support")
python -c "from main import get_signal; print(get_signal())"
```

## Required Order
1. `pip install -r requirements.txt` (torch, yfinance, pandas, numpy, matplotlib, streamlit)
2. `python finetune/train_macro_forecaster.py` — trains `outputs/models/macro_forecaster/best.pt`
3. `python main.py` — runs visualizer (or import in support mode)

## Architecture & Entry Points
```
main.py                 # CLI entry (standalone) OR library re-export (support)
support_api.py          # Library API: get_signal(), get_charts(), get_full_analysis()
run_model.py            # Model loading + feature tensor building + inference
fetch_data.py           # yfinance fetch for macro (7 symbols + VIX) + micro (1 symbol)
project_micro.py        # Naive momentum projection nudged by macro signal
visualize.py            # Matplotlib charts → outputs/charts/
model/macro_forecaster.py  # Transformer encoder → scalar signal [-1, +1]
model/stock_head.py     # Multi-task head: per-stock embedding + shared MLP
finetune/dataset_macro.py  # Training dataset: per-window per-symbol z-score norm
finetune/train_macro_forecaster.py  # Training loop (time-split, early stopping)
finetune/train_stock_heads.py       # StockHead training (frozen encoder, hybrid MSE+BCE loss)
config.py               # Central config (MODE, symbols, paths, thresholds)
backtest.py             # Trained V1 checkpoint on the untouched last block
walk_forward.py         # Retrains V3 per fold vs baselines: the honest score
verify_correlations.py  # Correlation audit, no model needed
corr_verify.py          # Statistics of links + gate_multiplier()
eval_stats.py           # Date-block bootstrap, skill, Sharpe
market_data.py          # Cached full history for the studies
finetune/splits.py      # The one train/val/test split
```

## Critical Config (config.py)
- `MODE = "standalone" | "support"` — controls CLI vs library behavior
- `LOOKBACK = 120` — **must match training** (finetune/dataset_macro.py, train_macro_forecaster.py)
- `PRED_LEN = 8` — prediction horizon (training target window)
- `MODEL_PATH = "outputs/models/macro_forecaster/best.pt"` — trained checkpoint
- `MACRO_SYMBOLS` — 8 anchors (7 below + XLE) for correlations, charts and V3. The V1 encoder uses only the first 7, `finetune/dataset_macro.py:MACRO_SYMBOLS` = SPY, IWM, TLT, IEF, HYG, GLD, UUP; UVXY removed (redundant with VIX), IEF/HYG added for yield curve + credit, UUP (DXY proxy ETF) for dollar
- `MICRO_SYMBOLS` — 18 tickers for micro selection + training labels

## Critical Training/Inference Parity
`run_model.build_feature_tensor()` **must exactly replicate** `finetune/dataset_macro.py:MacroDataset.build_sample()`:
- Per-symbol, per-window z-score normalization (mean/std per symbol per window)
- Feature order: 7 symbols × 5 OHLCV = 35 features + VIX as 36th feature
- Feature order defined in `finetune/dataset_macro.py:MACRO_SYMBOLS` (imported in run_model.py)
- Lookback window = last `LOOKBACK` trading days (default 120)
- Z-score normalization uses mean/std of the window itself (lookback timesteps). This does NOT leak future info because the prediction target is a future return beyond the window. Train/val time-split ensures no temporal leakage from overlapping windows.

Training uses time-split (not random) to avoid leakage from overlapping windows.

## Model Architecture (model/macro_forecaster.py)
`MacroForecaster(n_features=36, lookback=120, pred_len=8, d_model=64, nhead=4, num_layers=3)`
- Input projection → learned positional embedding → TransformerEncoder (batch_first)
- Mean-pool over time → MLP head (Linear → GELU → Dropout → Linear) → Tanh → scalar [-1, +1]

## Data Flow (Standalone CLI)
```
main.py:run_cli()
  → fetch_data.fetch_macro_data()  → {7 symbols: OHLCV}, VIX series
  → fetch_data.fetch_micro_data()  → 1 symbol OHLCV
  → run_model.build_feature_tensor() → [1, 120, 36] tensor
  → run_model.load_model() → MacroForecaster
  → run_model.predict_signal() → signal ∈ [-1, +1]
  → project_micro.project_trajectory() → projected prices (momentum + signal*vol*scaling)
  → visualize.plot_macro_overview() → outputs/charts/macro_overview.png
  → visualize.plot_micro_projection() → outputs/charts/{symbol}_projection.png
```

## Data Flow (Support Mode)
```python
from main import get_signal, get_charts, get_full_analysis
signal = get_signal()                      # float ∈ [-1, +1]
macro_path, micro_path = get_charts("NVDA")  # generates & saves both charts
analysis = get_full_analysis("NVDA")       # dict with signal, label, charts, vix, projections
```

## Model Checkpoint
- MacroForecaster: `config.MODEL_PATH` → `outputs/models/macro_forecaster/best.pt`
- StockHead (default, hit-rate-optimized): `config.STOCK_HEAD_PATH` → `outputs/models/stock_heads/best_hit.pt`
- StockHead (MSE-optimal): `outputs/models/stock_heads/best.pt`
- Both StockHead checkpoints share the same architecture; tradeoff is MSE vs hit rate
- Must exist before running visualizer (train first!)
- `run_model.load_model()` exits cleanly with message if missing

## Key Files to Understand for Changes
| Change | Files to Check |
|--------|----------------|
| Add/change macro symbols | `config.py`, `finetune/dataset_macro.py`, `run_model.py` |
| Change lookback/pred_len | `config.py`, `finetune/train_macro_forecaster.py`, `run_model.py` |
| Modify model architecture | `model/macro_forecaster.py`, `finetune/train_macro_forecaster.py` |
| Change projection logic | `project_micro.py`, `config.py` (PROJECTION_SCALING_FACTOR) |
| Change chart styling | `visualize.py`, `config.py` (thresholds, colors) |
| Add micro symbols | `config.py` (MICRO_SYMBOLS) |

## Requirements
```
torch
yfinance
pandas
numpy
matplotlib
streamlit
```
Python 3.10+ recommended. CUDA optional (auto-detected).

## Common Issues
- **Model not found**: Run `python finetune/train_macro_forecaster.py` first
- **Not enough overlapping history**: Increase `TRAIN_LOOKBACK_DAYS` in train script or reduce `LOOKBACK` in config (must match!)
- **yfinance rate limits**: `fetch_data._period_for()` requests 1.5× lookback days as buffer
- **Headless environments**: Set `config.MODE = "support"` (sets matplotlib Agg backend)
- **Feature mismatch**: build V1 tensors with `run_model.build_feature_tensor()` only, never by looping over `config.MACRO_SYMBOLS` (8 symbols = 41 features, model expects 36); changing symbols requires retraining
- **New training after symbol change**: Changing `MACRO_SYMBOLS` changes `n_features` (7*5+1=36), which is baked into the model architecture. The old checkpoint will be incompatible — must retrain.

## Results: read before quoting any number
See README "Results". No model here has a proven out-of-sample edge. Do not quote the old 55.6% / 56.8% /
59.2% hit rates: they came from periods the models had trained or early-stopped on.

Rules for any new claim:
- Split with `finetune/splits.py` only (by date, purged, shared by encoder and heads). Never early-stop on test.
- Report with `eval_stats.evaluate_predictions`: `skill` and its interval, next to always-up. Never use a
  per-sample binomial/Wilson interval: 8-day windows on 18 co-moving stocks are not independent.
- Test correlations with `corr_verify.py`. A same-day correlation is not a forecast; only `lead_lag()` tests that.
- Validate a new statistic on data with no effect first. (Circular-shift p-values gave 16% false hits here.)
- `pred` is the stock's own return. Its sign is the direction; never multiply it by an anchor correlation.

## Testing / Verification
Formal tests (run from repo root):
```bash
python -m pytest tests
```
Covers (`test_parity.py`; see also `test_corr_verify.py` for the statistics and `test_pipeline.py` for splits, gate and look-ahead):
- Feature tensor parity: `build_feature_tensor()` vs `MacroDataset.build_sample()` produce identical tensors for same input window
- Tensor shape: output is `[1, lookback, 36]`
- Feature order: columns match `MACRO_SYMBOLS` × OHLCV + VIX
- Signal range: model output always ∈ [-1, +1]
- n_features consistency: model matches `len(MACRO_SYMBOLS) * 5 + 1`

Manual verification (after training):
1. `python finetune/train_macro_forecaster.py` → creates checkpoint, prints val_loss
2. `python main.py` → prompts for symbol, generates charts in `outputs/charts/`
3. `python -c "from main import get_signal; print(get_signal())"` → prints signal ∈ [-1, 1]

## Directory Structure
```
Crius/
├── main.py                    # CLI entry / library re-export
├── support_api.py             # Library API
├── config.py                  # Central config
├── fetch_data.py              # yfinance fetching
├── run_model.py               # Model loading + inference
├── project_micro.py           # Micro projection
├── visualize.py               # Chart generation
├── requirements.txt
├── tests/
│   └── test_parity.py         # Training/inference parity tests
├── model/
│   ├── macro_forecaster.py    # Transformer model
│   └── stock_head.py          # Multi-task head: embedding + shared MLP
├── finetune/
│   ├── dataset_macro.py       # Training dataset (source of truth for features)
│   ├── train_macro_forecaster.py  # Training loop
│   └── train_stock_heads.py       # StockHead training (hybrid MSE+BCE)
└── backtest.py                # Walk-forward evaluation
```

Outputs created at runtime:
```
outputs/
├── models/macro_forecaster/best.pt   # Model checkpoint
└── charts/
    ├── macro_overview.png
    └── {SYMBOL}_projection.png
```