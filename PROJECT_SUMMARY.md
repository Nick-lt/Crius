# Crius — Macro/Micro Forecaster: Full Project Summary

> **Historical.** This describes the original Transformer pipeline (7 anchors, 36 features). Since V4 the project runs on
> `forecaster.py` (ridge regression). For the current state see `README.md` and `AGENTS.md`.

## 1. Purpose

Live market visualization tool. Fetches 7 macro symbols + VIX via yfinance, runs a trained PyTorch Transformer encoder to produce a macro signal [-1,+1], then projects a stock's price trajectory over the next 8 trading days using either an ML head (trained stocks) or correlation-weighted momentum fallback (unknown stocks).

## 2. Two-Mode Architecture

**Standalone** (`config.MODE = "standalone"`): `python main.py` → interactive CLI, matplotlib shows charts
**Support** (`config.MODE = "support"`): `from main import get_signal, get_charts, get_full_analysis` → library re-exports from `support_api.py`, matplotlib uses Agg backend

## 3. File Inventory (19 files)

### Root (10 files)
| File | Purpose | Key Functions |
|------|---------|--------------|
| `config.py` | Central config | MODE, LOOKBACK=120, PRED_LEN=8, MACRO_SYMBOLS, MICRO_SYMBOLS, paths |
| `main.py` | CLI entry | `run_cli()` — 4-step pipeline: fetch→infer→correlate→project→chart |
| `run_model.py` | Model loading/inference | `load_model()`, `build_feature_tensor()`, `predict_signal()`, `load_stock_head()`, `predict_stock_return()` |
| `fetch_data.py` | yfinance fetching | `fetch_macro_data(7 symbols + VIX)`, `fetch_micro_data()` |
| `project_micro.py` | Projection logic | `macro_correlations()`, `project_trajectory()` — ML path or fallback |
| `visualize.py` | Matplotlib charts | `plot_macro_overview()`, `plot_micro_projection()` → `outputs/charts/` |
| `support_api.py` | Library API | `_run_pipeline()`, `get_signal()`, `get_charts()`, `get_full_analysis()` |
| `app.py` | Streamlit UI | Thin UI layer over `support_api.get_full_analysis()` |
| `requirements.txt` | Dependencies | torch, yfinance, pandas, numpy, matplotlib, streamlit |
| `tests/test_parity.py` | Test suite | 5 tests: tensor parity, shape, feature order, signal range, n_features |

### `model/` (2 files)
| File | Purpose |
|------|---------|
| `macro_forecaster.py` | `MacroForecaster(n_features=36, lookback=120, pred_len=8, d_model=64, nhead=4, num_layers=3)` — TransformerEncoder → mean-pool → head → tanh. Also exposes `encode()` returning [batch, 64] representation. |
| `stock_head.py` | `StockHead(n_symbols, d_model=64, embed_dim=16, hidden=16)` — embedding lookup → concat([64, 16]) → Linear(80→16) → GELU → Dropout → Linear(16→1). L2 on embedding, embed_dropout for zero-init generalization. |

### `finetune/` (3 files)
| File | Purpose |
|------|---------|
| `dataset_macro.py` | `MacroDataset` (macro signal training), `StockMacroDataset` (per-stock head training), shared `_build_macro_window()`, shared `MACRO_SYMBOLS` and `WEIGHTS` |
| `train_macro_forecaster.py` | Trains MacroForecaster. Time-split (not random). Best val_loss ~0.055. Target: composite weighted return of macro symbols. Saves to `outputs/models/macro_forecaster/best.pt` |
| `train_stock_heads.py` | Trains StockHead on FROZEN encoder. Time-split per stock, L2 on embeddings, embed dropout. Pre-encodes features once. Saves to `outputs/models/stock_heads/best.pt` |

## 4. Data Flow (Detailed)

```
[1] fetch_data.fetch_macro_data(LOOKBACK=120)
      → yfinance downloads 7 symbols + ^VIX, period=1.5x lookback
      → aligns to common DatetimeIndex, drops NaN
      → returns ({SPY: DataFrame(open,high,low,close,volume), ...}, vix_series)

[2] fetch_data.fetch_micro_data(symbol, LOOKBACK)
      → yfinance downloads single symbol
      → returns DataFrame(open,high,low,close,volume)

[3] run_model.build_feature_tensor(macro_data, vix, lookback=120)
      → finds common index across all macro symbols + VIX
      → takes last LOOKBACK=120 dates
      → per-symbol per-window z-score normalization (mean/std of those 120 days)
      → feature order: 7 symbols × 5 OHLCV = 35 + VIX as 36th
      → returns torch.tensor [1, 120, 36]

[4] MacroForecaster.forward(tensor)
      → Linear(36→64) + learned positional embedding
      → 3-layer TransformerEncoder (batch_first, d_model=64, nhead=4)
      → LayerNorm + mean-pool over time → [1, 64]
      → head: Linear(64→32)→GELU→Dropout→Linear(32→1)→tanh
      → returns scalar signal ∈ [-1, +1]

[5a] ML PATH (stock in training set):
      → MacroForecaster.encode(tensor) → [1, 64] representation
      → StockHead: lookup stock_embedding[stock_idx] → [16]
      → concat([64, 16]) → MLP → raw PRED_LEN return prediction
      → project_trajectory with pred_return → daily drift from (1+pred)^(1/8)-1

[5b] FALLBACK PATH (unknown stock):
      → macro_correlations(micro_df, macro_data) → Pearson r per macro symbol
      → momentum from last 20 days (avg daily return + volatility)
      → signal adjustment: drift += signal × volatility × scaling_factor × corr_weight
      → correlation weight = base × (0.3 + 0.7 × avg|r|)
      → project_trajectory with same drift for all 8 days

[6] visualize
      → Chart 1: z-score normalized close prices of all 7 macro symbols + VIX
      → Chart 2: historical close + dashed projected line (colored by signal)
```

## 5. Trained Checkpoints

### macro_forecaster/best.pt
- Architecture: `MacroForecaster(n_features=36, lookback=120, pred_len=8, d_model=64)`
- Training: 2132 samples, time-split (1812 train / 320 val), 14 epochs, early stopping
- Best val_loss: 0.05569
- Target: composite weighted return of macro symbols (tanh-scaled)
- Input shape: [batch, 120, 36]
- Output: scalar [-1, +1]
- 162241 parameters

### stock_heads/best.pt
- Architecture: `StockHead(n_symbols=18, d_model=64, embed_dim=16, hidden=16)`
- Training: ~38,000 samples, time-split per stock (70% train / 15% val / 15% test), 14 epochs, early stopping
- Best val_loss: 0.005940 (MSE of raw returns, no tanh clipping)
- Encoder frozen during training
- 1537 parameters trained (288 embedding + 1249 MLP)
- Saved as dict: {model_state_dict, symbol_names, d_model, embed_dim, test_dates}
- Embedding norms range: 0.09 (NFLX) to 0.33 (NVDA), mean ~0.00

## 6. Configuration (config.py)

```python
MODE = "standalone"                    # "standalone" | "support"
LOOKBACK = 120                         # must match training
PRED_LEN = 8                           # must match training
MODEL_PATH = "outputs/models/macro_forecaster/best.pt"
STOCK_HEAD_PATH = "outputs/models/stock_heads/best.pt"
CHARTS_DIR = "outputs/charts"

MACRO_SYMBOLS = ['SPY', 'IWM', 'TLT', 'IEF', 'HYG', 'GLD', 'UUP']
# Feature: 7 symbols × 5 OHLCV + VIX = 36 features

MICRO_SYMBOLS = ['TSLA','NVDA','AAPL','MSFT','AMZN','META','GOOGL','AMD','INTC','XLC','NFLX','BABA','CRM','PYPL','XYZ','JPM','UNH','COST']

PROJECTION_SCALING_FACTOR = 0.5        # fallback momentum signal strength
BULLISH_THRESHOLD = 0.2                # green/yellow cutoff
BEARISH_THRESHOLD = -0.2               # yellow/red cutoff
VIX_TICKER = "^VIX"
```

## 7. Target / Label System

### MacroForecaster target (dataset_macro.py WEIGHTS)
Composite forward return over PRED_LEN=8 days:
```
y = tanh(SPY_ret*0.30 + IWM_ret*0.15 + TLT_ret*(-0.10) + IEF_ret*(-0.05) + HYG_ret*0.15 + GLD_ret*0.10 + UUP_ret*(-0.10) × 20)
```
Tanh ×20 squashes extreme returns into [-1, +1] signal range.

### StockHead target
Raw return of that specific stock over PRED_LEN=8 days:
```
y = close[t + lookback + pred_len] / close[t + lookback] - 1
```
No tanh clipping — raw MSE. Approximately [-0.15, +0.15] for typical stocks.

## 8. Commands

```bash
pip install -r requirements.txt

# Step 1: Train macro forecaster
python -m finetune.train_macro_forecaster        # ~2-5 min

# Step 2: Train stock heads (requires step 1)
python -m finetune.train_stock_heads               # ~30 sec

# Step 3: Run CLI
python main.py                                    # type ticker or menu number

# Or Streamlit
streamlit run app.py

# Tests
python tests/test_parity.py

# Library usage
python -c "from main import get_signal; print(get_signal())"
python -c "from main import get_full_analysis; print(get_full_analysis('NVDA'))"
```

## 9. Known Issues / Caveats

- **UUP**: ETF proxy for DXY (dollar index). Works reliably with yfinance but is not the spot index (tracking error from futures roll). Alternative: `DX-Y.NYB` (ICE US Dollar Index) has spotty yfinance data.
- **Backtest results**: earlier figures (55.6% hit, Sharpe 0.92) were optimistic: the encoder early-stopped on the test period. Current results are in README.md.
- **app.py** (Streamlit): Does NOT show ML predictions (pred_return) in the UI. The `pred_return` field exists in `get_full_analysis()` output but app.py only shows signal, VIX, charts, and raw projected prices.
- **Windows cp1250 encoding**: Some Unicode chars (`\u2713` checkmark) crash on Polish Windows. Already replaced with ASCII "ok" in main.py. The `\u26a0` warning sign in visualize.py is embedded in matplotlib PNGs (safe).

## 10. Suggested Improvements

### Data Quality
1. Add more micro symbols (20-30) for better embedding generalization
2. Add sector metadata to stocks (tech/finance/healthcare) for sector-aware embeddings

### Model Enhancements
4. **Sector-aware StockHead**: Add sector embedding (concat to stock_embed) so unseen stocks in known sectors get better predictions
5. **Dynamic stock addition**: API to add a new stock to the embedding table (init zero, collect data, fine-tune head)
6. **Multi-horizon**: Predict returns at 5d/10d/21d horizons instead of just PRED_LEN=8
7. **Uncertainty**: Add Monte Carlo dropout or ensemble to get prediction intervals

### Infrastructure
8. **Backtesting improvements**: Add rolling walk-forward (not just time-split), profitability thresholds, risk metrics, transaction cost modeling
9. **Model monitoring**: Track prediction drift, signal stability, embedding drift over time
10. **Caching**: Cache yfinance downloads to avoid repeated 9y fetches during development

### Deployment
11. **Docker**: Containerize for scheduled runs
12. **API server**: FastAPI wrapper around `get_full_analysis()`
13. **Portfolio view**: Run for top holdings, aggregate signals

### Testing
14. Add test for StockMacroDataset parity
15. Add end-to-end integration test (synthetic data → train macro → train head → predict)
16. Test fallback for unknown symbols matches momentum exactly

## 11. Architecture Diagram

```
                        ┌──────────────────────┐
                        │   yfinance (live)     │
                        │  7 macro + VIX + 1   │
                        │  micro symbol         │
                        └────┬─────────────┬────┘
                             │             │
                             ▼             ▼
                  ┌──────────────────┐  ┌──────────────────────┐
                  │ build_feature_   │  │ fetch_micro_data()   │
                  │ tensor()         │  │                      │
                  │ [1, 120, 36]     │  │ DataFrame OHLCV      │
                  └────────┬─────────┘  └──────────┬───────────┘
                           │                       │
                           ▼                       │
                  ┌──────────────────┐              │
                  │ MacroForecaster  │              │
                  │ .encode()        │              │
                  │ → [1, 64] repr   │              │
                  └──┬────────────┬──┘              │
                     │            │                  │
                     ▼            ▼                  │
              ┌──────────┐  ┌──────────┐            │
              │ .forward │  │ StockHead│            │
              │ → signal │  │ → pred   │            │
              │ [-1,+1]  │  │ return   │            │
              └────┬─────┘  └────┬─────┘            │
                   │             │                   │
                   └──────┬──────┘                   │
                          │                          │
                          ▼                          ▼
                  ┌───────────────────────────────────┐
                  │   project_trajectory()            │
                  │   ML path: daily drift from pred  │
                  │   Fallback: momentum + signal     │
                  │   → pd.Series of 8 projected      │
                  │     prices                        │
                  └───────────────┬───────────────────┘
                                  │
                                  ▼
                  ┌───────────────────────────────────┐
                  │   visualize.py                    │
                  │   Chart 1: macro_overview.png     │
                  │   Chart 2: {sym}_projection.png   │
                  └───────────────────────────────────┘
```
