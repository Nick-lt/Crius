# Crius — Macro/Micro Market Forecaster

Live market visualization tool combining a PyTorch Transformer encoder macro model with per-stock ML heads for directional projections over an 8-day horizon. **V3 (2026-09-07): 58-feat (50 macro + 8×corr), dynamic correlation gate, Linear-grade UI.**

## Overview

Crius fetches live market data via yfinance and runs two models:

1. **MacroForecasterAux** — Transformer encoder producing a macro regime signal [-1, +1] from **8 macro ETF** OHLCV series + VIX, plus 8× 60d rolling correlation vs SPY (58 features total)
2. **StockHeadGraph** — Cross-attention per-stock head (embedding + shared trunk + 18×18 attention) predicting raw 8-day forward return for 18 stocks

The output is two charts:
- **Macro Overview** — z-score normalized close prices of all 8 macro ETFs + VIX · Linear dark
- **Micro Projection** — historical close + signal-informed momentum projection for a single stock

**Disclaimer:** The projections are illustrative signal-informed momentum extrapolations — not price predictions, and not financial advice.

## What’s New — V3 (2026-09-07)

- **8th anchor XLE (Energy)** — large energy basket, not a narrative: verified by math via `max|corr|` gate.
- **58 features**: 50 macro (8×6 OHLCV+ret + VIX 2) + 8× `rolling 60d corr vs SPY ×0.7` (soft, not rigid) — see `finetune/dataset_macro_v3.py`.
- **Dynamic correlation gate** (core thesis oil→transport): per `(micro, date)` 60d rolling `max|corr|` vs 8 anchors from `corr_cache_v3.pkl` (11 916 entries). If `<0.25` → veto (reject for that index). Else `score = best_corr × pred_8d` → `score>0` scales `base×(0.7+0.3|corr|)`, `score≤0` vetoes. Not fixed correlations.
- **XYZ → IYT** (Transport) + `SECTOR_MAP`. Small symbols admitted only if `max|corr| ≥0.25` vs any anchor (GME 0.09, AMC 0.22 REJECT; IYT 0.61, NVDA 0.60 OK).
- **Linear-grade UI** (`visualize.py` + `app.py`): #08090a canvas, brand indigo #5e6ad2, pill badges, top-corr annotation, `max |r| ADMITTED/REJECTED` + `score=corr×pred`.
- **DT1 hybrid**: `DT1_CORR_THR=0.25` (env, default). `DT1_CRIUS_VETO=0` OFF by default (fail-open).
- **Backtest V3** (2024-01→2026-08, 11 916 pairs, 8D, honest time-major): overall 56.8% (V2 55.8%), thr 0.012 → 59.2% (V2 57.0%), IYT 52.7%→55.9%, CRM 45.6%→62.8%.

## Model Architecture

```
MacroForecasterAux (164k params, V3)
  Linear(58→64) + Positional Embedding
  → 3-layer TransformerEncoder (batch_first, d_model=64, nhead=4)
  → LayerNorm + mean-pool over time
  → head → Tanh → scalar [-1, +1]
  → aux_head → 2 logits (SPY dir, IWM dir) — BCE 0.3/0.2 during training

StockHeadGraph (30k params, encoder frozen, time-major split)
  Per-stock Embedding(18→16) + Embedding Dropout
  → concat([encoder_repr(64), stock_embed(16)]) → [80]
  → MultiheadAttention(80, nhead=4) + LayerNorm
  → Trunk Linear(80→32)→GELU→Linear(32→32)
  → 3 heads → [r1, r5, r8] raw returns

Legacy (V2/V1):
  StockHead (1.5k) / StockHeadMulti (4k) — no cross-attention, 36/44 feat
```

## Backtest Results (Held-Out Test Set)

V3 (2024-01→2026-08, 8D, honest time-major, 11 916 pairs, encoder frozen):

| Metric | V2 (44 feat) | **V3 (58 feat, 60d corr)** |
|--------|:---:|:---:|
| Overall hit | 55.8% | **56.8%** |
| Hit thr 0.012 | 57.0% | **59.2%** |
| Hit thr 0.030 | 61.5% | 61.4% |
| IYT | 52.7% | **55.9%** |
| CRM | 45.6%* | **62.8%** |

*CRM previously REJECT at admission corr 0.09, fixed via corr feat.

Legacy (Apr 2025 – Jul 2026, SPY +37%, 18 stocks, 5,727 samples):

| Metric | StockHead ML | Momentum | Naive (always ↑) |
|--------|:-----------:|:--------:|:----------------:|
| MSE | 0.00682 | 0.00783 | — |
| MAE | 0.0618 | 0.0632 | — |
| Hit Rate | **55.6%** | 49.7% | 53.8% |
| Hit 95% CI | 54.3–56.9% | 48.4–51.0% | — |
| Cum. PnL | **+71.2** | +1.5 | — |
| Annual Sharpe | **+0.92** | +0.02 | — |

Run backtest: `python backtest.py` (hit-opt) or `python backtest.py --mse` (MSE-opt)

**Caveats:** Test period covers a strong bull regime. ML hit advantage over "always up" is modest (~2 pp). 18 symbols limits generalization; results are descriptive.

## Data Specification

### Macro Symbols (8 ETFs)

| Ticker | Description | Role |
|--------|------------|------|
| SPY | S&P 500 | Equity broad |
| IWM | Russell 2000 | Equity small-cap |
| XLE | Energy (large basket) | Energy — dynamic corr anchor |
| TLT | 20Y+ Treasury | Long rates |
| IEF | 7-10Y Treasury | Intermediate rates |
| HYG | High Yield Credit | Credit spreads |
| GLD | Gold | Commodity/safe haven |
| UUP | US Dollar Bullish (DXY proxy) | Currency |

Features: **58 = 50 macro (8×6 OHLCV+ret + VIX 2) + 8× rolling 60d corr vs SPY ×0.7** — z-score per window + soft corr. Legacy: 36 (7×5+1), V2: 44.

### Micro Symbols (18 stocks)
`TSLA`, `NVDA`, `AAPL`, `MSFT`, `AMZN`, `META`, `GOOGL`, `AMD`, `INTC`, `XLC`, `NFLX`, `BABA`, `CRM`, `PYPL`, `IYT`, `JPM`, `UNH`, `COST` (V3: XYZ→IYT transport). Admission per `(micro, date)`: `max|corr_60d| ≥0.25` vs any anchor → ADMITTED, else REJECT (GME 0.09, AMC 0.22).

## Dynamic Correlation Gate

Core thesis (oil→transport): not fixed correlations.

```python
# corr_cache_v3.pkl: 11 916 entries — per (micro, date) 60d rolling vs 8 anchors
best_macro, best_corr = max(corr_dict.items(), key=lambda kv: abs(kv[1]))
if abs(best_corr) < 0.25: return 0.0  # veto for that index
score = best_corr * pred_8d
return base*(0.7+0.3*abs(best_corr)) if score > 0 else 0.0  # + scales, − vetoes
# weekend/no cache → fallback base (0.5 neutral / 1.0 bull)
```
Env: `DT1_CORR_THR=0.25` (default). `crius_fetch_hist.crius_mult_for(..., corr_thr)`.

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the macro forecaster
python -m finetune.train_macro_forecaster

# 3. (Optional) Train stock heads
python -m finetune.train_stock_heads

# 4. Run visualizer
python main.py

# Or Streamlit dashboard
streamlit run app.py

# Run backtest
python backtest.py

# Run tests
python tests/test_parity.py
```

## Library Usage

Set `config.MODE = "support"` then import:

```python
from main import get_signal, get_charts, get_full_analysis

signal = get_signal()                        # float ∈ [-1, +1]
macro_png, micro_png = get_charts("NVDA")     # generates & saves both charts
analysis = get_full_analysis("NVDA")          # dict with signal, vix, charts, projections
```

## Requirements

- Python 3.10+
- PyTorch (CUDA optional, auto-detected)
- yfinance, pandas, numpy, matplotlib, streamlit, scipy

## License

MIT — see [LICENSE](LICENSE)
