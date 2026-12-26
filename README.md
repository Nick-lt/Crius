# Crius — Macro/Micro Market Forecaster

Live market visualization tool combining a PyTorch Transformer encoder macro model with per-stock ML heads for directional projections over an 8-day horizon. **V3 (2026-09-07): 58-feat (50 macro + 8×corr), dynamic correlation gate, Linear-grade UI.**

## Overview

Crius fetches live market data via yfinance and runs two models:

1. **MacroForecasterAux** — Transformer encoder producing a macro regime signal [-1, +1] from **8 macro ETF** OHLCV series + VIX, plus 8× 60d rolling correlation vs SPY (58 features total)
2. **StockHeadGraph** — per-stock head (embedding + shared trunk; its attention layer does not mix symbols) predicting raw 8-day forward return for 18 stocks

`main.py`, the library API and the Streamlit app currently run the V1 encoder (36 features) and V1 stock head. V3 is used by `crius_fetch_hist.py` and the walk-forward test.

The output is two charts:
- **Macro Overview** — z-score normalized close prices of all 8 macro ETFs + VIX · Linear dark
- **Micro Projection** — historical close + signal-informed momentum projection for a single stock

**Disclaimer:** The projections are illustrative signal-informed momentum extrapolations — not price predictions, and not financial advice.

## What’s New — V3 (2026-09-07)

- **8th anchor XLE (Energy)** — large energy basket, not a narrative: verified by math via `max|corr|` gate.
- **58 features**: 50 macro (8×6 OHLCV+ret + VIX 2) + 8× `rolling 60d corr vs SPY ×0.7` (soft, not rigid) — see `finetune/dataset_macro_v3.py`.
- **Dynamic correlation gate**: per `(micro, date)`, 60d rolling vs 8 anchors. See [Correlation Gate](#correlation-gate).
- **XYZ → IYT** (Transport) + `SECTOR_MAP`. 
- **Linear-grade UI** (`visualize.py` + `app.py`): #08090a canvas, brand indigo #5e6ad2, pill badges, top-corr annotation, `max |r| ADMITTED/REJECTED` + `score=corr×pred`.
- **DT1 hybrid**: `DT1_CORR_THR=0.25` (env, default). `DT1_CRIUS_VETO=0` OFF by default (fail-open).
- **Backtest**: the original V3 figures were partly in-sample. See [Results](#results-real-data-2017-12-to-2026-12).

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
  → MultiheadAttention(80, nhead=4) over a length-1 sequence + LayerNorm (no cross-symbol mixing)
  → Trunk Linear(80→32)→GELU→Linear(32→32)
  → 3 heads → [r1, r5, r8] raw returns

Legacy (V2/V1):
  StockHead (1.5k) / StockHeadMulti (4k) — 36/44 feat
```

## Results (real data, 2017-12 to 2026-12)

**Short version: same-day correlations with the macro anchors are real and stable. None of the
models here has shown that they predict the next 8 days.**

Walk-forward, every model retrained on the past only, scored on 2021-11 to 2026-12
(1,281 days x 18 stocks). 95% intervals resample blocks of dates.

| Model | Hit rate | Skill, pp (95% CI) | Annual Sharpe |
|---|:-:|:-:|:-:|
| Always up | 52.8% | 0 | 0.60 |
| Momentum, 20 days | 49.9% | -0.3 (-2.3 to +1.7) | 0.04 |
| Thesis: stock follows its anchors, no training | 50.2% | -0.1 (-2.1 to +1.9) | 0.08 |
| Ridge, macro + stock + correlation features | 52.9% | +0.5 (-0.4 to +1.3) | 0.51 |
| V3 Transformer + head, average of 3 seeds | 51.2% | +0.4 (-3.5 to +4.4) | 0.50 |

*Skill* is the hit rate minus what the same mix of up/down calls would score by chance.
Zero inside the interval means no evidence. V3 here uses the corrected split and loss. Full output: [`reports/walk_forward.txt`](reports/walk_forward.txt).

### Why the earlier numbers were higher

The previous 56.8% / 59.2% for V3 (2024-01 to 2026-08, 11,916 pairs) were not out of sample.
Rebuilding that recipe on the same 11,916 pairs, three times, gives 56.5-59.1% and 58.0-61.4%, and shows why:
54% of those pairs were in the training set and the rest picked the early-stopping epoch.
The older 55.6% (V1) had a milder version of the same leak: its encoder early-stopped on the
heads' test period. The quoted "95%" intervals also treated 5,700 overlapping, co-moving
samples as independent; in simulation they contained the truth 26% of the time.

### What the correlation audit found

[`reports/corr_report.md`](reports/corr_report.md), from `python verify_correlations.py`:

| Question | Answer |
|---|---|
| Can the gate tell a link from noise? | The old \|r\| >= 0.25 rule admitted 45.5% of pure noise. The verified gate admits 5%. |
| Is a link more than "follows the market"? | Usually not: SPY is the strongest anchor in 75% of cases. Clear exceptions: IYT-IWM (+0.43 beyond SPY), MSFT-XLE (-0.32), JPM-IEF (-0.29). |
| Do links last? | Yes. Strong ones (\|r\| >= 0.6) keep their sign into the next 60 days 99% of the time. |
| Do anchors lead stocks? | No broad effect (p = 0.11). Oil -> transport (XLE -> IYT): r = -0.03, p = 0.56. |
| Anything worth following up? | One candidate: MSFT after bond moves (IEF/TLT, 1 day): r = +0.09, same sign in all three thirds of the sample. Under 1% of variance, and picked from 432 tests, so confirm it on new data before using it. |

So use correlation for **risk** (hedging, exposure, avoiding five copies of one bet), not for direction.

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
`TSLA`, `NVDA`, `AAPL`, `MSFT`, `AMZN`, `META`, `GOOGL`, `AMD`, `INTC`, `XLC`, `NFLX`, `BABA`, `CRM`, `PYPL`, `IYT`, `JPM`, `UNH`, `COST` (V3: XYZ→IYT transport). Admission per `(micro, date)`: see [Correlation Gate](#correlation-gate).

## Correlation Gate

`crius_fetch_hist.crius_mult_for(sym, date)` returns a long-only size multiplier:

1. **Regime** sets the base: bear 0, neutral 0.5, bull 1.
2. **Link**: the largest 60-day |corr| over 8 anchors must be >= 0.25 *and* have p <= 0.05 against
   randomly signed returns, counting all 8 anchors (`corr_verify.py`).
3. **Direction**: the stock's own predicted return must be >= 0.012.
4. **Size**: `base * (0.7 + 0.3 * |corr|)`.

The V3 rule used `corr * pred > 0` for step 3. As `pred` is already the stock's own return, that
bought predicted *falls* whenever the strongest anchor was negatively correlated. The fix is a matter
of logic: in the walk-forward neither version picks better entries than chance.

Run `python build_corr_cache.py` daily. Dates without data still fall back to the base, now with a warning.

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

# Is the correlation real? (no model needed, ~1 min)
python verify_correlations.py

# Does any model beat simple baselines out of sample? (--no-net skips the Transformer)
python walk_forward.py --no-net
python walk_forward.py

# Run backtest
python backtest.py

# Run tests
python -m pytest tests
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
