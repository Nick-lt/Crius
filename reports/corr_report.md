# Correlation audit

2017-12-26 to 2026-12-24, 2262 days, 18 stocks, 8 anchors.

## 1. Existence

Share of (stock, date) pairs admitted, %. Placebo = the same returns with random signs, so any link is luck.

| data | old_gate | verified |
|---|---|---|
| placebo | 45.5 | 5.1 |
| real | 95.4 | 89.1 |

Strongest anchor, % of pairs: SPY 75, IWM 14, HYG 3, XLE 3, UUP 2, IEF 1, GLD 1, TLT 1

## 2. Specificity

Average 60d correlation with the stocks, and what is left after removing SPY from both sides.

| anchor | mean r | r beyond SPY | |r beyond SPY|>=0.25, % |
|---|---|---|---|
| SPY | 0.59 | – | – |
| IWM | 0.48 | -0.04 | 33.75 |
| TLT | -0.06 | 0.00 | 17.65 |
| IEF | -0.07 | 0.00 | 19.20 |
| HYG | 0.45 | -0.01 | 12.54 |
| GLD | 0.05 | -0.00 | 10.99 |
| UUP | -0.11 | 0.02 | 12.54 |
| XLE | 0.23 | -0.10 | 29.41 |

Strongest links beyond the market (same_sign = % of windows sharing a sign):

| symbol | anchor | r | beyond_SPY | same_sign |
|---|---|---|---|---|
| IYT | IWM | 0.78 | 0.43 | 100.00 |
| MSFT | IWM | 0.47 | -0.36 | 94.44 |
| MSFT | XLE | 0.18 | -0.32 | 97.22 |
| JPM | IEF | -0.29 | -0.29 | 94.44 |
| JPM | TLT | -0.27 | -0.28 | 94.44 |
| JPM | XLE | 0.47 | 0.26 | 83.33 |
| AMZN | XLE | 0.17 | -0.20 | 83.33 |
| JPM | IWM | 0.61 | 0.20 | 83.33 |
| META | XLE | 0.14 | -0.19 | 88.89 |
| AAPL | IWM | 0.50 | -0.19 | 86.11 |
| AAPL | XLE | 0.22 | -0.19 | 86.11 |
| GOOGL | IWM | 0.49 | -0.18 | 86.11 |

The founding thesis, oil -> transport (IYT vs XLE):

| symbol | anchor | r | beyond_SPY | same_sign |
|---|---|---|---|---|
| IYT | XLE | 0.45 | 0.17 | 80.56 |

## 3. Persistence

Correlation now against the next, non-overlapping 60 days. 'next' is signed: negative would mean the link flipped.

| measure | |r| now | pairs | now | next | same sign, % |
|---|---|---|---|---|---|
| raw r | 0.00-0.25 | 2371 | 0.12 | 0.08 | 64.32 |
| raw r | 0.25-0.40 | 1021 | 0.32 | 0.25 | 84.23 |
| raw r | 0.40-0.60 | 953 | 0.49 | 0.42 | 95.70 |
| raw r | 0.60-1.00 | 823 | 0.72 | 0.60 | 99.27 |
| beyond SPY | 0.00-0.25 | 3643 | 0.11 | 0.03 | 54.71 |
| beyond SPY | 0.25-0.40 | 659 | 0.31 | 0.13 | 75.72 |
| beyond SPY | 0.40-0.60 | 208 | 0.47 | 0.33 | 94.71 |

## 4. Prediction

Anchor's past 1/5/20-day return against the stock's next 8 days (volatility-adjusted): 432 tests.

- p < 0.05: 40 (9.3%). With no predictability at all, up to 50 is normal, because the pairs move together. Whole-table p = 0.108
- survive multiple testing (FDR 10%): 3
- replication: 31 pairs found in the first 70% of history have a mean correlation of +0.027 in their original direction in the last 30% (p = 0.130)
- median |r|: 0.031, i.e. 0.09% of variance

Strongest:

| symbol | anchor | lag | r | p | fdr |
|---|---|---|---|---|---|
| MSFT | XLE | 1 | -0.081 | 0.000 | True |
| MSFT | IEF | 1 | 0.089 | 0.000 | True |
| MSFT | TLT | 1 | 0.082 | 0.001 | True |
| MSFT | SPY | 1 | -0.072 | 0.004 | False |
| COST | IEF | 1 | 0.061 | 0.007 | False |
| PYPL | IEF | 1 | 0.062 | 0.007 | False |
| AMD | XLE | 5 | -0.119 | 0.008 | False |
| COST | TLT | 5 | 0.122 | 0.009 | False |

Oil -> transport as a forecast:

| symbol | anchor | lag | r | p | fdr |
|---|---|---|---|---|---|
| IYT | XLE | 1 | -0.018 | 0.465 | False |
| IYT | XLE | 5 | -0.027 | 0.556 | False |
| IYT | XLE | 20 | -0.037 | 0.516 | False |
