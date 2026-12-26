"""
Correlation verification: is a micro<->macro link real, specific, lasting, useful?

A rolling correlation above a fixed cut-off proves little. With a 60-day window
and 8 anchors, pure noise clears |r| >= 0.25 more than a third of the time,
because the gate looks at the *largest* of 8 noisy numbers. This module holds
the tests that separate a link from luck:

  1. existence    max_corr_pvalue()   sign-flip test on max|r| over all anchors
  2. specificity  partial_corr()      what is left once the market is removed
  3. persistence  persistence()       does r survive into the next window?
  4. prediction   lead_lag()          does the anchor's PAST move the stock's FUTURE?

(1) and (2) describe co-movement on the same day. Only (4) is about forecasting.
Depends on numpy/pandas only, so it runs without torch or a trained model.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

WINDOW = 60
MIN_OBS = 40
ALPHA = 0.05       # false-admission rate per (symbol, date), across ALL anchors
CORR_THR = 0.25    # minimum effect size, applied on top of significance
N_FLIPS = 500


def returns_frame(data: dict, index: pd.Index) -> pd.DataFrame:
    """Daily close-to-close returns of every symbol in `data`, on `index`."""
    return pd.DataFrame({s: df['close'].reindex(index).pct_change(fill_method=None)
                         for s, df in data.items()})


def _standardize(a: np.ndarray) -> np.ndarray:
    a = a - a.mean(axis=0)
    norm = np.sqrt((a ** 2).sum(axis=0))
    return np.divide(a, norm, out=np.zeros_like(a), where=norm > 1e-12)


def max_corr_pvalue(x: np.ndarray, Y: np.ndarray, n_flips: int = N_FLIPS,
                    seed: int = 0) -> tuple[np.ndarray, float]:
    """
    Correlations of x [T] with each column of Y [T, K], and a family-wise
    p-value for the largest |r|.

    Null: x's daily signs are flipped at random. That destroys any link while
    keeping |x| in place, so volatility clustering shared by x and Y (which
    makes spurious correlations bigger) stays in the null. Taking the max over
    anchors on every flip pays for having searched K anchors.
    """
    xs, Ys = _standardize(np.asarray(x, float)), _standardize(np.asarray(Y, float))
    r = xs @ Ys
    flips = np.random.default_rng(seed).choice([-1.0, 1.0], size=(n_flips, len(xs)))
    null_max = np.abs((flips * xs) @ Ys).max(axis=1)
    p = (1 + (null_max >= np.abs(r).max()).sum()) / (n_flips + 1)
    return r, float(p)


def partial_corr(x: np.ndarray, y: np.ndarray, control: np.ndarray) -> float:
    """Correlation of x and y after regressing `control` (e.g. SPY) out of both."""
    x, y, c = (_standardize(np.asarray(v, float)) for v in (x, y, control))
    rx, ry = x - (x @ c) * c, y - (y @ c) * c
    denom = np.sqrt((rx @ rx) * (ry @ ry))
    return float(rx @ ry / denom) if denom > 1e-10 else 0.0


@dataclass
class LinkVerdict:
    anchor: str | None     # anchor with the largest |r|
    corr: float
    p_value: float         # family-wise, over all anchors
    admitted: bool
    corrs: dict            # {anchor: r}
    n_obs: int

    def to_dict(self) -> dict:
        return asdict(self)


def verify_link(micro_ret: pd.Series, macro_rets: pd.DataFrame,
                window: int = WINDOW, corr_thr: float = CORR_THR,
                alpha: float = ALPHA, n_flips: int = N_FLIPS) -> LinkVerdict:
    """Verdict for the last `window` rows. Admitted = large enough AND not luck."""
    block = pd.concat([micro_ret.rename('_x'), macro_rets], axis=1).tail(window).dropna()
    if len(block) < MIN_OBS or block['_x'].std() < 1e-10:
        return LinkVerdict(None, 0.0, 1.0, False, {c: 0.0 for c in macro_rets}, len(block))
    r, p = max_corr_pvalue(block['_x'].to_numpy(), block[macro_rets.columns].to_numpy(), n_flips)
    k = int(np.abs(r).argmax())
    return LinkVerdict(macro_rets.columns[k], float(r[k]), p,
                       bool(abs(r[k]) >= corr_thr and p <= alpha),
                       dict(zip(macro_rets.columns, map(float, r))), len(block))


def gate_multiplier(pred: float | None, corr: float, admitted: bool,
                    base: float, thr: float) -> float:
    """
    Long-only size multiplier.

    `pred` is the stock's OWN predicted return, so its sign alone is the
    direction. Multiplying it by the anchor correlation (the V3 rule) flipped
    the trade for every negatively correlated anchor. Correlation now only
    decides whether the link is trusted and how much size it earns.
    """
    if not admitted or base <= 0:
        return 0.0
    if pred is not None and pred < thr:      # too weak, or pointing down
        return 0.0
    return float(base * (0.7 + 0.3 * abs(corr)))


# ── studies over the whole history ───────────────────────────────────────

def persistence(micro_rets: pd.DataFrame, macro_rets: pd.DataFrame,
                window: int = WINDOW) -> pd.DataFrame:
    """
    r in one window against r of the same pair in the NEXT, disjoint window.
    One row per (window, symbol, anchor).
    """
    idx = micro_rets.index.intersection(macro_rets.index)
    X, Y = micro_rets.loc[idx], macro_rets.loc[idx]
    market = 'SPY' if 'SPY' in Y else None
    rows = []
    for start in range(1, len(idx) - 2 * window + 1, window):
        a, b = slice(start, start + window), slice(start + window, start + 2 * window)
        for s in X:
            for m in Y:
                now = pd.concat([X[s].iloc[a], Y[m].iloc[a]], axis=1).dropna()
                nxt = pd.concat([X[s].iloc[b], Y[m].iloc[b]], axis=1).dropna()
                if min(len(now), len(nxt)) < MIN_OBS:
                    continue
                row = {'date': idx[start + window], 'symbol': s, 'anchor': m,
                       'r_now': now.corr().iloc[0, 1], 'r_next': nxt.corr().iloc[0, 1],
                       'partial_now': np.nan, 'partial_next': np.nan}
                if market and m != market:
                    row['partial_now'] = partial_corr(*now.to_numpy().T, Y[market].loc[now.index])
                    row['partial_next'] = partial_corr(*nxt.to_numpy().T, Y[market].loc[nxt.index])
                rows.append(row)
    return pd.DataFrame(rows)


def bh_reject(p: np.ndarray, q: float = 0.10) -> np.ndarray:
    """Benjamini-Hochberg: which p-values survive a false-discovery rate of q."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    ok = p[order] <= q * np.arange(1, len(p) + 1) / len(p)
    out = np.zeros(len(p), bool)
    if ok.any():
        out[order[:np.nonzero(ok)[0].max() + 1]] = True
    return out


def _vol_standardize(rets: pd.DataFrame) -> pd.DataFrame:
    """Returns in units of their own trailing volatility (known the day before)."""
    vol = rets.ewm(halflife=20, min_periods=20).std().shift(1)
    return (rets / vol).clip(-5, 5)


def _masked_corr(F: np.ndarray, P: np.ndarray) -> np.ndarray:
    """[S, A] correlations of F's columns (NaN allowed) with P's columns."""
    W = np.isfinite(F).astype(float)
    n = W.sum(0)
    F = np.nan_to_num(F)
    F = (F - F.sum(0) / n) * W
    var_p = W.T @ P ** 2 - (W.T @ P) ** 2 / n[:, None]
    return F.T @ P / np.sqrt((F ** 2).sum(0)[:, None] * var_p)


def lead_lag(micro_rets: pd.DataFrame, macro_rets: pd.DataFrame, horizon: int = 8,
             lags=(1, 5, 20), n_flips: int = 5000,
             seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Correlate each anchor's PAST k-day return with each stock's NEXT
    `horizon`-day return. This is the predictive claim behind "oil -> transport".

    Null: every DAY of the whole market gets a random sign. Volatility regimes,
    same-day co-movement and window overlap all stay; only the link from past to
    future is destroyed. (Circular shifts, the usual choice, break up shared
    volatility such as March 2020 and report 16% "significant" pairs at p < 0.05
    where there is nothing to find.)

    `fdr` marks pairs surviving multiple testing at 10%; that needs p-values near
    0.1/len(out), hence the many flips. Because the pairs are
    themselves correlated, judge the whole table by attrs['omnibus_p']: the chance
    of at least this many p < 0.05 with no predictability at all. It looks for a
    broad effect; a single isolated link is what `fdr` is for.

    Returns (table, simulated null r's [n_flips, len(table)]).
    """
    idx = micro_rets.index.intersection(macro_rets.index)
    x = _vol_standardize(micro_rets.loc[idx])
    y = _vol_standardize(macro_rets.loc[idx])
    keep = y.notna().all(axis=1).to_numpy()
    start = int(keep.argmax())
    x, y = x.iloc[start:].to_numpy(), y.iloc[start:].fillna(0).to_numpy()
    T, top = len(y), max(lags)

    def all_r(sign):
        cy = np.vstack([np.zeros(y.shape[1]), np.cumsum(y * sign, axis=0)])
        xs = x * sign
        bad = np.cumsum(np.vstack([np.zeros(x.shape[1]), np.isnan(xs)]), axis=0)
        cx = np.vstack([np.zeros(x.shape[1]), np.cumsum(np.nan_to_num(xs), axis=0)])
        t = np.arange(top, T - horizon + 1)            # decision after bar t-1
        F = cx[t + horizon] - cx[t]
        F[(bad[t + horizon] - bad[t]) > 0] = np.nan
        return np.stack([_masked_corr(F, cy[t] - cy[t - k]) for k in lags]).ravel()

    r = all_r(1.0)
    rng = np.random.default_rng(seed)
    null = np.stack([all_r(rng.choice([-1.0, 1.0], size=(T, 1))) for _ in range(n_flips)])
    p = (1 + (np.abs(null) >= np.abs(r)).sum(axis=0)) / (n_flips + 1)
    out = pd.DataFrame([(s, a, k) for k in lags for s in micro_rets for a in macro_rets],
                       columns=['symbol', 'anchor', 'lag'])
    out['r'], out['p'], out['fdr'] = r, p, bh_reject(p)
    crit = np.quantile(np.abs(null), .95, axis=0)
    hits, null_hits = (np.abs(r) > crit).sum(), (np.abs(null) > crit).sum(axis=1)
    out.attrs = {'omnibus_p': float((1 + (null_hits >= hits).sum()) / (n_flips + 1)),
                 'null_hits_95': int(np.quantile(null_hits, .95))}
    return out, null
