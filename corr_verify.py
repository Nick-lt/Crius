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


def lead_lag(micro_rets: pd.DataFrame, macro_rets: pd.DataFrame, horizon: int = 8,
             lags=(1, 5, 20), n_shifts: int = 500, seed: int = 0) -> pd.DataFrame:
    """
    Correlate each anchor's PAST k-day return with each stock's NEXT
    `horizon`-day return. This is the predictive claim behind "oil -> transport".

    p-value: circular shifts of the anchor signal. Shifting keeps the strong
    autocorrelation that overlapping windows create, which an ordinary p-value
    ignores. `fdr` marks what survives multiple testing at 10%.
    """
    idx = micro_rets.index.intersection(macro_rets.index)
    lx = np.log1p(micro_rets.loc[idx])
    ly = np.log1p(macro_rets.loc[idx])
    fwd = lx.rolling(horizon).sum().shift(-horizon)
    rng = np.random.default_rng(seed)
    rows = []
    for k in lags:
        past = ly.rolling(k).sum()
        for s in fwd:
            df = pd.concat([fwd[s].rename('_f'), past], axis=1).dropna()
            T, gap = len(df), 3 * max(horizon, k)
            if T < 4 * gap:
                continue
            f, P = _standardize(df['_f'].to_numpy()), _standardize(df[past.columns].to_numpy())
            r = f @ P
            # correlation at every circular shift at once, via FFT
            allr = np.fft.irfft(np.conj(np.fft.rfft(P, axis=0)) * np.fft.rfft(f)[:, None],
                                n=T, axis=0)
            shifts = rng.integers(gap, T - gap, n_shifts)
            p = (1 + (np.abs(allr[shifts]) >= np.abs(r)).sum(axis=0)) / (n_shifts + 1)
            rows += [{'symbol': s, 'anchor': m, 'lag': k, 'r': r[j], 'p': p[j], 'n': T}
                     for j, m in enumerate(past.columns)]
    out = pd.DataFrame(rows)
    out['fdr'] = bh_reject(out['p'].to_numpy()) if len(out) else []
    return out
