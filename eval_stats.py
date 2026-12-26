"""
Honest statistics for overlapping, cross-correlated forecasts.

5,700 (stock, day) samples with an 8-day horizon are not 5,700 independent
trials: neighbouring days share 7 of 8 return days, and 18 stocks share one
market. Everything here therefore resamples blocks of whole DATES.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _block_index(n: int, block: int, n_boot: int, seed: int) -> np.ndarray:
    """[n_boot, n] date positions from a circular block bootstrap."""
    rng = np.random.default_rng(seed)
    k = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(n_boot, k))
    return ((starts[:, :, None] + np.arange(block)) % n).reshape(n_boot, -1)[:, :n]


def date_bootstrap(values, dates, block: int, n_boot: int = 2000, seed: int = 0) -> dict:
    """
    Mean of `values` with a 95% CI from resampling blocks of dates.
    `n_eff` is the number of independent samples giving the same uncertainty.
    """
    df = pd.DataFrame({'v': np.asarray(values, float), 'd': np.asarray(dates)}).dropna()
    g = df.groupby('d')['v']
    total, count = g.sum().to_numpy(), g.count().to_numpy()
    n = len(total)
    block = max(1, min(block, n // 3))
    ix = _block_index(n, block, n_boot, seed)
    boot = total[ix].sum(1) / count[ix].sum(1)
    mean = total.sum() / count.sum()
    # small-sample widening: only n/block blocks carry the information
    m = max(n / block, 2.0)
    se = boot.std() * np.sqrt(m / (m - 1))
    z = 1.96 * (1 + 1.2 / m)
    return {'mean': float(mean), 'lo': float(mean - z * se), 'hi': float(mean + z * se),
            'se': float(se), 'n': int(len(df)), 'n_dates': n,
            'n_eff': float(df['v'].var(ddof=0) / se ** 2) if se > 0 else float('nan')}


def portfolio_sharpe(pnl, dates, horizon: int) -> float:
    """
    Annual Sharpe of an equal-weight book over all names, on NON-overlapping
    holding periods, averaged over the `horizon` possible start days.
    """
    book = pd.Series(np.asarray(pnl, float)).groupby(np.asarray(dates)).mean().sort_index()
    out = []
    for o in range(horizon):
        p = book.iloc[o::horizon]
        if len(p) > 2 and p.std() > 0:
            out.append(p.mean() / p.std() * np.sqrt(252 / horizon))
    return float(np.mean(out)) if out else float('nan')


def evaluate_predictions(pred, actual, dates, horizon: int, fee_bps: float = 0.0,
                         thr: float = 0.0, block: int | None = None) -> dict:
    """
    Hit rate, plus what matters more:
      edge   hit rate minus always predicting 'up' on the same samples
      skill  hit rate minus what the same mix of up/down calls would score if it
             were unrelated to the outcome (Pesaran-Timmermann). Unlike `edge` it
             is not swamped by market drift, so it can detect a real signal
             sooner. Always-up scores exactly 0.
      ic     mean daily rank correlation across stocks (stock picking, not timing)
    """
    pred, actual, dates = np.asarray(pred, float), np.asarray(actual, float), np.asarray(dates)
    block = block or 5 * horizon
    take = np.abs(pred) > thr if thr > 0 else np.ones(len(pred), bool)
    p, a, d = pred[take], actual[take], dates[take]
    if len(np.unique(d)) < 6:
        return {'n': int(len(p)), 'insufficient': True}
    hit, up = (p > 0) == (a > 0), a > 0
    df = pd.DataFrame({'p': pred, 'a': actual, 'd': dates})
    ic = df.groupby('d').apply(lambda g: g['p'].corr(g['a'], method='spearman')
                               if len(g) > 4 and g['p'].nunique() > 1 else np.nan,
                               include_groups=False).dropna()
    u, v = (p > 0).astype(float), up.astype(float)
    pnl = np.where(take, np.sign(pred) * actual - 2 * fee_bps / 1e4, 0.0)
    return {
        'n': int(len(p)),
        # under 6 blocks of dates the bootstrap interval itself is too narrow to trust
        'short': len(np.unique(d)) < 6 * block,
        'hit': date_bootstrap(hit, d, block),
        'always_up': float(up.mean()),
        'edge': date_bootstrap(hit.astype(float) - up, d, block),
        'skill': date_bootstrap(2 * (u - u.mean()) * (v - v.mean()), d, block),
        'ic': date_bootstrap(ic.to_numpy(), ic.index.to_numpy(), block) if len(ic) > 5 else None,
        'sharpe': portfolio_sharpe(pnl, dates, horizon),
        'sharpe_always_long': portfolio_sharpe(actual - 2 * fee_bps / 1e4, dates, horizon),
        'pct_long': float((p > 0).mean()),
    }


def format_report(name: str, m: dict) -> str:
    if m.get('insufficient'):
        return f"{name:<22} too few dates (n={m['n']})"
    h, e, k, ic = m['hit'], m['edge'], m['skill'], m['ic']
    verdict = 'short' if m['short'] else 'SKILL' if k['lo'] > 0 else ('INVERSE' if k['hi'] < 0 else 'no proof')
    s = (f"{name:<22} hit {h['mean']*100:5.1f}% [{h['lo']*100:4.1f},{h['hi']*100:4.1f}]"
         f"  up {m['always_up']*100:4.1f}%"
         f"  edge {e['mean']*100:+5.1f}pp [{e['lo']*100:+5.1f},{e['hi']*100:+5.1f}]"
         f"  skill {k['mean']*100:+5.1f}pp [{k['lo']*100:+5.1f},{k['hi']*100:+5.1f}] {verdict:<8}")
    s += f"  IC {ic['mean']:+.3f} [{ic['lo']:+.3f},{ic['hi']:+.3f}]" if ic else "  IC   n/a" + " " * 17
    return s + (f"  Sharpe {m['sharpe']:+.2f} (long {m['sharpe_always_long']:+.2f})"
                f"  n={m['n']} n_eff~{h['n_eff']:.0f}")
