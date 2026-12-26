"""
Correlation audit: four questions, from weakest to strongest claim.

    python verify_correlations.py            # prints, and writes outputs/corr_report.md

  1. Existence    How often would the gate admit noise? How often real stocks?
  2. Specificity  Is the link anything beyond "both follow the market"?
  3. Persistence  Is the correlation still there in the next 60 days?
  4. Prediction   Does an anchor's past move say anything about the stock's next 8 days?

No model is involved, so nothing here can be overfitted by training.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import config
import corr_verify as cv
from market_data import load_market


def existence(micro: pd.DataFrame, macro: pd.DataFrame, step: int = 5, seed: int = 0) -> pd.DataFrame:
    """Admission rates for real stocks and for the same stocks with random signs."""
    signs = np.random.default_rng(seed).choice([-1.0, 1.0], size=micro.shape)
    rows = []
    for label, data in (('real', micro), ('placebo', micro * signs)):
        for end in range(cv.WINDOW + 1, len(data) + 1, step):
            Y = macro.iloc[end - cv.WINDOW:end]
            for s in data:
                v = cv.verify_link(data[s].iloc[end - cv.WINDOW:end], Y, n_flips=200)
                if v.anchor:
                    rows.append((label, s, v.anchor, abs(v.corr), v.p_value, v.admitted))
    return pd.DataFrame(rows, columns=['data', 'symbol', 'anchor', 'abs_r', 'p', 'admitted'])


def md(df: pd.DataFrame, fmt: str = '{:.2f}') -> str:
    d = df.copy()
    for c in d.select_dtypes('float'):
        d[c] = d[c].map(lambda v: '–' if pd.isna(v) else fmt.format(v))
    d = d.astype(str)
    lines = ['| ' + ' | '.join(d.columns) + ' |', '|' + '---|' * len(d.columns)]
    return '\n'.join(lines + ['| ' + ' | '.join(r) + ' |' for r in d.to_numpy()])


def build_report(macro_data, vix, micro_data) -> str:
    idx = vix.index
    macro = cv.returns_frame({s: macro_data[s] for s in config.MACRO_SYMBOLS}, idx)
    micro = cv.returns_frame(micro_data, idx)
    out = [f"# Correlation audit\n\n{idx[0].date()} to {idx[-1].date()}, {len(idx)} days, "
           f"{micro.shape[1]} stocks, {macro.shape[1]} anchors.\n"]

    ex = existence(micro, macro)
    t = ex.groupby('data').agg(old_gate=('abs_r', lambda r: (r >= cv.CORR_THR).mean() * 100),
                               verified=('admitted', lambda a: a.mean() * 100)).reset_index()
    out += ["## 1. Existence\n\nShare of (stock, date) pairs admitted, %. "
            "Placebo = the same returns with random signs, so any link is luck.\n", md(t, '{:.1f}')]
    top = ex[ex.data == 'real'].anchor.value_counts(normalize=True).mul(100)
    out += ["\nStrongest anchor, % of pairs: " + ", ".join(f"{a} {v:.0f}" for a, v in top.items())]

    pe = cv.persistence(micro, macro)
    g = pe.groupby('anchor')
    t = pd.DataFrame({
        'mean r': g.r_now.mean(), 'r beyond SPY': g.partial_now.mean(),
        '|r beyond SPY|>=0.25, %': g.partial_now.apply(lambda x: (x.abs() >= .25).mean() * 100
                                                       if x.notna().any() else np.nan),
    }).reindex(macro.columns).reset_index(names='anchor')
    out += ["\n## 2. Specificity\n\nAverage 60d correlation with the stocks, and what is left "
            "after removing SPY from both sides.\n", md(t)]
    links = pe.dropna(subset=['partial_now']).groupby(['symbol', 'anchor']).agg(
        r=('r_now', 'mean'), beyond_SPY=('partial_now', 'mean'),
        same_sign=('partial_now', lambda x: max((x > 0).mean(), (x < 0).mean()) * 100)).reset_index()
    links = links.reindex(links.beyond_SPY.abs().sort_values(ascending=False).index)
    out += ["\nStrongest links beyond the market (same_sign = % of windows sharing a sign):\n",
            md(links.head(12))]
    thesis = links[(links.symbol == 'IYT') & (links.anchor == 'XLE')]
    if len(thesis):
        out += ["\nThe founding thesis, oil -> transport (IYT vs XLE):\n", md(thesis)]

    rows = []
    for name, now, nxt in (('raw r', pe.r_now, pe.r_next), ('beyond SPY', pe.partial_now, pe.partial_next)):
        ok = now.notna() & nxt.notna()
        for lo, hi in ((0, .25), (.25, .4), (.4, .6), (.6, 1.01)):
            m = ok & (now.abs() >= lo) & (now.abs() < hi)
            if m.sum() >= 20:
                rows.append((name, f"{lo:.2f}-{min(hi, 1):.2f}", int(m.sum()), now[m].abs().mean(),
                             (np.sign(now[m]) * nxt[m]).mean(),
                             (np.sign(now[m]) == np.sign(nxt[m])).mean() * 100))
    out += ["\n## 3. Persistence\n\nCorrelation now against the next, non-overlapping 60 days. "
            "'next' is signed: negative would mean the link flipped.\n",
            md(pd.DataFrame(rows, columns=['measure', '|r| now', 'pairs', 'now', 'next', 'same sign, %']))]

    ll = cv.lead_lag(micro, macro)
    split = int(len(idx) * .7)
    first = cv.lead_lag(micro.iloc[:split], macro.iloc[:split])
    later = cv.lead_lag(micro.iloc[split:], macro.iloc[split:])
    both = first.merge(later, on=['symbol', 'anchor', 'lag'], suffixes=('', '_later'))
    hits = both[both.p < .05]
    same = (np.sign(hits.r) == np.sign(hits.r_later)).mean() * 100 if len(hits) else float('nan')
    rep = ((hits.p_later < .05) & (np.sign(hits.r) == np.sign(hits.r_later))).mean() * 100 if len(hits) else float('nan')
    out += [f"\n## 4. Prediction\n\nAnchor's past 1/5/20-day return against the stock's next 8 days: "
            f"{len(ll)} tests.\n\n"
            f"- p < 0.05: {(ll.p < .05).sum()} ({(ll.p < .05).mean()*100:.1f}%; pure luck gives about 5%)\n"
            f"- survive multiple testing (FDR 10%): {int(ll.fdr.sum())}\n"
            f"- found in the first 70% of history (p < 0.05): {len(hits)}; of these "
            f"{same:.0f}% kept their sign later (luck: 50%), {rep:.0f}% were significant again (luck: 2.5%)\n"
            f"- median |r|: {ll.r.abs().median():.3f}, i.e. {ll.r.abs().median()**2*100:.2f}% of variance\n",
            "Strongest:\n", md(ll.sort_values('p').head(8)[['symbol', 'anchor', 'lag', 'r', 'p', 'fdr']], '{:.3f}')]
    t = ll[(ll.symbol == 'IYT') & (ll.anchor == 'XLE')]
    if len(t):
        out += ["\nOil -> transport as a forecast:\n", md(t[['symbol', 'anchor', 'lag', 'r', 'p', 'fdr']], '{:.3f}')]
    return '\n'.join(out) + '\n'


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='outputs/corr_report.md')
    args = ap.parse_args()
    report = build_report(*load_market())
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(report, encoding='utf8')
    print(report)
