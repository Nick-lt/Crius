"""
Walk-forward test of the V3 model against simple baselines.

    python walk_forward.py [--folds 5] [--seeds 1] [--workers 4] [--no-net]

Each fold trains on the past only, early-stops on the end of that past, and
predicts the next block. A PRED_LEN gap keeps labels from crossing any cut.
Every prediction below is therefore made by a model that never saw its period -
encoder included.

  always_up     constant +
  momentum      own 20-day return, as in backtest.py
  thesis        no training at all: the beta-weighted 5-day move of the anchors, taken as
                the direction of the stock's next 8 days ("oil moved, transport follows")
  ridge_macro   ridge on anchor returns + VIX (what the V3 encoder can see)
  ridge_micro   ... + the stock's own returns and volatility
  ridge_link    ... + the correlation thesis: beta-weighted anchor move not yet
                followed by the stock ("oil moved, transport has not")
  v3            MacroForecasterAux + StockHeadGraph, retrained in every fold

Power, measured on simulated markets of this size: `skill` gives 0-3% false alarms
and catches a planted lead (corr 0.12 with 8-day returns) 69% of the time when the
signal is fixed in advance - but trained models miss that lead completely. 8 years hold
only ~250 independent 8-day periods. Prefer fixed, stated-in-advance rules to big nets.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import config
import corr_verify as cv
from eval_stats import date_bootstrap, evaluate_predictions, format_report
from market_data import load_market

L, H = config.LOOKBACK, config.PRED_LEN
HORIZONS = (1, 5, 8)


def build_panel(macro_data, vix, micro_data):
    """Everything indexed [day, stock]. Features use closes up to the day BEFORE entry."""
    idx = vix.index
    macro = cv.returns_frame({s: macro_data[s] for s in config.MACRO_SYMBOLS}, idx)
    micro = cv.returns_frame(micro_data, idx)
    close = pd.DataFrame({s: micro_data[s]['close'].reindex(idx) for s in micro})
    lm, ls = np.log1p(macro), np.log1p(micro)
    vol_m, vol_s = lm.rolling(60).std(), ls.rolling(60).std()

    macro_f = pd.concat([lm.rolling(k).sum() / (vol_m * np.sqrt(k)) for k in (5, 20)]
                        + [(np.log(vix) - np.log(vix).rolling(60).mean()).rename('vix'),
                           np.log(vix).diff(5).rename('dvix')], axis=1)
    own = [ls.rolling(k).sum() / (vol_s * np.sqrt(k)) for k in (5, 20, 60)]
    own.append(np.log(ls.rolling(10).std() / vol_s))
    link = []
    for k in (1, 5, 20):
        gap = pd.DataFrame(0.0, index=idx, columns=micro.columns)
        for a in macro:                       # rolling beta on each anchor, weighted by r^2
            cov = ls.rolling(60).cov(lm[a])
            r2 = (cov.div(vol_s).div(vol_m[a], axis=0)) ** 2
            gap += r2 * cov.div(vol_m[a] ** 2, axis=0).mul(lm[a].rolling(k).sum(), axis=0)
        if k == 5:
            thesis = gap
        link.append((gap / macro.shape[1] - ls.rolling(k).sum()) / (vol_s * np.sqrt(k)))

    S = micro.shape[1]
    lag = lambda d: d.shift(1).to_numpy()
    mf = np.repeat(lag(macro_f)[:, None, :], S, axis=1)
    of = np.stack([lag(f) for f in own], axis=2)
    kf = np.stack([lag(f) for f in link], axis=2)
    fwd = np.stack([(close.shift(-h) / close - 1).to_numpy() for h in HORIZONS], axis=2)
    days = np.arange(L, len(idx) - H)
    feats = {'ridge_macro': mf, 'ridge_micro': np.concatenate([mf, of], 2),
             'ridge_link': np.concatenate([mf, of, kf], 2)}
    return {'idx': idx, 'days': days, 'symbols': list(micro.columns), 'macro': macro, 'micro': micro,
            'fwd': fwd[days], 'mom': close.pct_change(20, fill_method=None).to_numpy()[days],
            'thesis': np.nan_to_num(lag(thesis)[days]),
            'feats': {k: v[days].astype(np.float64) for k, v in feats.items()}}


def folds(n: int, k: int, first: float = 0.4):
    """Expanding (train, val, test) position arrays."""
    edges = np.linspace(int(n * first), n, k + 1).astype(int)
    for a, b in zip(edges[:-1], edges[1:]):
        past = a - H
        v = int(past * 0.85)
        yield np.arange(0, v - H), np.arange(v, past), np.arange(a, b)


def fit_ridge(F, y, tr, va, te):
    """Pooled ridge on standardised targets with a per-stock mean. Penalty chosen on val."""
    D, S = y.shape
    def flat(ix):
        X, t = F[ix].reshape(len(ix) * S, -1), y[ix].reshape(-1)
        s = np.tile(np.arange(S), len(ix))
        ok = np.isfinite(X).all(1) & np.isfinite(t)
        return X, t, s, ok
    X, t, s, ok = flat(tr)
    X, t, s = X[ok], t[ok], s[ok]
    mu, sd = X.mean(0), X.std(0) + 1e-9
    clean = lambda Z: np.clip((Z - mu) / sd, -4, 4)
    m = np.array([t[s == i].mean() if (s == i).any() else t.mean() for i in range(S)])
    v = np.array([t[s == i].std() if (s == i).any() else t.std() for i in range(S)])
    Z = clean(X); G = Z.T @ Z; b = Z.T @ ((t - m[s]) / v[s])
    Xv, tv, sv, okv = flat(va)
    best = None
    for lam in np.array([.01, .1, 1, 10, 100]) * len(Z):
        w = np.linalg.solve(G + lam * np.eye(len(G)), b)
        err = np.mean((m[sv[okv]] + v[sv[okv]] * (clean(Xv[okv]) @ w) - tv[okv]) ** 2)
        if best is None or err < best[0]:
            best = (err, w)
    Xt = F[te].reshape(len(te) * S, -1)
    st = np.tile(np.arange(S), len(te))
    return (m[st] + v[st] * (clean(np.nan_to_num(Xt)) @ best[1])).reshape(len(te), S)


def fit_v3(X, macro_y, macro_aux, fwd, tr, va, te, seed):
    """The V3 recipe (same sizes, rates, patience) on one fold."""
    import torch
    from finetune.losses import direction_loss
    from model.macro_forecaster_aux import MacroForecasterAux
    from model.stock_head_graph import StockHeadGraph
    torch.set_num_threads(1); torch.manual_seed(seed)
    T = lambda a: torch.as_tensor(a, dtype=torch.float32)
    bce = torch.nn.functional.binary_cross_entropy_with_logits

    def train(model, params, loss, n, epochs, patience, batch):
        best, state, bad = np.inf, None, 0
        for _ in range(epochs):
            model.train()
            for ix in torch.randperm(n).split(batch):
                params.zero_grad(); loss('tr', ix).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); params.step()
            model.eval()
            with torch.no_grad():
                val = loss('va', None).item()
            if val < best:
                best, bad = val, 0
                state = {k: t.clone() for k, t in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        model.load_state_dict(state); model.eval()

    enc = MacroForecasterAux(n_features=X.shape[2], lookback=L, pred_len=H)
    D = {k: (T(X[i]), T(macro_y[i])[:, None], T(macro_aux[i])) for k, i in (('tr', tr), ('va', va))}
    def enc_loss(part, ix):
        x, y, a = D[part] if ix is None else (t[ix] for t in D[part])
        sig, aux = enc.forward_aux(x)
        return ((sig - y) ** 2).mean() + .3 * bce(aux[:, 0], a[:, 0]) + .2 * bce(aux[:, 1], a[:, 1])
    train(enc, torch.optim.AdamW(enc.parameters(), lr=1e-4, weight_decay=1e-4), enc_loss, len(tr), 60, 8, 64)

    S = fwd.shape[1]
    head = StockHeadGraph(S, d_model=64, embed_dim=16, horizons=list(HORIZONS))
    with torch.no_grad():
        R = {k: enc.encode(T(X[i])) for k, i in (('tr', tr), ('va', va), ('te', te))}
    P = {}
    for k, i in (('tr', tr), ('va', va)):
        y = fwd[i].reshape(-1, len(HORIZONS)); ok = np.isfinite(y).all(1)
        day, sym = np.divmod(np.arange(len(y))[ok], S)
        P[k] = (R[k][day], torch.as_tensor(sym), T(y[ok]))
    sigma = P['tr'][2].std(0)
    def head_loss(part, ix):
        r, s, y = P[part] if ix is None else (t[ix] for t in P[part])
        p = head(r, s)
        return .7 * (((p - y) / sigma) ** 2).mean() + .3 * direction_loss(p, y, sigma)
    train(head, torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4), head_loss,
          len(P['tr'][2]), 40, 6, 256)
    with torch.no_grad():
        n = len(te)
        out = head(R['te'].repeat_interleave(S, 0), torch.arange(S).repeat(n))[:, -1]
    return out.numpy().reshape(n, S)


def _v3_job(a):
    return fit_v3(*a)


def v3_windows(macro_data, vix, n):
    """First n windows of dataset_macro_v3._build_macro_window_v3, vectorised (~50x faster)."""
    from numpy.lib.stride_tricks import sliding_window_view
    from finetune.dataset_macro_v3 import MACRO_SYMBOLS, _get_global_corr
    win = lambda a: sliding_window_view(np.asarray(a, float), L, axis=0)[:n]     # [n, ..., L]
    z = lambda w, dd: (w - w.mean(-1, keepdims=True)) / (w.std(-1, ddof=dd, keepdims=True) + 1e-8)
    def rets(close):
        r = win(np.r_[0.0, close[1:] / close[:-1] - 1]).copy()
        r[:, 0] = 0.0                                  # no previous close inside the window
        return z(r, 0)[:, None]
    ohlcv = [z(win(macro_data[s][['open', 'high', 'low', 'close', 'volume']]), 1) for s in MACRO_SYMBOLS]
    ret = [rets(macro_data[s]['close'].to_numpy()) for s in MACRO_SYMBOLS]
    v = vix.to_numpy(float)
    corr = win(_get_global_corr(macro_data, vix.index).to_numpy())
    X = np.concatenate(ohlcv + ret + [z(win(v), 0)[:, None], rets(v), corr], axis=1)
    return X.transpose(0, 2, 1).astype(np.float32)


def v3_inputs(macro_data, vix, panel):
    from finetune.dataset_macro_v3 import WEIGHTS
    X = v3_windows(macro_data, vix, len(panel['days']))
    C = {s: macro_data[s]['close'].to_numpy() for s in WEIGHTS}
    ret = {s: C[s][panel['days'] + H] / C[s][panel['days']] - 1 for s in WEIGHTS}
    y = np.tanh(20 * sum(ret[s] * w for s, w in WEIGHTS.items()))
    return X, y, np.stack([ret['SPY'] > 0, ret['IWM'] > 0], 1).astype(np.float32)


def gate_study(panel, preds, te, thr=0.012):
    """
    Does a gate pick better entries than buying everything that day?
    Reported: mean 8-day return of picks minus that day's average stock.
    """
    macro, micro = panel['macro'].to_numpy(), panel['micro'].to_numpy()
    y, days = panel['fwd'][te][:, :, -1], panel['days'][te]
    r = np.zeros(y.shape); pval = np.ones(y.shape)
    for i, d in enumerate(days):
        w = slice(d - cv.WINDOW, d)
        for s in range(y.shape[1]):
            if np.isfinite(micro[w, s]).all():
                c, pval[i, s] = cv.max_corr_pvalue(micro[w, s], macro[w], n_flips=200)
                r[i, s] = c[np.abs(c).argmax()]
    old, new = np.abs(r) >= cv.CORR_THR, (np.abs(r) >= cv.CORR_THR) & (pval <= cv.ALPHA)
    rules = {'corr gate only (old)': old, 'corr gate only (verified)': new}
    for name, p in preds.items():
        rules[f'{name}: pred>thr, no gate'] = p >= thr
        rules[f'{name}: V3 rule corr*pred>0'] = old & (np.abs(p) >= thr) & (r * p > 0)
        rules[f'{name}: fixed gate'] = new & (p >= thr)
    excess = y - np.nanmean(y, axis=1, keepdims=True)
    lines = [f"  {'rule':<34}{'picked':>8}  excess 8d return, 95% CI"]
    for name, m in rules.items():
        i, s = np.nonzero(m & np.isfinite(y))
        if len(np.unique(i)) < 60:
            lines.append(f"  {name:<34}{len(i)/y.size*100:7.1f}%  too few dates")
            continue
        b = date_bootstrap(excess[i, s], i, 5 * H)
        lines.append(f"  {name:<34}{len(i)/y.size*100:7.1f}%  {b['mean']*100:+.2f}% "
                     f"[{b['lo']*100:+.2f},{b['hi']*100:+.2f}]")
    return '\n'.join(lines)


def run(macro_data, vix, micro_data, n_folds=5, seeds=1, workers=4, net=True) -> str:
    panel = build_panel(macro_data, vix, micro_data)
    y = panel['fwd'][:, :, -1]
    fs = list(folds(len(y), n_folds))
    te = np.concatenate([f[2] for f in fs])
    preds = {k: np.concatenate([fit_ridge(F, y, *f) for f in fs]) for k, F in panel['feats'].items()}
    if net:
        X, my, ma = v3_inputs(macro_data, vix, panel)
        jobs = [(X, my, ma, panel['fwd'], *f, s) for s in range(seeds) for f in fs]
        with ProcessPoolExecutor(workers) as ex:
            res = list(ex.map(_v3_job, jobs))
        preds['v3'] = np.mean([np.concatenate(res[s * n_folds:(s + 1) * n_folds])
                               for s in range(seeds)], axis=0)
    ok = np.isfinite(y[te])
    date = np.repeat(te[:, None], y.shape[1], 1)[ok]
    show = {'always_up': np.ones_like(y[te]), 'momentum': np.nan_to_num(panel['mom'][te]),
            'thesis': panel['thesis'][te], **preds}
    d = panel['idx'][panel['days'][te]]
    out = [f"Walk-forward, {n_folds} folds, {d[0].date()} to {d[-1].date()}, "
           f"{len(te)} days x {y.shape[1]} stocks, 95% CI by date blocks", ""]
    for name, p in show.items():
        out.append(format_report(name, evaluate_predictions(p[ok], y[te][ok], date, H)))
    out += ["", "MSE relative to predicting zero (below 1 = better):",
            "  " + "  ".join(f"{k} {np.mean((p[ok]-y[te][ok])**2)/np.mean(y[te][ok]**2):.4f}"
                             for k, p in preds.items())]
    out += ["", "Entry gates:", gate_study(panel, {k: preds[k] for k in ('ridge_link', 'v3') if k in preds}, te)]
    return '\n'.join(out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--seeds', type=int, default=1)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--no-net', action='store_true', help='baselines only')
    a = ap.parse_args()
    text = run(*load_market(), a.folds, a.seeds, a.workers, not a.no_net)
    print(text)
    Path('outputs').mkdir(exist_ok=True)
    Path('outputs/walk_forward.txt').write_text(text + '\n', encoding='utf8')
