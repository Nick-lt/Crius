"""Statistical behaviour of the correlation tests, on data with known answers."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

import corr_verify as cv
import eval_stats as es

ANCHORS = ['SPY', 'IWM', 'TLT', 'IEF', 'HYG', 'GLD', 'UUP', 'XLE']


def _frame(a, cols):
    return pd.DataFrame(a, index=pd.bdate_range('2020-01-01', periods=len(a)), columns=cols)


def test_noise_is_rejected_at_the_stated_rate():
    """The old |r|>=0.25 rule admits ~38% of noise; the verified gate about 5%."""
    rng = np.random.default_rng(1)
    old = new = 0
    n = 600
    for _ in range(n):
        vol = np.exp(np.cumsum(rng.normal(0, .15, 60)))        # shared volatility regime
        x, Y = rng.normal(size=60) * vol, rng.normal(size=(60, 8)) * vol[:, None]
        v = cv.verify_link(_frame(x[:, None], ['x'])['x'], _frame(Y, ANCHORS), n_flips=200)
        old += abs(v.corr) >= 0.25
        new += v.admitted
    assert old / n > 0.30
    assert new / n < 0.08


def test_real_link_is_admitted_with_right_anchor_and_sign():
    rng = np.random.default_rng(2)
    Y = rng.normal(size=(60, 8))
    x = -0.7 * Y[:, 6] + 0.7 * rng.normal(size=60)
    v = cv.verify_link(_frame(x[:, None], ['x'])['x'], _frame(Y, ANCHORS))
    assert v.admitted and v.anchor == 'UUP' and v.corr < -0.4


def test_partial_corr_removes_a_market_only_link():
    rng = np.random.default_rng(3)
    m = rng.normal(size=5000)
    x, y = m + rng.normal(size=5000), m + rng.normal(size=5000)
    assert np.corrcoef(x, y)[0, 1] > 0.45
    assert abs(cv.partial_corr(x, y, m)) < 0.05


def test_gate_direction_comes_from_the_stock_prediction():
    """V3 went long on a predicted FALL whenever the anchor correlation was negative."""
    for corr in (+0.6, -0.6):
        assert cv.gate_multiplier(+0.03, corr, True, 1.0, 0.012) > 0.8
        assert cv.gate_multiplier(-0.03, corr, True, 1.0, 0.012) == 0.0
    assert cv.gate_multiplier(+0.03, 0.6, False, 1.0, 0.012) == 0.0


def test_lead_lag_finds_a_planted_lead_and_little_else():
    rng = np.random.default_rng(4)
    T = 1500
    Y = rng.normal(0, .01, (T, 8))
    X = rng.normal(0, .01, (T, 6))
    X[5:, 0] += 0.35 * Y[:-5, 7]                    # XLE leads S0 by 5 days
    res, _ = cv.lead_lag(_frame(X, [f'S{i}' for i in range(6)]), _frame(Y, ANCHORS), n_flips=2000)
    found = res[res.fdr]
    assert ((found.symbol == 'S0') & (found.anchor == 'XLE')).any()
    assert ((found.symbol != 'S0') | (found.anchor != 'XLE')).sum() <= 2
    assert (res[res.symbol != 'S0'].p < 0.05).mean() < 0.12


def test_lead_lag_is_not_fooled_by_shared_volatility():
    """One market factor with violent volatility regimes and no predictability."""
    rate, omni = [], []
    for seed in range(20):
        rng = np.random.default_rng(100 + seed)
        T = 1200
        vol = .01 * np.exp(1.2 * np.sin(np.arange(T) / 60) + .3 * rng.normal(size=T))
        m = rng.normal(size=(T, 1))
        X = (m + rng.normal(size=(T, 6))) * vol[:, None]
        Y = (m + rng.normal(size=(T, 8))) * vol[:, None]
        res, _ = cv.lead_lag(_frame(X, [f'S{i}' for i in range(6)]), _frame(Y, ANCHORS), n_flips=100)
        rate.append((res.p < .05).mean()); omni.append(res.attrs['omnibus_p'] < .05)
    assert np.mean(rate) < 0.09
    assert np.mean(omni) <= 0.15


def test_date_bootstrap_covers_where_the_naive_interval_does_not():
    """No-skill signal, 18 correlated names, overlapping 8-day returns."""
    rng = np.random.default_rng(5)
    naive = ours = 0
    n = 150
    for _ in range(n):
        T = 320
        r = np.sqrt(.45) * rng.normal(size=(T + 8, 1)) + np.sqrt(.55) * rng.normal(size=(T + 8, 18))
        c = np.vstack([np.zeros(18), r.cumsum(0)])
        fwd = (c[9:] - c[1:-8])[:T]
        s = np.zeros(T)
        for t in range(1, T):
            s[t] = .9 * s[t - 1] + rng.normal()
        hit = (s[:, None] > 0) == (fwd > 0)
        ci = es.date_bootstrap(hit.ravel(), np.repeat(np.arange(T), 18), block=40, n_boot=400)
        ours += ci['lo'] <= .5 <= ci['hi']
        naive += abs(hit.mean() - .5) <= 1.96 * np.sqrt(.25 / hit.size)
    assert naive / n < 0.5
    assert ours / n > 0.88


def test_short_samples_never_claim_skill():
    d = np.repeat(np.arange(100), 5)
    a = np.random.default_rng(7).normal(size=500)
    m = es.evaluate_predictions(a, a, d, horizon=8)          # perfect foresight, 100 days
    assert m['short'] and 'SKILL' not in es.format_report('x', m)


def test_always_long_has_zero_edge_and_skill():
    rng = np.random.default_rng(6)
    d = np.repeat(np.arange(300), 10)
    a = rng.normal(.005, .05, 3000)
    m = es.evaluate_predictions(np.full(3000, .01), a, d, horizon=8)
    assert m['edge']['mean'] == 0 and m['skill']['mean'] == 0 and m['hit']['mean'] > .5


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('PASS', name)
