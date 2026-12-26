"""A made-up market with a known answer, for tests that need the whole pipeline."""
import numpy as np
import pandas as pd

import config


def make_market(T=900, lead=0.0, seed=0):
    """
    Stocks follow SPY plus own noise. With lead > 0, XLE's 5-day move also
    carries into every stock over the following days.
    """
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range('2021-01-04', periods=T)
    mkt = rng.normal(.0003, .01, T)
    beta = dict(SPY=1, IWM=1.1, HYG=.4, XLE=.8, TLT=-.2, IEF=-.1, GLD=0, UUP=-.2)

    def ohlcv(ret):
        c = 100 * np.exp(np.cumsum(ret))
        return pd.DataFrame({'open': c * (1 + rng.normal(0, .002, T)), 'high': c * 1.005,
                             'low': c * .995, 'close': c,
                             'volume': rng.integers(1e6, 1e7, T).astype(float)}, index=idx)
    mret = {s: beta[s] * mkt + rng.normal(0, .001 if s == 'SPY' else .007, T) for s in config.MACRO_SYMBOLS}
    past = pd.Series(mret['XLE']).rolling(5).sum().shift(1).fillna(0).to_numpy()
    micro = {s: ohlcv(1.1 * mkt + lead * past + rng.normal(0, .013, T)) for s in config.MICRO_SYMBOLS}
    vix = pd.Series(18 * np.exp(np.cumsum(rng.normal(0, .03, T)) * .3), index=idx, name='VIX')
    return {s: ohlcv(r) for s, r in mret.items()}, vix, micro
