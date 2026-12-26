"""The ridge forecaster: finds a planted signal, admits when there is none, never looks ahead."""
import pickle
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import pytest

import build_forecast_cache as cache
import config
import forecaster as fc
from crius_risk import CriusRisk
from model.ridge import Ridge, fit_ridge
from synthetic import make_market


@pytest.fixture(scope='module')
def market():
    return make_market(700)


def _informed_model(symbols, forecast, signal=0.5):
    """Hand-made: always predicts `forecast`, claims to be informed."""
    n_macro = 3 * len(config.MACRO_SYMBOLS) + 2
    def ridge(value, stocks, n):
        return Ridge(np.full(stocks, value), np.ones(stocks), np.zeros(n), np.ones(n), np.zeros(n), 1.0)
    stock = {h: ridge(forecast, len(symbols), n_macro + 4) for h in fc.HORIZONS}
    return fc.RidgeForecaster(symbols, ridge(signal, 1, n_macro), stock, '2026-01-01', {8: [stock[8]] * 3})


def test_ridge_uses_a_real_feature_and_drops_noise():
    rng = np.random.default_rng(0)
    F = rng.normal(size=(1500, 6, 5))
    noise = rng.normal(size=(1500, 6))
    real = fit_ridge(F, .5 * F[:, :, 2] + noise, 1)
    assert real.informed and np.abs(real.weights).argmax() == 2
    none = fit_ridge(F, noise + .3, 1)
    assert not none.informed
    np.testing.assert_allclose(none.predict(F), np.broadcast_to(none.mean, noise.shape))


def test_stock_model_catches_a_planted_lead():
    """Positive control: 'no usable signal' on real data must not mean the model is blind."""
    macro, vix, micro = make_market(2000, lead=.6, seed=1)
    m = fc.RidgeForecaster.fit(macro, vix, micro, n_models=0, end=vix.index[1500]).stock_models[8]
    closes = fc._closes(micro, micro, vix.index)
    y = fc.forward_returns(closes, 8)[1510:-9]
    p = m.predict(fc.stock_features(fc.macro_features(macro, vix), closes))[1510:-9]
    assert m.informed and ((p - y) ** 2).mean() < .99 * ((m.mean - y) ** 2).mean()


def test_nothing_after_the_forecast_day_matters(market):
    macro, vix, micro = market
    k = 600
    poke = lambda d: pd.concat([d.iloc[:k + 1], d.iloc[k + 1:] * np.linspace(1.2, 3, len(d) - k - 1)[(...,) + (None,) * (d.ndim - 1)]])
    later = ({s: poke(d) for s, d in macro.items()}, poke(vix), {s: poke(d) for s, d in micro.items()})
    a = fc.stock_features(fc.macro_features(macro, vix), fc._closes(micro, micro, vix.index))
    b = fc.stock_features(fc.macro_features(*later[:2]), fc._closes(later[2], micro, vix.index))
    np.testing.assert_allclose(a[:k + 1], b[:k + 1])
    assert not np.allclose(a[k + 1], b[k + 1])                        # the change is visible after day k

    end = vix.index[k]                                                # and fitting stops at `end`
    m, n = (fc.RidgeForecaster.fit(*x, n_models=0, end=end) for x in (market, later))
    np.testing.assert_allclose(m.stock_models[8].mean, n.stock_models[8].mean)
    np.testing.assert_allclose(m.signal_model.weights, n.signal_model.weights)


def test_target_starts_at_the_next_close():
    c = pd.DataFrame({'A': [100., 200., 210., 220.]})
    np.testing.assert_allclose(fc.forward_returns(c, 1)[:2, 0], [210 / 200 - 1, 220 / 210 - 1])


def test_saved_model_gives_the_same_forecast(market, tmp_path):
    macro, vix, micro = market
    m = fc.RidgeForecaster.fit(*market, n_models=5)
    m.save(tmp_path / 'm.json')
    r = fc.load_model(tmp_path / 'm.json')
    assert r.signal(macro, vix) == m.signal(macro, vix)
    assert r.stock_forecast('NVDA', macro, vix, micro['NVDA']) == m.stock_forecast('NVDA', macro, vix, micro['NVDA'])
    assert r.stock_forecast('NOPE', macro, vix, micro['NVDA']) is None


def test_live_forecast_matches_history(market):
    macro, vix, micro = market
    m = fc.RidgeForecaster.fit(*market, n_models=0)
    assert m.stock_forecast('IYT', macro, vix, micro['IYT'])[8] == pytest.approx(
        m.stock_series(*market, 8)['IYT'].iloc[-1])


def test_cache_dates_are_the_session_they_were_known_before(market, tmp_path, monkeypatch):
    monkeypatch.setattr(cache, 'SIGNALS_CSV', tmp_path / 's.csv')
    monkeypatch.setattr(cache, 'MICRO_PKL', tmp_path / 'm.pkl')
    idx = market[1].index
    days = idx[500:]
    signal = pd.Series(np.arange(len(days)) / 1000, index=days)
    stocks = pd.DataFrame({'NVDA': signal * 2})
    informed = pd.Series(np.arange(len(days)) >= 100, index=days)
    monkeypatch.setattr(cache, 'out_of_sample', lambda *a, **k: (signal, stocks, informed))
    cache.build(market=market)
    s = pd.read_csv(tmp_path / 's.csv')
    assert s.date.iloc[0] == str(days[1].date()) and s.signal.iloc[0] == signal.iloc[0]
    assert pd.Timestamp(s.date.iloc[-1]) == days[-1] + pd.offsets.BDay()
    with open(tmp_path / 'm.pkl', 'rb') as f:
        c = pickle.load(f)
    assert len(c) == informed.sum()                                    # uninformed days left out
    assert c[('NVDA', days[101].date())] == stocks['NVDA'].iloc[100]


def test_risk_layer(market):
    macro, vix, micro = market
    ask = lambda model: CriusRisk(model=model).evaluate_data('NVDA', macro, vix, micro['NVDA'])
    assert ask(_informed_model(['NVDA'], .02))['size_mult'] == 1.0
    assert not ask(_informed_model(['NVDA'], -.02))['allow_trade']     # predicted fall
    assert not ask(_informed_model(['NVDA'], .02, signal=-.5))['allow_trade']
    unsure = _informed_model(['NVDA'], .0007, signal=0.)
    for m in unsure.stock_models.values():
        m.penalty = np.inf
    d = ask(unsure)                                                    # long-run average only
    assert d['allow_trade'] and 0 < d['size_mult'] < .5 and 'no usable' in d['reason']
