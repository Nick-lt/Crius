"""Splits, gate wiring, loss, look-ahead, and an end-to-end positive control."""
import datetime as dt
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch

import config
import crius_fetch_hist as gate
import run_model
import walk_forward as wf
from finetune.dataset_macro import MacroDataset, StockMacroDataset
from finetune.losses import direction_loss
from finetune.splits import split_stock_dataset, time_split
from model.stock_head_graph import StockHeadGraph
from synthetic import make_market


def test_encoder_never_trains_or_stops_on_head_test_dates():
    macro, vix, micro = make_market(500)
    micro = {'AAA': micro['TSLA'], 'NEW': micro['NVDA'].iloc[150:]}   # a later listing
    H, L = config.PRED_LEN, config.LOOKBACK
    enc_tr, enc_va, _ = time_split(len(MacroDataset(macro, vix)), gap=H)
    ds = StockMacroDataset(macro, vix, micro)
    tr, va, te = split_stock_dataset(ds)
    w = np.array(ds._window_idxs)
    assert len(tr) and len(va) and len(te)
    assert w[te].min() > enc_va[-1] + H                 # encoder labels end before head test
    assert w[tr].max() + H < w[va].min() and w[va].max() + H < w[te].min()


def test_cached_windows_are_identical_to_fresh_ones():
    from finetune.dataset_macro_v2 import MacroDatasetV2
    from finetune.dataset_macro_v2_aux import MacroDatasetV2Aux
    from finetune.dataset_macro_v3 import MacroDatasetV3
    macro, vix, _ = make_market(200)
    for cls in (MacroDataset, MacroDatasetV2, MacroDatasetV2Aux, MacroDatasetV3):
        ds = cls(macro, vix)
        ds[3]
        for cached, fresh in zip(ds[3], cls.__getitem__.__wrapped__(ds, 3)):
            assert torch.equal(cached, fresh)
        assert not torch.equal(ds[3][0], ds[4][0])


def test_walk_forward_folds_are_purged():
    for tr, va, te in wf.folds(1500, 5):
        assert tr[-1] + wf.H < va[0] and va[-1] + wf.H <= te[0]


def test_panel_features_do_not_see_the_entry_day_or_later():
    macro, vix, micro = make_market(420)
    base = wf.build_panel(macro, vix, micro)
    k = 100
    day = vix.index[base['days'][k]]
    # shock grows with time, so levels AND returns change from the entry day on
    def bump(df):
        f = pd.Series(1 + .1 * np.maximum(0, np.arange(len(df)) - df.index.get_loc(day) + 1), df.index)
        return df.mul(f, axis=0)
    poked = wf.build_panel({s: bump(d) for s, d in macro.items()}, bump(vix),
                           {s: bump(d) for s, d in micro.items()})
    for f in base['feats']:
        np.testing.assert_allclose(base['feats'][f][:k + 1], poked['feats'][f][:k + 1])
        assert not np.allclose(base['feats'][f][k + 1], poked['feats'][f][k + 1])   # the poke is visible


def test_fast_v3_windows_match_the_training_dataset():
    from finetune.dataset_macro_v3 import _build_macro_window_v3
    macro, vix, _ = make_market(300)
    X = wf.v3_windows(macro, vix, 150)
    for i in (0, 77, 149):
        ref = _build_macro_window_v3(macro, vix, vix.index, i, wf.L).numpy()
        np.testing.assert_allclose(X[i], ref, atol=2e-4)


def test_graph_head_does_not_mix_symbols():
    """Documents reality: this head has no cross-symbol channel."""
    torch.manual_seed(0)
    h = StockHeadGraph(18).eval()
    x, i = torch.randn(18, 64), torch.arange(18)
    y = x.clone(); y[5:] += 100
    assert torch.equal(h(x, i)[:5], h(y, i)[:5])


def test_direction_loss_has_its_optimum_at_the_true_mean():
    torch.manual_seed(0)
    mu, sigma = .012, .06
    r = mu + sigma * torch.randn(400_000)
    grid = torch.linspace(-.02, .05, 71)
    cal = grid[torch.stack([direction_loss(p.expand_as(r), r, sigma) for p in grid]).argmin()]
    assert abs(cal - mu) < .003


def _set_gate(corr, pred, p=0.001, day=dt.date(2026, 6, 5), signal=.5):
    gate._SIGNALS = pd.DataFrame({'date': [day], 'signal': [signal]})
    gate._SIGNALS_DICT = {str(day): signal}
    gate._CACHES = {'corr_cache_v3.pkl': {('X', day): {'SPY': .1, 'UUP': corr}},
                    'corr_pvalues_v1.pkl': {('X', day): p},
                    'micro_cache_v4.pkl': {('X', day): pred}}
    return day


def test_live_gate():
    try:
        for corr in (.6, -.6):
            d = _set_gate(corr, +.03); assert gate.crius_mult_for('X', d) > .8
            d = _set_gate(corr, -.03); assert gate.crius_mult_for('X', d) == 0
        d = _set_gate(.3, .03, p=.4); assert gate.crius_mult_for('X', d) == 0    # luck
        d = _set_gate(.6, .03, signal=-.5); assert gate.crius_mult_for('X', d) == 0
        d = _set_gate(.6, .03)                                                    # Friday
        assert gate.crius_mult_for('X', d + dt.timedelta(days=2)) > .8            # Sunday
        assert gate.crius_mult_for('X', d + dt.timedelta(days=30)) == 1.0         # fail-open
        assert any('link not checked' in m for m in gate._WARNED)
        gate._WARNED.clear()
        d = _set_gate(.6, None)                                                   # model has no opinion
        assert gate.crius_mult_for('X', d) > .8
        assert any('direction NOT checked' in m for m in gate._WARNED)
    finally:
        gate._CACHES, gate._SIGNALS, gate._SIGNALS_DICT = {}, None, None


def test_macro_window_from_eight_anchor_data_fits_the_model():
    """The rider backtest fed 41 features to a 36-feature model and hid the crash."""
    macro, vix, _ = make_market(200)
    assert len(macro) == 8
    x = run_model.build_feature_tensor(macro, vix, config.LOOKBACK)
    assert -1 <= run_model.predict_signal(run_model.MacroForecaster(), x) <= 1


def test_evaluation_finds_a_real_lead_and_ignores_a_fake_one():
    """Positive control: 'no proof' on real data must not mean the tool is blind."""
    skill = {}
    for lead in (0.0, .5):
        panel = wf.build_panel(*make_market(1500, lead=lead, seed=3))
        y = panel['fwd'][:, :, -1]
        xle = np.log1p(panel['macro']['XLE']).rolling(5).sum().shift(1).to_numpy()[panel['days']]
        p = np.repeat(xle[:, None], y.shape[1], 1)
        days = np.repeat(np.arange(len(y)), y.shape[1])
        skill[lead] = wf.evaluate_predictions(p.ravel(), y.ravel(), days, wf.H)['skill']
    assert skill[.5]['lo'] > 0
    assert skill[0.0]['lo'] <= 0 <= skill[0.0]['hi']


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('PASS', name)
