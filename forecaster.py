"""
The forecasting model behind the CLI, library API, risk layer and gate.

    model = forecaster.load_model()                 # after finetune/train_ridge.py
    model.signal(macro_data, vix)                   # macro signal in [-1, +1]
    model.stock_forecast("NVDA", macro_data, vix, micro_df)

Timing: features use closes up to and including day t. The forecast covers the
`h` trading days that start at the NEXT close, so it can be acted on.

Always check `informed`. When validation finds no usable feature the forecast is just
the stock's long-run average: right for a chart, but NOT a reason to trade or to
refuse a trade. That is the usual state of affairs - see README, Results.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import config
from model.ridge import Ridge, bootstrap_ridge, fit_ridge

HORIZONS = (1, 5, 8)
N_MODELS = 50
MODEL_FILE = Path(__file__).resolve().parent / config.RIDGE_PATH


# ── features ─────────────────────────────────────────────────────────────

def _trend(log_ret: pd.DataFrame, windows=(5, 20, 60)) -> list[pd.DataFrame]:
    """Moves over several windows, in units of the asset's own volatility."""
    vol = log_ret.rolling(60).std()
    return [log_ret.rolling(k).sum() / (vol * np.sqrt(k)) for k in windows]


def _closes(data: dict, symbols, idx) -> pd.DataFrame:
    return pd.DataFrame({s: data[s]['close'].reindex(idx) for s in symbols})


def macro_features(macro_data: dict, vix: pd.Series) -> np.ndarray:
    """[days, features] for every day of vix.index."""
    r = np.log(_closes(macro_data, config.MACRO_SYMBOLS, vix.index)).diff()
    lv = np.log(vix)
    parts = _trend(r) + [(lv - lv.rolling(60).mean()).to_frame(), lv.diff(5).to_frame()]
    return np.concatenate([p.to_numpy() for p in parts], axis=1)


def stock_features(macro_f: np.ndarray, closes: pd.DataFrame) -> np.ndarray:
    """[days, stocks, features]: macro features plus the stock's own trend and volatility."""
    r = np.log(closes).diff()
    own = _trend(r) + [np.log(r.rolling(10).std() / r.rolling(60).std())]
    own = np.stack([o.to_numpy() for o in own], axis=2)
    macro = np.broadcast_to(macro_f[:, None, :], (*closes.shape, macro_f.shape[1]))
    return np.concatenate([macro, own], axis=2)


def forward_returns(closes: pd.DataFrame, horizon: int) -> np.ndarray:
    entry = closes.shift(-1)
    return (closes.shift(-1 - horizon) / entry - 1).to_numpy()


def macro_target(macro_data: dict, vix: pd.Series, horizon: int = config.PRED_LEN) -> np.ndarray:
    """Weighted forward move of the anchors, squashed to [-1, 1]. [days, 1]"""
    c = _closes(macro_data, config.MACRO_WEIGHTS, vix.index)
    return np.tanh(20 * forward_returns(c, horizon) @ np.array(list(config.MACRO_WEIGHTS.values())))[:, None]


# ── model ────────────────────────────────────────────────────────────────

class RidgeForecaster:
    def __init__(self, symbols, signal_model, stock_models, trained_to, ensemble=None):
        self.symbols = list(symbols)
        self.signal_model = signal_model
        self.stock_models = stock_models          # {horizon: Ridge}
        self.ensemble = ensemble or {}            # {horizon: [Ridge, ...]}
        self.trained_to = trained_to              # last date whose data was used

    @classmethod
    def fit(cls, macro_data, vix, micro_data, n_models: int = N_MODELS, end=None):
        """Uses nothing dated after `end`."""
        if end is not None:
            macro_data = {s: d.loc[:end] for s, d in macro_data.items()}
            micro_data = {s: d.loc[:end] for s, d in micro_data.items()}
            vix = vix.loc[:end]
        closes = _closes(micro_data, micro_data, vix.index)
        mf = macro_features(macro_data, vix)
        sf = stock_features(mf, closes)
        signal = fit_ridge(mf[:, None, :], macro_target(macro_data, vix), config.PRED_LEN)
        models, ensemble = {}, {}
        for h in HORIZONS:
            y = forward_returns(closes, h)
            models[h] = fit_ridge(sf, y, h)
            ensemble[h] = bootstrap_ridge(sf, y, h, models[h].penalty, n_models) if n_models else []
        return cls(closes.columns, signal, models, str(vix.index[-1].date()), ensemble)

    # whole history
    def signal_series(self, macro_data, vix) -> pd.Series:
        p = self.signal_model.predict(macro_features(macro_data, vix)[:, None, :])[:, 0]
        return pd.Series(np.clip(p, -1, 1), index=vix.index, name='signal')

    def stock_series(self, macro_data, vix, micro_data, horizon: int) -> pd.DataFrame:
        closes = _closes(micro_data, self.symbols, vix.index)
        p = self.stock_models[horizon].predict(stock_features(macro_features(macro_data, vix), closes))
        return pd.DataFrame(p, index=vix.index, columns=self.symbols)

    # latest day
    def signal(self, macro_data, vix) -> float:
        s = float(self.signal_series(macro_data, vix).iloc[-1])
        if not np.isfinite(s):
            raise ValueError("Not enough macro history: at least 61 common days are needed.")
        return s

    def stock_forecast(self, symbol, macro_data, vix, micro_df) -> dict | None:
        """
        {horizon: return, 'informed': {horizon: bool}, 'std', 'confidence'}, or None
        for a stock not trained on.

        std: spread of the forecast across refitted models. confidence: share of them
        agreeing on the sign, None when not informed. Neither is the odds of a rise.
        """
        if symbol not in self.symbols:
            return None
        i = self.symbols.index(symbol)
        closes = micro_df['close'].reindex(vix.index).to_frame(symbol)
        f = stock_features(macro_features(macro_data, vix), closes)[-1:]
        one = lambda m: float(m.predict(f)[0, i])
        out = {h: one(m) for h, m in self.stock_models.items()}
        if not np.isfinite(list(out.values())).all():
            return None
        out |= {'informed': {k: m.informed for k, m in self.stock_models.items()},
                'std': None, 'confidence': None}
        h = config.PRED_LEN
        votes = np.array([one(m) for m in self.ensemble.get(h, [])])
        if len(votes):
            out['std'] = float(votes.std())
            if out['informed'][h]:
                out['confidence'] = float(np.mean((votes > 0) == (out[h] > 0)))
        return out

    # storage: plain JSON, readable and safe to load
    def save(self, path=MODEL_FILE):
        path = Path(path)
        enc = lambda m: {k: (v.tolist() if isinstance(v, np.ndarray) else str(v)) for k, v in vars(m).items()}
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', encoding='utf8') as f:
            json.dump({'symbols': self.symbols, 'trained_to': self.trained_to,
                       'anchors': config.MACRO_SYMBOLS, 'signal': enc(self.signal_model),
                       'stocks': {h: enc(m) for h, m in self.stock_models.items()},
                       'ensemble': {h: [enc(m) for m in ms] for h, ms in self.ensemble.items()}}, f)

    @classmethod
    def load(cls, path=MODEL_FILE):
        with open(path, encoding='utf8') as f:
            d = json.load(f)
        if d['anchors'] != config.MACRO_SYMBOLS:
            raise ValueError("config.MACRO_SYMBOLS changed since training. Run finetune/train_ridge.py.")
        dec = lambda m: Ridge(**{k: (np.array(v) if isinstance(v, list) else float(v)) for k, v in m.items()})
        return cls(d['symbols'], dec(d['signal']), {int(h): dec(m) for h, m in d['stocks'].items()},
                   d['trained_to'], {int(h): [dec(m) for m in ms] for h, ms in d['ensemble'].items()})


def load_model(path=MODEL_FILE) -> RidgeForecaster:
    if not Path(path).exists():
        print(f"No trained model at {path}. Run: python finetune/train_ridge.py")
        raise SystemExit(1)
    return RidgeForecaster.load(path)


# ── honest history ───────────────────────────────────────────────────────

def out_of_sample(macro_data, vix, micro_data, start: str, refit_days: int = 63):
    """
    What the model would have said on each day from `start`, refitted every
    `refit_days` on data up to the day before.
    -> (signal Series, 8-day forecasts DataFrame, informed Series of bool)
    """
    idx = vix.index
    first = max(int(idx.searchsorted(pd.Timestamp(start))), 300)
    signals, stocks, informed = [], [], []
    for a in range(first, len(idx), refit_days):
        block = idx[a:a + refit_days]
        m = RidgeForecaster.fit(macro_data, vix, micro_data, n_models=0, end=idx[a - 1])
        signals.append(m.signal_series(macro_data, vix).loc[block])
        stocks.append(m.stock_series(macro_data, vix, micro_data, config.PRED_LEN).loc[block])
        informed.append(pd.Series(m.stock_models[config.PRED_LEN].informed, index=block))
    return pd.concat(signals), pd.concat(stocks), pd.concat(informed)
