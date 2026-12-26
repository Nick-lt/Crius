# crius_risk.py — Trading-edge risk layer for DT1 / RiderKronos
"""
Drop-in risk filter for quick 1R trading.

    from crius_risk import CriusRisk

    risk = CriusRisk()                 # loads the model on first use
    decision = risk.evaluate("NVDA")   # fetches live data
    decision = risk.evaluate_data("NVDA", macro_data, vix, micro_df)
    # {signal, regime, pred_1d, pred_5d, pred_8d, informed, confidence, size_mult, allow_trade, ...}

Size logic (long-only):
  - macro signal → regime mult (bear 0, neutral 0.5, bull 1)
  - pred_1d below the threshold, or refitted models disagreeing on the sign → no trade
  - confidence and spread scale the size

When the model has no usable signal its forecast is only a long-run average. It then
neither blocks nor boosts: the regime decides, at 3/4 of the size, and `reason` says so.
"""

import config
import forecaster
import numpy as np


BULL_THR = config.BULLISH_THRESHOLD  # 0.2
BEAR_THR = config.BEARISH_THRESHOLD  # -0.2

DEFAULT_1D_THRESH = 0.003   # skip if pred_1d < +0.3%
DEFAULT_CONF_THRESH = 0.60  # skip if confidence < 60%
DEFAULT_STD_CAP = 0.025     # if std > 2.5% -> shrink size


class CriusRisk:
    def __init__(self, lazy: bool = True, model=None):
        self.model = model
        if not lazy:
            self._ensure_loaded()

    def _ensure_loaded(self):
        if self.model is None:
            self.model = forecaster.load_model()

    def evaluate(self, symbol: str, threshold_1d: float = DEFAULT_1D_THRESH,
                 conf_thresh: float = DEFAULT_CONF_THRESH) -> dict:
        """
        Fetch live data and return the sizing decision.
        Heavy (yfinance) — cache the result for 60s if calling in a loop.
        """
        import fetch_data
        macro_data, vix = fetch_data.fetch_macro_data(lookback_days=config.LOOKBACK)
        micro_df = fetch_data.fetch_micro_data(symbol, lookback_days=config.LOOKBACK)
        return self.evaluate_data(symbol, macro_data, vix, micro_df,
                                  threshold_1d=threshold_1d, conf_thresh=conf_thresh)

    def evaluate_data(self, symbol: str, macro_data: dict, vix, micro_df,
                      threshold_1d: float = DEFAULT_1D_THRESH,
                      conf_thresh: float = DEFAULT_CONF_THRESH) -> dict:
        """Decision as of the last day in the data. Needs at least 61 days of history."""
        self._ensure_loaded()
        signal = self.model.signal(macro_data, vix)
        if signal > BULL_THR:
            regime, regime_mult = "BULL", 1.0
        elif signal > BEAR_THR:
            regime, regime_mult = "NEUTRAL", 0.5
        else:
            regime, regime_mult = "BEAR", 0.0

        f = self.model.stock_forecast(symbol, macro_data, vix, micro_df)
        pred = {h: (f[h] if f else None) for h in forecaster.HORIZONS}
        known = {h: bool(f and f['informed'][h]) for h in forecaster.HORIZONS}
        conf = f['confidence'] if f and f['confidence'] is not None else 0.5
        std = (f['std'] or 0.0) if f else 0.0

        block, note = [], []
        if regime_mult == 0.0:
            block.append("BEAR regime -> no new longs")
        if known[1] and pred[1] < threshold_1d:
            block.append(f"pred_1d {pred[1]:+.4f} < {threshold_1d}")
        if known[config.PRED_LEN] and conf < conf_thresh:
            block.append(f"conf {conf:.2f} < {conf_thresh}")
        if not any(known.values()):
            note.append("no usable stock forecast, sized by regime only")

        size_mult = regime_mult * (0.5 + 0.5 * conf)
        if std > DEFAULT_STD_CAP:
            size_mult *= max(0.3, 1.0 - (std - DEFAULT_STD_CAP) * 10)
        if known[1] and pred[1] > 0.015:      # strong 1d conviction
            size_mult *= 1.2

        return {
            "symbol": symbol,
            "signal": signal,
            "regime": regime,
            "regime_mult": regime_mult,
            "pred_1d": pred[1],
            "pred_5d": pred[5],
            "pred_8d": pred[8],
            "informed": any(known.values()),
            "confidence": float(conf),
            "pred_std": float(std),
            "horizons": list(forecaster.HORIZONS),
            "size_mult": 0.0 if block else float(np.clip(size_mult, 0.0, 1.0)),
            "allow_trade": not block,
            "reason": "; ".join(block or note) or "ok",
        }


# Convenience singleton for `from crius_risk import evaluate`
_default = None

def evaluate(symbol: str, **kw) -> dict:
    global _default
    if _default is None:
        _default = CriusRisk(lazy=True)
    return _default.evaluate(symbol, **kw)
