# crius_risk.py — Trading-edge risk layer for DT1 / RiderKronos
"""
Drop-in risk filter for quick 1R trading (your style).

Usage inside RiderKronos_v5 / DT1 harness:

    from crius_risk import CriusRisk

    risk = CriusRisk()  # lazy-loads encoder+head once
    # inside position sizing:
    decision = risk.evaluate("NVDA")  # or risk.evaluate_for_tensor(tensor, "NVDA")
    # decision = {signal, pred_1d, pred_5d, pred_8d, confidence, size_mult, allow_trade}

Size logic (tunable):
  - signal ∈ [-1,1] → regime mult (bear=0, neutral=0.5, bull=1)
  - confidence ∈ [0,1] (MC dropout agreement) → scales size
  - pred_1d threshold → skip weak or negative forecasts (long-only)
  - pred_std → if high uncertainty, shrink

This is the "quick 1R wins" wiring: 1d head decides, 8d is context.
"""

import config
import run_model
import torch
import numpy as np


BULL_THR = config.BULLISH_THRESHOLD  # 0.2
BEAR_THR = config.BEARISH_THRESHOLD  # -0.2

# Tuned from backtest: fee 5bps, threshold 0.005 gave +58.6 vs +62 raw
DEFAULT_1D_THRESH = 0.003   # skip if pred_1d < +0.3%
DEFAULT_CONF_THRESH = 0.60  # skip if confidence < 60%
DEFAULT_STD_CAP = 0.025     # if std > 2.5% -> halve size


class CriusRisk:
    def __init__(self, use_multi: bool = True, lazy: bool = True):
        self.use_multi = use_multi
        self.encoder = None
        self.head = None
        self.head_multi = None
        self.sym_to_idx = None
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if not lazy:
            self._ensure_loaded()

    def _ensure_loaded(self):
        if self.encoder is not None:
            return
        # try multi first
        try:
            from model.stock_head_multi import StockHeadMulti
            import os
            mp = "outputs/models/stock_heads/multi_hit.pt"
            if not os.path.exists(mp):
                mp = "outputs/models/stock_heads/multi.pt"
            if os.path.exists(mp) and self.use_multi:
                ckpt = torch.load(mp, map_location=self.device, weights_only=False)
                h = StockHeadMulti(len(ckpt['symbol_names']), ckpt['d_model'],
                                   ckpt['embed_dim'], horizons=ckpt['horizons'])
                h.load_state_dict(ckpt['model_state_dict'])
                h.to(self.device).eval()
                self.head_multi = h
                self.sym_to_idx = {s: i for i, s in enumerate(ckpt['symbol_names'])}
                # still need encoder
                self.encoder = run_model.load_model(device=self.device)
                return
        except Exception as e:
            # fall through to single head
            pass
        # fallback: single head
        self.encoder, self.head, self.sym_to_idx = run_model.load_stock_head(device=self.device)
        if self.encoder is None:
            # no head at all — encoder still useful for signal
            self.encoder = run_model.load_model(device=self.device)

    def evaluate(self, symbol: str, threshold_1d: float = DEFAULT_1D_THRESH,
                 conf_thresh: float = DEFAULT_CONF_THRESH) -> dict:
        """
        Full pipeline: fetch live data, infer, return sizing decision.
        Heavy (yfinance) — cache result for 60s if calling in loop.
        """
        import fetch_data, project_micro, time
        macro_data, vix = fetch_data.fetch_macro_data(lookback_days=config.LOOKBACK)
        micro_df = fetch_data.fetch_micro_data(symbol, lookback_days=config.LOOKBACK)
        tensor = run_model.build_feature_tensor(macro_data, vix, lookback=config.LOOKBACK)
        return self.evaluate_for_tensor(tensor, symbol, macro_data, micro_df, vix,
                                        threshold_1d=threshold_1d, conf_thresh=conf_thresh)

    def evaluate_for_tensor(self, tensor: torch.Tensor, symbol: str,
                            macro_data=None, micro_df=None, vix=None,
                            threshold_1d: float = DEFAULT_1D_THRESH,
                            conf_thresh: float = DEFAULT_CONF_THRESH) -> dict:
        """
        Lightweight: caller already built tensor (walk-forward backtest).
        """
        self._ensure_loaded()
        signal = run_model.predict_signal(self.encoder, tensor)

        # regime mult
        if signal > BULL_THR:
            regime_mult = 1.0
            regime = "BULL"
        elif signal > BEAR_THR:
            regime_mult = 0.5
            regime = "NEUTRAL"
        else:
            regime_mult = 0.0
            regime = "BEAR"

        # per-stock predictions
        pred_1d = pred_5d = pred_8d = None
        conf = 1.0
        std = 0.0
        horizons = [config.PRED_LEN]

        if symbol in (self.sym_to_idx or {}):
            idx = self.sym_to_idx[symbol]
            head = self.head_multi if self.head_multi is not None else self.head
            if head is not None:
                # multi or single
                try:
                    md = run_model.predict_multi_return(self.encoder, head, tensor, idx)
                    horizons = md["horizons"]
                    # map 1,5,8
                    for h in horizons:
                        if h == 1:
                            pred_1d = md[h]
                        elif h == 5:
                            pred_5d = md[h]
                        elif h == 8:
                            pred_8d = md[h]
                    # if only 8d head, pred_1d stays None -> use 8d as proxy
                    if pred_1d is None and 8 in md:
                        pred_1d = md[8] * (1/8)  # rough daily slice
                except Exception:
                    pass
                # confidence via MC dropout (only for single head today; multi uses same)
                try:
                    dist = run_model.predict_stock_return_distribution(
                        self.encoder, head if self.head is not None else self.head_multi,
                        tensor, idx, n_samples=20)
                    conf = dist["confidence"]
                    std = dist["std"]
                    if pred_8d is None:
                        pred_8d = dist["mean"]
                except Exception:
                    pass

        # sizing logic for quick 1R
        allow = True
        reason = []
        if regime_mult == 0.0:
            allow = False
            reason.append("BEAR regime -> no new longs")
        # long-only: a strongly NEGATIVE forecast must block, not pass as "conviction"
        if pred_1d is not None and pred_1d < threshold_1d:
            allow = False
            reason.append(f"pred_1d {pred_1d:+.4f} < {threshold_1d}")
        if conf < conf_thresh:
            allow = False
            reason.append(f"conf {conf:.2f} < {conf_thresh}")
        if std > DEFAULT_STD_CAP:
            # don't block, but shrink
            pass

        # size multiplier
        size_mult = regime_mult
        # confidence scaling
        size_mult *= (0.5 + 0.5 * conf)  # 0.5..1.0
        # uncertainty shrink
        if std > DEFAULT_STD_CAP:
            size_mult *= max(0.3, 1.0 - (std - DEFAULT_STD_CAP) * 10)
        # strong 1d conviction boost
        if pred_1d is not None and pred_1d > 0.015:
            size_mult = min(1.0, size_mult * 1.2)

        size_mult = float(np.clip(size_mult, 0.0, 1.0))

        return {
            "symbol": symbol,
            "signal": float(signal),
            "regime": regime,
            "regime_mult": regime_mult,
            "pred_1d": pred_1d,
            "pred_5d": pred_5d,
            "pred_8d": pred_8d,
            "confidence": float(conf),
            "pred_std": float(std),
            "horizons": horizons,
            "size_mult": size_mult if allow else 0.0,
            "allow_trade": allow,
            "reason": "; ".join(reason) if reason else "ok",
        }


# Convenience singleton for `from crius_risk import evaluate`
_default = None

def evaluate(symbol: str, **kw) -> dict:
    global _default
    if _default is None:
        _default = CriusRisk(lazy=True)
    return _default.evaluate(symbol, **kw)
