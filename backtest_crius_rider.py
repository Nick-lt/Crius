"""
Backtest: Crius Macro Risk Layer + EMA Trend-Following.

Simulates the Rider v4 strategy on historical data, comparing:
  - WITH Crius: risk multiplier adjusts position size + stop tightness
  - WITHOUT Crius: always full risk (baseline)

Usage:
    python backtest_crius_rider.py

Requirements:
    - Crius MacroForecaster trained (outputs/models/macro_forecaster/best.pt)
    - yfinance data access
"""

import os
import sys
from pathlib import Path

# Ensure Crius is on sys.path
CRIUS_DIR = Path(__file__).resolve().parent
if str(CRIUS_DIR) not in sys.path:
    sys.path.insert(0, str(CRIUS_DIR))

import argparse
import math
import time
import numpy as np
import pandas as pd
import torch

os.environ["CRIUS_REPO_PATH"] = str(CRIUS_DIR)

# Set Crius to support mode (headless matplotlib)
import config
config.MODE = "support"

import fetch_data
import run_model


# ─── Crius Risk Config (mirroring riderkronos_v4.py) ────────────────────
CRIUS_BULL_THRESHOLD  = 0.20
CRIUS_BEAR_THRESHOLD  = -0.20
CRIUS_NEUTRAL_ALLOC   = 0.50
CRIUS_BEAR_STOP_MULT  = 0.65
CRIUS_NEUTRAL_STOP_MULT = 0.80
CRIUS_BULL_ALLOC_BOOST  = 1.00
# ─────────────────────────────────────────────────────────────────────────

# EMA params (matching riderkronos_v4.py)
EMA_FAST = 20
EMA_SLOW = 50
ATR_PERIOD = 14
MIN_TREND_STRENGTH = 5
MAX_POSITIONS = 5
MAX_SINGLE_POSITION_PCT = 0.30
CAPITAL = 100_000.0  # starting capital
TRAILING_ACTIVATION = 0.005
TRAILING_ATR_MULT = 0.8
TRAILING_ATR_MAX_PCT = 0.012
BREAKEVEN_FLOOR = 0.001
PER_SYMBOL_PROFIT_FULL = 0.03

# Symbols to trade
TREND_SYMBOLS = config.MICRO_SYMBOLS  # 18 symbols


def crius_label(signal: float) -> str:
    if signal > CRIUS_BULL_THRESHOLD:
        return "BULLISH"
    elif signal < CRIUS_BEAR_THRESHOLD:
        return "BEARISH"
    return "NEUTRAL"


def crius_risk_mult(signal: float) -> float:
    if signal > CRIUS_BULL_THRESHOLD:
        return CRIUS_BULL_ALLOC_BOOST
    elif signal > CRIUS_BEAR_THRESHOLD:
        return CRIUS_NEUTRAL_ALLOC
    return 0.0


def crius_stop_mult(signal: float) -> float:
    if signal > CRIUS_BULL_THRESHOLD:
        return 1.0
    elif signal > CRIUS_BEAR_THRESHOLD:
        return CRIUS_NEUTRAL_STOP_MULT
    return CRIUS_BEAR_STOP_MULT


def compute_trend(hist: pd.DataFrame) -> dict:
    """Compute EMA20/50 trend strength (matching TrendAnalyzer in riderkronos_v4.py)."""
    close = hist["close"]
    high = hist["high"]
    low = hist["low"]

    if len(close) < 50:
        return {"strength": 0, "buy_allowed": False, "ema20": None, "ema50": None,
                "atr": 0, "atr_pct": 0, "near_20d_high_pct": -100}

    current = float(close.iloc[-1])
    ema20 = float(close.ewm(span=EMA_FAST).mean().iloc[-1])
    ema50 = float(close.ewm(span=EMA_SLOW).mean().iloc[-1])

    tr = np.maximum(
        high - low,
        np.maximum(abs(high - close.shift(1)), abs(low - close.shift(1)))
    )
    atr = float(pd.Series(tr.values).rolling(ATR_PERIOD).mean().iloc[-1])
    atr_pct = (atr / current) * 100 if current > 0 else 0

    if current > ema20 > ema50:
        d20 = (current - ema20) / ema20 * 100
        d50 = (ema20 - ema50) / ema50 * 100
        if d20 > 2 and d50 > 3:
            strength = 10
        elif d20 > 1:
            strength = 8
        else:
            strength = 6
    elif current > ema20:
        strength = 4
    elif current > ema50:
        strength = 2
    elif current < ema20 < ema50:
        strength = -8
    else:
        strength = -4

    high_20d = float(high.iloc[-20:].max()) if len(high) >= 20 else current
    near_high = (current / high_20d - 1) * 100

    return {
        "strength": strength,
        "buy_allowed": strength >= MIN_TREND_STRENGTH,
        "current_price": current,
        "ema20": ema20,
        "ema50": ema50,
        "atr": atr,
        "atr_pct": atr_pct,
        "near_20d_high_pct": near_high,
    }


# ─── Portfolio simulation ───────────────────────────────────────────────

class Position:
    def __init__(self, symbol, entry_price, qty, entry_idx, trend_strength):
        self.symbol = symbol
        self.entry_price = entry_price
        self.qty = qty
        self.entry_idx = entry_idx
        self.exit_idx = None
        self.peak_price = entry_price
        self.exit_price = None
        self.exit_reason = None
        self.trend_strength_at_entry = trend_strength

    def current_value(self, current_price):
        return self.qty * current_price

    def pnl_pct(self, current_price):
        return (current_price - self.entry_price) / self.entry_price

    def close(self, current_price, exit_idx, reason="SELL"):
        self.exit_price = current_price
        self.exit_idx = exit_idx
        self.exit_reason = reason
        return self.qty * current_price


def run_backtest(use_crius: bool = True, verbose: bool = False):
    """
    Walk-forward simulation:
      1. Fetch all data (macro + micro) at once.
      2. For each available trading day (test period):
         a. Compute Crius signal from latest 120-day macro window
         b. Compute EMA trend for each symbol
         c. Trade: buy when trend strong + Crius allows, manage trailing stops
      3. Report PnL, Sharpe, max drawdown.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 1. Load Crius model
    print(f"Loading Crius MacroForecaster ({device})...")
    model = run_model.load_model(device=device)

    # 2. Fetch all macro data (large lookback for walk-forward)
    print("Fetching macro data...")
    macro_data, vix_series = fetch_data.fetch_macro_data(lookback_days=1400)

    # 3. Fetch micro data for all symbols
    print(f"Fetching micro data for {len(TREND_SYMBOLS)} symbols...")
    micro_data = {}
    for sym in TREND_SYMBOLS:
        try:
            df = fetch_data.fetch_micro_data(sym, lookback_days=1400)
            if len(df) > config.LOOKBACK + config.PRED_LEN:
                micro_data[sym] = df
        except Exception as e:
            print(f"  skipping {sym}: {e}")
    print(f"  {len(micro_data)} symbols with sufficient data")

    # 4. Build common date index (macro + all micro symbols)
    common_idx = vix_series.index
    for sym in config.MACRO_SYMBOLS:
        common_idx = common_idx.intersection(macro_data[sym].index)
    for sym in micro_data:
        common_idx = common_idx.intersection(micro_data[sym].index)
    common_idx = common_idx.sort_values()
    print(f"Common date range: {common_idx[0].date()} to {common_idx[-1].date()}")
    print(f"Total trading days: {len(common_idx)}")

    # Use last 60% for backtest (skip initial training-like period)
    test_start = len(common_idx) // 2
    test_idx_range = range(config.LOOKBACK, len(common_idx))
    # Only walk 1/3 of available test windows for speed
    test_windows = list(test_idx_range)[::3]  # stride=3 reduces runtime
    print(f"Backtest windows: {len(test_windows)}")

    # 5. Walk forward
    # 5. Walk forward
    portfolio = []  # list of Position
    cash = CAPITAL  # start fully in cash
    equity_curve = [CAPITAL]
    dates = []
    crius_signals = []
    trades_log = []

    def current_equity():
        """Compute total equity = cash + all position values at current prices."""
        pos_val = 0
        for pos in portfolio:
            sym = pos.symbol
            hist = micro_data.get(sym)
            if hist is not None:
                hist_before = hist.loc[:current_date]
                if len(hist_before) > 0:
                    cp = float(hist_before["close"].iloc[-1])
                    pos_val += pos.qty * cp
                else:
                    pos_val += pos.qty * pos.entry_price
            else:
                pos_val += pos.qty * pos.entry_price
        return cash + pos_val

    start_time = time.time()

    for wi, window_end in enumerate(test_windows):
        if wi > 0 and wi % 200 == 0:
            elapsed = time.time() - start_time
            print(f"  {wi}/{len(test_windows)} windows ({elapsed:.0f}s) "
                  f"| positions: {len(portfolio)} | equity: ${equity_curve[-1]:,.0f}")

        current_date = common_idx[window_end]
        dates.append(current_date)

        # ── Crius signal from the LOOKBACK window before this date ──
        lookback_start = max(0, window_end - config.LOOKBACK)
        window_idx = common_idx[lookback_start:window_end]

        if len(window_idx) < config.LOOKBACK // 2:
            if verbose:
                print(f"  Skip {current_date.date()}: insufficient window")
            equity_curve.append(equity_curve[-1])
            crius_signals.append(0.0)
            continue

        try:
            # Build feature tensor
            parts = []
            for sym in config.MACRO_SYMBOLS:
                df_slice = macro_data[sym].loc[window_idx][["open", "high", "low", "close", "volume"]]
                normed = (df_slice - df_slice.mean()) / (df_slice.std() + 1e-8)
                parts.append(normed.values)

            x = np.concatenate(parts, axis=1)
            vix_window = vix_series.loc[window_idx].values.reshape(-1, 1)
            vix_norm = (vix_window - vix_window.mean()) / (vix_window.std() + 1e-8)
            x = np.concatenate([x, vix_norm], axis=1)

            tensor = torch.tensor(x, dtype=torch.float32).unsqueeze(0).to(device)
            signal = run_model.predict_signal(model, tensor)
            signal = float(np.clip(signal, -1.0, 1.0))
        except Exception as e:
            if verbose:
                print(f"  Crius error at {current_date.date()}: {e}")
            signal = 0.0

        crius_signals.append(signal)

        ch_label = crius_label(signal)
        risk_mult = crius_risk_mult(signal) if use_crius else 1.0
        stop_mult = crius_stop_mult(signal) if use_crius else 1.0

        # If risk_mult == 0 (bearish), skip new buys
        skip_new_buys = (risk_mult <= 0.0)

        # ── Compute trends for all symbols at this date ──
        trends = {}
        for sym in micro_data:
            df_micro = micro_data[sym]
            # Get historical data up to current_date
            hist = df_micro.loc[:current_date]
            if len(hist) < 50:
                trends[sym] = {"strength": 0, "buy_allowed": False, "current_price": 0,
                               "ema20": None, "atr": 0, "near_20d_high_pct": -100}
                continue
            trends[sym] = compute_trend(hist)

        # ── Manage existing positions (trailing stops) ──
        remaining_positions = []
        for pos in portfolio:
            sym = pos.symbol
            hist = micro_data.get(sym)
            if hist is None:
                remaining_positions.append(pos)
                continue
            hist_before = hist.loc[:current_date]
            if len(hist_before) < 1:
                remaining_positions.append(pos)
                continue

            current_price = float(hist_before["close"].iloc[-1])
            gain_pct = pos.pnl_pct(current_price)
            pos.peak_price = max(pos.peak_price, current_price)

            trend = trends.get(sym, {})
            atr = trend.get("atr", 0)
            ema20 = trend.get("ema20")

            def sell_position(reason):
                nonlocal cash
                proceeds = pos.close(current_price, window_end, reason)
                cash += proceeds
                trades_log.append({
                    "date": current_date, "symbol": sym, "action": "SELL",
                    "reason": reason, "pnl_pct": gain_pct * 100,
                    "held": wi - pos.entry_idx,
                    "qty": pos.qty, "price": current_price,
                })

            # Take profit
            if gain_pct > PER_SYMBOL_PROFIT_FULL:
                sell_position("TAKE_PROFIT")
                continue

            # Trailing stop
            if gain_pct >= TRAILING_ACTIVATION:
                atr_dist = atr * TRAILING_ATR_MULT if atr > 0 else pos.peak_price * TRAILING_ATR_MAX_PCT
                trail_dist = min(atr_dist, pos.peak_price * TRAILING_ATR_MAX_PCT)
                trail_dist = trail_dist * stop_mult  # apply Crius stop mult
                raw_trail = pos.peak_price - trail_dist
                floor = pos.entry_price * (1 + BREAKEVEN_FLOOR)
                trail_level = max(raw_trail, floor)

                if current_price <= trail_level:
                    sell_position("TRAILING_STOP")
                    continue

            # Trend broken
            if trend.get("strength", 0) < 0:
                sell_position("TREND_BROKEN")
                continue

            # EMA20 exit
            if ema20 is not None and current_price < ema20:
                sell_position("EMA20_EXIT")
                continue

            remaining_positions.append(pos)

        portfolio = remaining_positions

        # ── Look for new buys ──
        current_equity_val = current_equity()

        if not skip_new_buys and len(portfolio) < MAX_POSITIONS:
            candidates = [(sym, t) for sym, t in trends.items()
                          if t.get("buy_allowed", False)]
            candidates.sort(key=lambda x: x[1]["strength"], reverse=True)

            slots = MAX_POSITIONS - len(portfolio)
            for sym, trend in candidates[:slots]:
                if any(p.symbol == sym for p in portfolio):
                    continue

                current_price = trend["current_price"]
                if current_price <= 0:
                    continue

                base_pct = 1.0 / MAX_POSITIONS
                qty_pct = min(base_pct * risk_mult, MAX_SINGLE_POSITION_PCT)

                qty = round((current_equity_val * qty_pct) / current_price, 4)
                if qty < 0.001:
                    continue

                cost = qty * current_price
                if cost > cash:
                    # Not enough cash — scale down
                    qty = math.floor(cash / current_price * 100) / 100
                    cost = qty * current_price
                    if qty < 0.001:
                        continue

                cash -= cost
                pos = Position(sym, current_price, qty, window_end, trend["strength"])
                portfolio.append(pos)
                trades_log.append({
                    "date": current_date, "symbol": sym, "action": "BUY",
                    "reason": f"TREND_STRENGTH_{trend['strength']}",
                    "pnl_pct": 0, "held": 0,
                    "qty": qty, "price": current_price,
                })

        # ── Compute equity ──
        total_equity = current_equity()
        equity_curve.append(max(total_equity, 1.0))

    elapsed = time.time() - start_time
    print(f"\nBacktest complete ({elapsed:.0f}s)")

    # ── Performance metrics ──
    equity_series = pd.Series(equity_curve, index=[dates[0]] + dates)
    returns = equity_series.pct_change().dropna()

    total_return = (equity_series.iloc[-1] / equity_series.iloc[0] - 1) * 100
    annual_return = ((equity_series.iloc[-1] / equity_series.iloc[0]) ** (252 / len(returns)) - 1) * 100 if len(returns) > 0 else 0

    sharpe = np.mean(returns) / (np.std(returns) + 1e-8) * np.sqrt(252)

    cummax = equity_series.cummax()
    drawdown = (equity_series - cummax) / cummax * 100
    max_dd = drawdown.min()

    win_trades = [t for t in trades_log if t["action"] == "SELL" and t["pnl_pct"] > 0]
    loss_trades = [t for t in trades_log if t["action"] == "SELL" and t["pnl_pct"] <= 0]
    total_closed = len(win_trades) + len(loss_trades)
    hit_rate = len(win_trades) / total_closed * 100 if total_closed > 0 else 0

    num_trades = len([t for t in trades_log if t["action"] == "BUY"])

    # Crius regime stats
    if crius_signals:
        bearish_pct = sum(1 for s in crius_signals if s <= CRIUS_BEAR_THRESHOLD) / len(crius_signals) * 100
        bullish_pct = sum(1 for s in crius_signals if s >= CRIUS_BULL_THRESHOLD) / len(crius_signals) * 100
        neutral_pct = 100 - bearish_pct - bullish_pct
    else:
        bearish_pct = bullish_pct = neutral_pct = 0

    return {
        "use_crius": use_crius,
        "total_return_pct": total_return,
        "annual_return_pct": annual_return,
        "sharpe": sharpe,
        "max_drawdown_pct": max_dd,
        "win_rate_pct": hit_rate,
        "num_trades": num_trades,
        "num_wins": len(win_trades),
        "num_losses": len(loss_trades),
        "final_equity": equity_series.iloc[-1],
        "equity_curve": equity_series,
        "crius_bearish_pct": bearish_pct,
        "crius_bullish_pct": bullish_pct,
        "crius_neutral_pct": neutral_pct,
        "trades_log": trades_log,
    }


def main():
    parser = argparse.ArgumentParser(description="Crius + Rider Backtest")
    parser.add_argument("--no-crius", action="store_true",
                        help="Run WITHOUT Crius risk layer (baseline)")
    args = parser.parse_args()

    run_with = not args.no_crius

    print("=" * 66)
    tag = "WITH Crius risk layer" if run_with else "WITHOUT Crius (baseline)"
    print(f"  BACKTEST: {tag}")
    print("=" * 66)

    result = run_backtest(use_crius=run_with, verbose=False)

    regime = (f"Crius regimes: "
              f"{result['crius_bullish_pct']:.0f}% bullish, "
              f"{result['crius_neutral_pct']:.0f}% neutral, "
              f"{result['crius_bearish_pct']:.0f}% bearish")

    print(f"\n  RESULTS {'=' * 50}")
    if result.get("use_crius"):
        print(f"  Mode: WITH Crius risk layer")
    else:
        print(f"  Mode: WITHOUT Crius (baseline)")
    print(f"  Total Return:  {result['total_return_pct']:+.2f}%")
    print(f"  Annual Return: {result['annual_return_pct']:+.2f}%")
    print(f"  Sharpe:        {result['sharpe']:+.2f}")
    print(f"  Max DD:        {result['max_drawdown_pct']:.2f}%")
    print(f"  Win Rate:      {result['win_rate_pct']:.1f}% ({result['num_wins']}W/{result['num_losses']}L)")
    print(f"  Total Trades:  {result['num_trades']}")
    print(f"  Final Equity:  ${result['final_equity']:,.2f}")
    print(f"  {regime}")
    print("=" * 66)

    return result


if __name__ == "__main__":
    main()
