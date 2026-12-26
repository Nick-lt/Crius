"""
Parameter sweep: find configurations that address frozen days, low win rate,
and missing micro-micro scale.

Each config tests ONE hypothesis about what's missing.
"""

import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import math
import time
import numpy as np
import pandas as pd
import torch

import config as crius_config
crius_config.MODE = "support"

import fetch_data
import run_model
from finetune.splits import time_split


CAPITAL = 100_000.0
STRIDE = 3                       # simulate every 3rd trading day
PERIODS_PER_YEAR = 252 / STRIDE
EMA_FAST = 20
EMA_SLOW = 50
ATR_PERIOD = 14
BREAKEVEN_FLOOR = 0.001

TREND_SYMBOLS = crius_config.MICRO_SYMBOLS


class Position:
    def __init__(self, symbol, entry_price, qty, entry_idx, trend_strength, entry_date):
        self.symbol = symbol
        self.entry_price = entry_price
        self.qty = qty
        self.entry_idx = entry_idx
        self.entry_date = entry_date
        self.exit_idx = None
        self.peak_price = entry_price
        self.exit_price = None
        self.exit_reason = None
        self.trend_strength_at_entry = trend_strength

    def pnl_pct(self, current_price):
        return (current_price - self.entry_price) / self.entry_price

    def close(self, current_price, exit_idx, reason="SELL"):
        self.exit_price = current_price
        self.exit_idx = exit_idx
        self.exit_reason = reason
        return self.qty * current_price


def compute_trend(hist, min_strength=5):
    close = hist["close"]
    high = hist["high"]
    low = hist["low"]
    if len(close) < 50:
        return {"strength": 0, "buy_allowed": False}

    current = float(close.iloc[-1])
    ema8  = float(close.ewm(span=8).mean().iloc[-1])
    ema20 = float(close.ewm(span=EMA_FAST).mean().iloc[-1])
    ema50 = float(close.ewm(span=EMA_SLOW).mean().iloc[-1])

    tr = np.maximum(high - low, np.maximum(abs(high - close.shift(1)), abs(low - close.shift(1))))
    atr = float(pd.Series(tr.values).rolling(ATR_PERIOD).mean().iloc[-1])

    d20 = (current - ema20) / ema20 * 100
    d50 = (ema20 - ema50) / ema50 * 100

    if current > ema20 > ema50:
        if d20 > 2 and d50 > 3:   strength = 10
        elif d20 > 1:             strength = 8
        else:                     strength = 6
    elif current > ema20:         strength = 4
    elif current > ema50:         strength = 2
    elif current < ema20 < ema50:
        if current < ema8:        strength = -8
        else:                     strength = -4
    else:                         strength = -4

    high_20d = float(high.iloc[-20:].max()) if len(high) >= 20 else current
    near_high_pct = (current / high_20d - 1) * 100
    mom_5d = (current / float(close.iloc[-5]) - 1) * 100 if len(close) >= 5 else 0

    return {
        "strength": strength,
        "buy_allowed": strength >= min_strength,
        "current_price": current,
        "ema20": ema20, "ema8": ema8, "ema50": ema50,
        "atr": atr, "atr_pct": (atr / current * 100) if current > 0 else 0,
        "near_20d_high_pct": near_high_pct,
        "momentum_5d_pct": mom_5d,
    }


def run_test(config, macro_data, vix_series, micro_data, common_idx, model):
    use_crius          = config.get("use_crius", True)
    crius_bull         = config.get("crius_bull", 0.20)
    crius_bear         = config.get("crius_bear", -0.20)
    crius_neutral_alloc= config.get("crius_neutral_alloc", 0.50)
    crius_bear_stop    = config.get("crius_bear_stop", 0.65)
    crius_neut_stop    = config.get("crius_neut_stop", 0.80)
    min_str            = config.get("min_trend_strength", 5)
    max_pos            = config.get("max_positions", 5)
    trailing_atr_mult  = config.get("trailing_atr_mult", 0.8)
    trailing_activation= config.get("trailing_activation", 0.005)
    take_profit_full   = config.get("take_profit_full", 0.03)
    use_alignment      = config.get("use_alignment", False)
    use_volume_filter  = config.get("use_volume_filter", False)
    use_correlation    = config.get("use_correlation", False)
    max_correlation    = config.get("max_correlation", 0.70)
    use_adaptive_sl    = config.get("use_adaptive_sl", False)
    use_sector_filter  = config.get("use_sector_filter", False)

    # Pick parameters on the validation block; the test block stays for the final check.
    _, val, _ = time_split(len(common_idx) - crius_config.LOOKBACK, gap=crius_config.PRED_LEN)
    test_windows = [crius_config.LOOKBACK + i for i in val][::STRIDE]

    portfolio = []
    cash = CAPITAL
    equity_curve = [CAPITAL]
    dates = []
    trades_log = []

    def current_equity(cur_date):
        pos_val = 0
        for pos in portfolio:
            h = micro_data.get(pos.symbol)
            if h is not None:
                hb = h.loc[:cur_date]
                cp = float(hb["close"].iloc[-1]) if len(hb) > 0 else pos.entry_price
            else:
                cp = pos.entry_price
            pos_val += pos.qty * cp
        return cash + pos_val

    for wi, window_end in enumerate(test_windows):
        current_date = common_idx[window_end]
        dates.append(current_date)

        lookback_start = max(0, window_end - crius_config.LOOKBACK)
        window_idx = common_idx[lookback_start:window_end]

        if len(window_idx) < crius_config.LOOKBACK:
            equity_curve.append(equity_curve[-1])
            continue

        tensor = run_model.build_feature_tensor(
            {s: macro_data[s].loc[window_idx] for s in run_model.MACRO_SYMBOLS},
            vix_series.loc[window_idx], lookback=crius_config.LOOKBACK)
        signal = float(np.clip(run_model.predict_signal(model, tensor), -1.0, 1.0))

        if use_crius:
            if signal > crius_bull:
                risk_mult = 1.0
                stop_mult = 1.0
            elif signal > crius_bear:
                risk_mult = crius_neutral_alloc
                stop_mult = crius_neut_stop
            else:
                risk_mult = 0.0
                stop_mult = crius_bear_stop
            skip_new = (risk_mult <= 0.0)
        else:
            risk_mult = 1.0
            stop_mult = 1.0
            skip_new = False

        trends = {}
        for sym in micro_data:
            h = micro_data[sym].loc[:current_date]
            if len(h) < 50:
                trends[sym] = {"strength": 0, "buy_allowed": False, "current_price": 0}
                continue
            t = compute_trend(h, min_strength=min_str)

            if use_volume_filter:
                vol = h["volume"].tail(20)
                if len(vol) > 0 and float(vol.iloc[-1]) < vol.mean() * 0.7:
                    t["buy_allowed"] = False

            if use_alignment:
                if t.get("buy_allowed", False):
                    if t.get("ema8", 0) > 0 and t.get("ema20", 0) > 0:
                        if not (h["close"].iloc[-1] > t["ema8"] > t["ema20"]):
                            t["buy_allowed"] = False

            trends[sym] = t

        # Sector filter
        sector_momentum = {}
        if use_sector_filter:
            for sym, t in trends.items():
                sector = sym[0] if sym[0].isalpha() else "X"
                if t.get("buy_allowed"):
                    sector_momentum.setdefault(sector, 0)
                    sector_momentum[sector] += t["strength"]
            avg_sector_mom = np.mean(list(sector_momentum.values())) if sector_momentum else 0

        # Manage positions
        remaining_positions = []
        for pos in portfolio:
            sym = pos.symbol
            h = micro_data.get(sym)
            if h is None: remaining_positions.append(pos); continue
            hb = h.loc[:current_date]
            if len(hb) < 1: remaining_positions.append(pos); continue

            current_price = float(hb["close"].iloc[-1])
            gain_pct = pos.pnl_pct(current_price)
            pos.peak_price = max(pos.peak_price, current_price)
            trend = trends.get(sym, {})
            atr = trend.get("atr", 0)
            ema20 = trend.get("ema20")

            def sell_pos(reason):
                nonlocal cash
                proceeds = pos.close(current_price, window_end, reason)
                cash += proceeds
                trades_log.append({"date":current_date,"symbol":sym,"action":"SELL","reason":reason,
                                   "pnl_pct":gain_pct*100,"held":wi - pos.entry_idx,
                                   "qty":pos.qty,"price":current_price})

            tp_level = take_profit_full
            if use_adaptive_sl and atr > 0 and pos.entry_price > 0:
                tp_level = max(take_profit_full, atr * 3 / pos.entry_price)
            if gain_pct > tp_level:
                sell_pos("TAKE_PROFIT"); continue

            if gain_pct >= trailing_activation:
                ad = atr * trailing_atr_mult if atr > 0 else pos.peak_price * 0.012
                td = min(ad, pos.peak_price * 0.012) * stop_mult
                floor = pos.entry_price * (1 + BREAKEVEN_FLOOR)
                tl = max(pos.peak_price - td, floor)
                if current_price <= tl:
                    sell_pos("TRAILING"); continue

            if trend.get("strength", 0) < 0:
                sell_pos("TREND_BROKEN"); continue

            if ema20 is not None and current_price < ema20:
                sell_pos("EMA20_EXIT"); continue

            remaining_positions.append(pos)
        portfolio = remaining_positions

        equity_now = current_equity(current_date)

        if not skip_new and len(portfolio) < max_pos:
            candidates = [(s,t) for s,t in trends.items() if t.get("buy_allowed", False)]

            if use_sector_filter and sector_momentum:
                candidates = [(s,t) for s,t in candidates
                              if sector_momentum.get(s[0] if s[0].isalpha() else "X", 0) >= avg_sector_mom]

            if use_correlation and portfolio:
                from scipy.stats import pearsonr
                port_syms = [p.symbol for p in portfolio]
                candidates_filtered = []
                for sym, t in candidates:
                    if sym in port_syms: continue
                    # returns, not price levels: two trending prices always "correlate"
                    h_sym = micro_data[sym].loc[:current_date]["close"].pct_change().tail(60)
                    max_corr = 0
                    for ps in port_syms:
                        h_ps = micro_data[ps].loc[:current_date]["close"].pct_change().tail(60)
                        aligned = pd.concat([h_sym, h_ps], axis=1, join='inner').dropna()
                        if len(aligned) > 20:
                            r = abs(aligned.iloc[:,0].corr(aligned.iloc[:,1]))
                            max_corr = max(max_corr, r)
                    if max_corr < max_correlation:
                        candidates_filtered.append((sym, t))
                candidates = candidates_filtered

            candidates.sort(key=lambda x: x[1]["strength"], reverse=True)
            slots = max_pos - len(portfolio)

            for sym, trend in candidates[:slots]:
                if any(p.symbol == sym for p in portfolio): continue
                cp = trend["current_price"]
                if cp <= 0: continue

                base_pct = 1.0 / max_pos
                qty_pct = min(base_pct * risk_mult, 0.30)
                qty = round((equity_now * qty_pct) / cp, 4)
                if qty < 0.001: continue
                cost = qty * cp
                if cost > cash:
                    qty = math.floor(cash / cp * 100) / 100
                    cost = qty * cp
                    if qty < 0.001: continue

                cash -= cost
                pos = Position(sym, cp, qty, window_end, trend["strength"], current_date)
                portfolio.append(pos)
                trades_log.append({"date":current_date,"symbol":sym,"action":"BUY",
                                   "reason":f"STR{trend['strength']}","pnl_pct":0,"held":0,
                                   "qty":qty,"price":cp})

        total_equity = current_equity(current_date)
        equity_curve.append(max(total_equity, 1.0))

    eq = pd.Series(equity_curve, index=[dates[0]] + dates)
    rets = eq.pct_change().dropna()
    tr = (eq.iloc[-1] / eq.iloc[0] - 1) * 100
    ar = ((eq.iloc[-1] / eq.iloc[0]) ** (PERIODS_PER_YEAR / max(1,len(rets))) - 1) * 100
    sharpe = np.mean(rets) / (np.std(rets) + 1e-8) * np.sqrt(PERIODS_PER_YEAR)
    dd = ((eq - eq.cummax()) / eq.cummax() * 100).min()

    wins = [t for t in trades_log if t["action"]=="SELL" and t["pnl_pct"] > 0]
    losses = [t for t in trades_log if t["action"]=="SELL" and t["pnl_pct"] <= 0]
    total_closed = len(wins) + len(losses)
    wr = len(wins) / total_closed * 100 if total_closed > 0 else 0
    buys = len([t for t in trades_log if t["action"]=="BUY"])

    return {
        "config": config,
        "total_return_pct": round(tr, 2),
        "annual_return_pct": round(ar, 2),
        "sharpe": round(sharpe, 3),
        "max_dd_pct": round(dd, 2),
        "win_rate_pct": round(wr, 1),
        "num_trades": buys,
        "num_wins": len(wins),
        "num_losses": len(losses),
        "final_equity": round(eq.iloc[-1], 2),
    }


CONFIGS = [
    {"name": "BASELINE",
     "use_crius": True,
     "crius_bull": 0.20, "crius_bear": -0.20,
     "crius_neutral_alloc": 0.50,
     "min_trend_strength": 5, "max_positions": 5,
     "trailing_atr_mult": 0.8, "take_profit_full": 0.03},
    {"name": "NO_CRIUS",
     "use_crius": False},
    {"name": "AGGRESSIVE",
     "use_crius": True,
     "crius_bull": 0.10, "crius_bear": -0.10,
     "crius_neutral_alloc": 0.80,
     "min_trend_strength": 4, "max_positions": 7,
     "trailing_atr_mult": 1.0, "take_profit_full": 0.05},
    {"name": "CONSERVATIVE",
     "use_crius": True,
     "crius_bull": 0.30, "crius_bear": -0.30,
     "crius_neutral_alloc": 0.30,
     "min_trend_strength": 6, "max_positions": 3,
     "trailing_atr_mult": 0.5, "take_profit_full": 0.02},
    {"name": "TIMEFRAME_ALIGN",
     "use_crius": True,
     "crius_bull": 0.20, "crius_bear": -0.20,
     "crius_neutral_alloc": 0.50,
     "min_trend_strength": 5, "max_positions": 5,
     "trailing_atr_mult": 0.8, "take_profit_full": 0.03,
     "use_alignment": True},
    {"name": "VOLUME_FILTER",
     "use_crius": True,
     "crius_bull": 0.20, "crius_bear": -0.20,
     "crius_neutral_alloc": 0.50,
     "min_trend_strength": 5, "max_positions": 5,
     "trailing_atr_mult": 0.8, "take_profit_full": 0.03,
     "use_volume_filter": True},
    {"name": "CORRELATION",
     "use_crius": True,
     "crius_bull": 0.20, "crius_bear": -0.20,
     "crius_neutral_alloc": 0.50,
     "min_trend_strength": 5, "max_positions": 5,
     "trailing_atr_mult": 0.8, "take_profit_full": 0.03,
     "use_correlation": True, "max_correlation": 0.65},
    {"name": "ADAPTIVE_SL",
     "use_crius": True,
     "crius_bull": 0.20, "crius_bear": -0.20,
     "crius_neutral_alloc": 0.50,
     "min_trend_strength": 5, "max_positions": 5,
     "trailing_atr_mult": 0.8, "take_profit_full": 0.03,
     "use_adaptive_sl": True},
    {"name": "SECTOR_FILTER",
     "use_crius": True,
     "crius_bull": 0.20, "crius_bear": -0.20,
     "crius_neutral_alloc": 0.50,
     "min_trend_strength": 5, "max_positions": 5,
     "trailing_atr_mult": 0.8, "take_profit_full": 0.03,
     "use_sector_filter": True},
    {"name": "MICRO_COMBO",
     "use_crius": True,
     "crius_bull": 0.15, "crius_bear": -0.15,
     "crius_neutral_alloc": 0.60,
     "min_trend_strength": 4, "max_positions": 6,
     "trailing_atr_mult": 1.0,
     "trailing_activation": 0.003, "take_profit_full": 0.04,
     "use_alignment": True, "use_volume_filter": True,
     "use_correlation": True, "max_correlation": 0.70,
     "use_adaptive_sl": True},
    {"name": "ALL_IN",
     "use_crius": True,
     "crius_bull": 0.10, "crius_bear": -0.15,
     "crius_neutral_alloc": 0.70,
     "crius_bear_stop": 0.50, "crius_neut_stop": 0.75,
     "min_trend_strength": 4, "max_positions": 8,
     "trailing_atr_mult": 1.2,
     "trailing_activation": 0.003, "take_profit_full": 0.06,
     "use_alignment": True, "use_volume_filter": True,
     "use_correlation": True, "max_correlation": 0.60,
     "use_adaptive_sl": True, "use_sector_filter": True},
]


def main():
    print("=" * 70)
    print("  PARAMETER SWEEP: 11 configs, EMA trend + Crius risk")
    print("=" * 70)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    model = run_model.load_model(device=device)

    print("Fetching macro data...")
    macro_data, vix_series = fetch_data.fetch_macro_data(lookback_days=1400)

    print("Fetching micro data for", len(TREND_SYMBOLS), "symbols...")
    micro_data = {}
    for sym in TREND_SYMBOLS:
        try:
            df = fetch_data.fetch_micro_data(sym, lookback_days=1400)
            if len(df) > crius_config.LOOKBACK + crius_config.PRED_LEN:
                micro_data[sym] = df
        except:
            pass
    print(" ", len(micro_data), "symbols ready")

    common_idx = vix_series.index
    for sym in crius_config.MACRO_SYMBOLS:
        common_idx = common_idx.intersection(macro_data[sym].index)
    for sym in micro_data:
        common_idx = common_idx.intersection(micro_data[sym].index)
    common_idx = common_idx.sort_values()
    print("Date range:", common_idx[0].date(), "to", common_idx[-1].date())

    results = []
    for cfg in CONFIGS:
        tag = cfg.get("name", "UNNAMED")
        print("\n  --", tag, "--")

        extras = []
        if cfg.get("use_alignment"):      extras.append("ALIGN")
        if cfg.get("use_volume_filter"):  extras.append("VOL")
        if cfg.get("use_correlation"):    extras.append(f"CORR<{cfg.get('max_correlation',0.7)}")
        if cfg.get("use_adaptive_sl"):    extras.append("ADAPT_SL")
        if cfg.get("use_sector_filter"):  extras.append("SECTOR")

        desc = (f"ms={cfg.get('min_trend_strength',5)} "
                f"mp={cfg.get('max_positions',5)} "
                f"bull={cfg.get('crius_bull',0.2)} "
                f"bear={cfg.get('crius_bear',-0.2)} "
                f"neut={cfg.get('crius_neutral_alloc',0.5)} "
                f"trail={cfg.get('trailing_atr_mult',0.8)} "
                f"tp={cfg.get('take_profit_full',0.03)}"
                + (f" [{','.join(extras)}]" if extras else ""))

        t0 = time.time()
        result = run_test(cfg, macro_data, vix_series, micro_data, common_idx, model)
        elapsed = time.time() - t0

        result["name"] = tag
        result["desc"] = desc
        results.append(result)

        print("   ", desc)
        print(f"   Ret: {result['total_return_pct']:+.1f}%  "
              f"Ann: {result['annual_return_pct']:+.1f}%  "
              f"Sharpe: {result['sharpe']:+.2f}  "
              f"DD: {result['max_dd_pct']:.1f}%  "
              f"WR: {result['win_rate_pct']:.1f}%  "
              f"Trades: {result['num_trades']}  "
              f"({elapsed:.0f}s)")

    print("\n" + "=" * 70)
    print("  SUMMARY (sorted by Sharpe)")
    print("=" * 70)
    header = f"  {'Name':<16} {'Return%':>8} {'Ann%':>7} {'Sharpe':>7} {'MaxDD%':>7} {'WR%':>6} {'Trades':>7}"
    print(header)
    print("  " + "-" * 70)
    for r in sorted(results, key=lambda x: x["sharpe"], reverse=True):
        print(f"  {r['name']:<16} {r['total_return_pct']:>+7.1f}% "
              f"{r['annual_return_pct']:>+6.1f}% {r['sharpe']:>+7.3f} "
              f"{r['max_dd_pct']:>6.1f}% {r['win_rate_pct']:>5.1f}% "
              f"{r['num_trades']:>7d}")
    print("=" * 70)

    # Correlation analysis
    print("\n  CORRELATIONS (across configs)")
    print("-" * 70)
    keys = ["total_return_pct", "sharpe", "max_dd_pct", "win_rate_pct", "num_trades"]
    for k in keys:
        vals = [r[k] for r in results]
        print(f"  {k:>20}: min={min(vals):>8.1f} max={max(vals):>8.1f} "
              f"mean={np.mean(vals):>8.1f} median={np.median(vals):>8.1f}")


if __name__ == "__main__":
    main()
