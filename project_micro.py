# project_micro.py
"""
Naive, signal-informed momentum projection used to draw Chart 2.

This is NOT a price prediction model — it's a simple illustrative
extrapolation: recent momentum, nudged up or down by the macro signal.
"""

import numpy as np
import pandas as pd

import config


def _next_business_days(last_date: pd.Timestamp, n: int) -> pd.DatetimeIndex:
    """Generate n future business days (skipping weekends) after last_date."""
    return pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=n)


def macro_correlations(micro_df: pd.DataFrame, macro_data: dict) -> dict:
    """
    Pearson correlation between daily returns of the micro symbol
    and each macro symbol over the overlapping trading window.

    Returns {macro_symbol: r_value}.
    """
    micro_ret = micro_df['close'].dropna().pct_change().dropna()

    corrs = {}
    for sym in config.MACRO_SYMBOLS:
        macro_ret = macro_data[sym]['close'].dropna().pct_change().dropna()
        aligned = pd.concat([micro_ret, macro_ret], axis=1, join='inner').dropna()
        if len(aligned) < 10:
            corrs[sym] = 0.0
        else:
            corrs[sym] = aligned.iloc[:, 0].corr(aligned.iloc[:, 1])
    return corrs


def project_trajectory(micro_df: pd.DataFrame, signal: float = None,
                        pred_len: int = 8,
                        scaling_factor: float = None,
                        correlations: dict = None,
                        pred_return: float = None) -> pd.Series:
    """
    Simple momentum-based projection:

    1. Average daily return + volatility from the last 20 days of micro_df.
    2. Base drift = avg_daily_return (momentum).
    3. Signal adjustment: drift += signal * volatility * scaling_factor.
    4. Project pred_len steps forward: price[t+1] = price[t] * (1 + drift).
    5. Returns a pd.Series with a DatetimeIndex continuing from the last
       known date (business days only).

    Note: This is a naive projection for visualization purposes only.
    It is NOT a price prediction.
    """
    if scaling_factor is None:
        scaling_factor = config.PROJECTION_SCALING_FACTOR

    closes = micro_df['close'].dropna()

    if pred_return is not None:
        # ML-predicted PRED_LEN forward return → daily drift
        drift = (1 + pred_return) ** (1.0 / pred_len) - 1.0
    else:
        # Fallback: momentum + signal adjustment
        eff_scaling = scaling_factor
        if correlations:
            avg_corr = float(np.mean([abs(v) for v in correlations.values()]))
            eff_scaling = scaling_factor * (0.3 + 0.7 * avg_corr)

        recent = closes.tail(20)
        daily_returns = recent.pct_change().dropna()
        avg_daily_return = daily_returns.mean()
        volatility = daily_returns.std()

        drift = avg_daily_return + (signal * volatility * eff_scaling)

    last_price = closes.iloc[-1]
    last_date = closes.index[-1]

    future_dates = _next_business_days(last_date, pred_len)

    prices = []
    price = last_price
    for _ in range(pred_len):
        price = price * (1 + drift)
        prices.append(price)

    return pd.Series(prices, index=future_dates, name='projected_close')
