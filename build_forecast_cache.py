"""
Out-of-sample history of both forecasts, for the DT1 gate (crius_fetch_hist.py).

    python build_forecast_cache.py

  crius_signals_v4.csv   date, signal
  micro_cache_v4.pkl     (symbol, date) -> predicted 8-day return

An entry dated d was knowable BEFORE the session of day d: it uses closes up to the
previous trading day and a model fitted on earlier data only. The last entry is for
the next session. Stock forecasts are stored only for periods when the model had a
usable feature; the gate then reads a missing entry as "no opinion on direction".

Run daily, together with build_corr_cache.py.
"""
import pickle
from pathlib import Path

import pandas as pd

from forecaster import out_of_sample
from market_data import load_market

HERE = Path(__file__).resolve().parent
SIGNALS_CSV = HERE / "crius_signals_v4.csv"
MICRO_PKL = HERE / "micro_cache_v4.pkl"


def for_next_session(frame):
    """Move every row from the day it was computed to the following trading day."""
    days = frame.index
    return frame.set_axis(days[1:].append(pd.DatetimeIndex([days[-1] + pd.offsets.BDay()])))


def build(start: str = "2024-01-01", market=None):
    signal, stocks, informed = out_of_sample(*(market or load_market(max_age_h=12)), start=start)
    signal = for_next_session(signal).dropna()
    long = for_next_session(stocks[informed]).stack().dropna() if informed.any() else pd.Series(dtype=float)
    pd.DataFrame({'date': signal.index.date, 'signal': signal.to_numpy()}).to_csv(SIGNALS_CSV, index=False)
    with open(MICRO_PKL, 'wb') as f:
        pickle.dump({(s, d.date()): float(v) for (d, s), v in long.items()}, f)
    print(f"saved {len(signal)} signals up to {signal.index[-1].date()} and {len(long)} stock forecasts "
          f"(model had a usable feature on {informed.mean():.0%} of days)")


if __name__ == '__main__':
    build()
