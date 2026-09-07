# fetch_data.py
"""
Live data fetching via yfinance for the macro/micro visualizer.
"""

import pandas as pd
import yfinance as yf

import config


def _period_for(lookback_days: int) -> str:
    """
    yfinance wants a period string. We ask for extra buffer (1.5x) to
    account for weekends/holidays, and convert to a coarse period string.
    """
    buffered_days = int(lookback_days * 1.5)
    years = max(1, (buffered_days // 252) + 1)
    return f"{years}y"


def _clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Lowercase columns, flatten any MultiIndex, keep OHLCV, drop NaNs."""
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower)
    keep = [c for c in ['open', 'high', 'low', 'close', 'volume'] if c in df.columns]
    df = df[keep]
    df = df.dropna()
    return df


def fetch_macro_data(lookback_days: int = 200) -> tuple[dict, pd.Series]:
    """
    Fetch OHLCV data for all MACRO_SYMBOLS plus the VIX index.

    Returns:
        data_dict: {symbol: DataFrame with columns [open, high, low, close, volume]}
        vix_series: pd.Series of VIX close values (ticker ^VIX), aligned to a
                     common DatetimeIndex shared with data_dict.
    """
    period = _period_for(lookback_days)

    data_dict = {}
    for sym in config.MACRO_SYMBOLS:
        raw = yf.download(sym, period=period, auto_adjust=True, progress=False)
        data_dict[sym] = _clean_ohlcv(raw)

    vix_raw = yf.download(config.VIX_TICKER, period=period, auto_adjust=True, progress=False)
    vix_df = _clean_ohlcv(vix_raw)
    vix_series = vix_df['close']
    vix_series.name = 'VIX'

    # Align everything onto a common index, then drop rows with any NaNs
    common_idx = vix_series.index
    for sym in config.MACRO_SYMBOLS:
        common_idx = common_idx.intersection(data_dict[sym].index)
    common_idx = common_idx.sort_values()

    for sym in config.MACRO_SYMBOLS:
        data_dict[sym] = data_dict[sym].loc[common_idx].dropna()
    vix_series = vix_series.loc[common_idx].dropna()

    # Re-intersect in case per-symbol dropna() removed rows other symbols kept
    final_idx = vix_series.index
    for sym in config.MACRO_SYMBOLS:
        final_idx = final_idx.intersection(data_dict[sym].index)
    final_idx = final_idx.sort_values()

    for sym in config.MACRO_SYMBOLS:
        data_dict[sym] = data_dict[sym].loc[final_idx]
    vix_series = vix_series.loc[final_idx]

    return data_dict, vix_series


def fetch_micro_data(symbol: str, lookback_days: int = 200) -> pd.DataFrame:
    """
    Fetch OHLCV data for a single micro symbol.

    Returns DataFrame with columns [open, high, low, close, volume].
    """
    period = _period_for(lookback_days)
    raw = yf.download(symbol, period=period, auto_adjust=True, progress=False)
    df = _clean_ohlcv(raw)
    return df
