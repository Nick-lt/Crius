"""Full history for studies, cached on disk so repeated runs see identical data."""
import pickle
import time
from pathlib import Path

import config
import fetch_data

CACHE = Path(__file__).resolve().parent / "outputs" / "market_data.pkl"


def load_market(lookback_days: int = 1400, max_age_h: float = 24, path: Path = CACHE):
    """-> (macro {sym: OHLCV}, vix Series, micro {sym: OHLCV})"""
    if path.exists() and time.time() - path.stat().st_mtime < max_age_h * 3600:
        with open(path, "rb") as f:
            return pickle.load(f)
    macro, vix = fetch_data.fetch_macro_data(lookback_days)
    if len(vix) < 500:
        raise SystemExit(f"Only {len(vix)} common macro days fetched - no data access?")
    micro = {}
    for s in config.MICRO_SYMBOLS:
        df = fetch_data.fetch_micro_data(s, lookback_days)
        if len(df) > 500:
            micro[s] = df
        else:
            print(f"  skipping {s}: {len(df)} rows")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump((macro, vix, micro), f)
    return macro, vix, micro
