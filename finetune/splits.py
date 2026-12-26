"""
The one train/val/test split, shared by encoder training, head training and
backtesting. When each script cut its own, the encoder early-stopped on the
last 15% of dates - exactly the head's "untouched" test set.

Cuts are by DATE position, the same for every symbol, with a gap so that no
training label reaches into the next segment.
"""
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15
SPLIT_ID = "date-purged-v1"   # stored in checkpoints, checked by backtest.py


def time_split(n: int, gap: int, val_frac: float = VAL_FRACTION,
               test_frac: float = TEST_FRACTION) -> tuple[range, range, range]:
    """Positions 0..n-1 in time order -> (train, val, test) ranges."""
    val_cut = int(n * (1 - val_frac - test_frac))
    test_cut = int(n * (1 - test_frac))
    return range(0, val_cut), range(val_cut + gap, test_cut), range(test_cut + gap, n)


def split_stock_dataset(dataset) -> tuple[list, list, list]:
    """Sample indices of a StockMacroDataset[Multi], split by window date."""
    horizon = getattr(dataset, 'pred_len', None) or dataset.max_horizon
    n = len(dataset._common_idx) - dataset.lookback - horizon - 1
    parts = time_split(n, gap=horizon)
    return tuple([i for i, w in enumerate(dataset._window_idxs) if w in r] for r in parts)
