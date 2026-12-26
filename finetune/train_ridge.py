"""
Train the forecaster on all available history. Takes well under a minute, no GPU.

    python finetune/train_ridge.py

All data is used on purpose: the honest score comes from `python backtest.py`,
which refits on the past only, not from holding a block back here.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from forecaster import RidgeForecaster
from market_data import load_market


def main():
    model = RidgeForecaster.fit(*load_market())
    model.save()
    name = lambda m: f"yes, penalty {m.penalty:g}" if m.informed else "none: predicts the average"
    print(f"Trained on data to {model.trained_to}, {len(model.symbols)} stocks")
    print(f"  macro signal     features used: {name(model.signal_model)}")
    for h, m in model.stock_models.items():
        print(f"  stocks, {h} days   features used: {name(m)}")
    print(f"Saved {config.RIDGE_PATH}")


if __name__ == '__main__':
    main()
