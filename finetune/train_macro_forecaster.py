# train_macro_forecaster.py
"""
Trains MacroForecaster and saves the best checkpoint to config.MODEL_PATH.

Usage:
    python train_macro_forecaster.py
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

import config
import fetch_data
from model.macro_forecaster import MacroForecaster
from finetune.dataset_macro import MacroDataset

# How much history to train on. fetch_data._period_for() pads this out to a
# whole number of years, so this is roughly "5-6 years of trading days".
TRAIN_LOOKBACK_DAYS = 1400

EPOCHS = 60
BATCH_SIZE = 64
LR = 1e-4
WEIGHT_DECAY = 1e-4
VAL_FRACTION = 0.15
PATIENCE = 8  # early stopping


def _time_split(dataset: MacroDataset, val_fraction: float):
    """
    Split by END DATE, not randomly. Windows overlap heavily (a 120-day
    lookback shifted by one day is 119 days of shared data), so a random
    split would let near-duplicate windows leak across train/val. Splitting
    by date keeps all validation samples strictly after all training
    samples.
    """
    order = sorted(range(len(dataset)), key=lambda i: dataset.samples[i].end_date)
    cutoff = int(len(order) * (1 - val_fraction))
    train_idx, val_idx = order[:cutoff], order[cutoff:]
    return Subset(dataset, train_idx), Subset(dataset, val_idx)


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    print("Fetching macro + VIX history...")
    macro_data, vix_series = fetch_data.fetch_macro_data(lookback_days=TRAIN_LOOKBACK_DAYS)

    print(f"Fetching {len(config.MICRO_SYMBOLS)} micro symbols for training labels...")
    micro_data = {}
    for sym in config.MICRO_SYMBOLS:
        try:
            df = fetch_data.fetch_micro_data(sym, lookback_days=TRAIN_LOOKBACK_DAYS)
            if len(df) > config.LOOKBACK + config.PRED_LEN:
                micro_data[sym] = df
        except Exception as e:
            print(f"  skipping {sym}: {e}")

    dataset = MacroDataset(macro_data, vix_series,
                           lookback=config.LOOKBACK, pred_len=config.PRED_LEN)
    print(f"Total samples: {len(dataset)}")
    if len(dataset) < 200:
        print("Warning: very few samples - consider increasing TRAIN_LOOKBACK_DAYS "
              "or the number of micro symbols.")

    train_set, val_set = _time_split(dataset, VAL_FRACTION)
    print(f"Train: {len(train_set)}  Val: {len(val_set)}")

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False)

    model = MacroForecaster(n_features=36, lookback=config.LOOKBACK,
                             pred_len=config.PRED_LEN).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = torch.nn.MSELoss()

    os.makedirs(os.path.dirname(config.MODEL_PATH), exist_ok=True)

    best_val = float('inf')
    epochs_no_improve = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_losses = []
        for x, y in train_loader:
            x, y = x.to(device), y.to(device).unsqueeze(1)
            optimizer.zero_grad()
            pred = model(x)
            loss = loss_fn(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device).unsqueeze(1)
                pred = model(x)
                val_losses.append(loss_fn(pred, y).item())

        train_loss = float(np.mean(train_losses)) if train_losses else float('nan')
        val_loss = float(np.mean(val_losses)) if val_losses else float('nan')
        print(f"Epoch {epoch:3d}/{EPOCHS}  train_loss={train_loss:.5f}  val_loss={val_loss:.5f}")

        if val_loss < best_val:
            best_val = val_loss
            epochs_no_improve = 0
            torch.save(model.state_dict(), config.MODEL_PATH)
            print(f"  -> saved new best checkpoint (val_loss={val_loss:.5f})")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= PATIENCE:
                print(f"Early stopping at epoch {epoch} (no improvement for {PATIENCE} epochs)")
                break

    print(f"Done. Best val_loss={best_val:.5f}. Checkpoint at {config.MODEL_PATH}")


if __name__ == "__main__":
    main()