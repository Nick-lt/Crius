"""
Trains the per-stock multi-task head (StockHead) on top of a frozen
MacroForecaster encoder.

Usage:
    python -m finetune.train_stock_heads

Design:
  - MacroForecaster encoder is loaded from best.pt and FROZEN
  - Only StockHead (embedding + shared MLP) learns — ~2940 params
  - Time-split per stock to avoid temporal leakage
  - L2 regularization on embeddings (drives unseen → zero = average)
  - Embedding dropout during training (model learns to handle zero)
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import os
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

import config
import fetch_data
from model.macro_forecaster import MacroForecaster
from model.stock_head import StockHead
from finetune.dataset_macro import StockMacroDataset


STOCK_HEAD_PATH = config.STOCK_HEAD_PATH
EPOCHS = 80
BATCH_SIZE = 64
LR = 2e-3
WEIGHT_DECAY = 1e-4
EMBED_L2 = 1e-3       # L2 penalty on the embedding matrix specifically
EMBED_DROPOUT = 0.15  # zero-out embedding during training
VAL_FRACTION = 0.15
PATIENCE = 10
BCE_LAMBDA = 0.05     # weight for BCE direction loss (0 = pure MSE)
BCE_TEMP = 10.0       # temperature scaling for BCE logits
VAL_FRACTION = 0.15   # fraction of each stock's windows for validation
TEST_FRACTION = 0.15  # fraction for held-out test set (never used in training)


def _split_indices(dataset: StockMacroDataset, val_frac: float, test_frac: float):
    """
    Three-way time-split within each stock, sorted by time.
    Returns (train_idx, val_idx, test_idx, test_dates).
    test_dates: list of actual prediction dates for test samples.
    """
    by_stock = {}
    for i in range(len(dataset)):
        sid = dataset._stock_idxs[i]
        by_stock.setdefault(sid, []).append(i)

    train_idx, val_idx, test_idx = [], [], []
    test_dates = []
    for stock_id, indices in by_stock.items():
        sorted_idx = sorted(indices, key=lambda i: dataset._window_idxs[i])
        n = len(sorted_idx)
        val_cut = max(1, int(n * (1 - val_frac - test_frac)))
        test_cut = max(1, int(n * (1 - test_frac)))
        train_idx.extend(sorted_idx[:val_cut])
        val_idx.extend(sorted_idx[val_cut:test_cut])
        test_idx.extend(sorted_idx[test_cut:])
        # Record prediction dates for test samples
        for i in sorted_idx[test_cut:]:
            wpos = dataset._window_idxs[i]
            pred_date = dataset._common_idx[wpos + dataset.lookback]
            test_dates.append(str(pred_date.date()))

    return train_idx, val_idx, test_idx, test_dates


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    # 1. Load FROZEN encoder
    print("Loading frozen MacroForecaster encoder...")
    encoder = MacroForecaster(n_features=36, lookback=config.LOOKBACK, pred_len=config.PRED_LEN)
    state = torch.load(config.MODEL_PATH, map_location=device, weights_only=True)
    encoder.load_state_dict(state)
    encoder.to(device)
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False
    print(f"  Encoder frozen ({sum(p.numel() for p in encoder.parameters())} params)")

    # 2. Fetch data
    print("Fetching macro + VIX history...")
    macro_data, vix_series = fetch_data.fetch_macro_data(lookback_days=1400)

    print(f"Fetching {len(config.MICRO_SYMBOLS)} micro symbols...")
    micro_data = {}
    for sym in config.MICRO_SYMBOLS:
        try:
            df = fetch_data.fetch_micro_data(sym, lookback_days=1400)
            if len(df) > config.LOOKBACK + config.PRED_LEN:
                micro_data[sym] = df
        except Exception as e:
            print(f"  skipping {sym}: {e}")

    n_stocks = len(micro_data)
    print(f"  {n_stocks} symbols with sufficient data")

    # 3. Build multi-task dataset
    dataset = StockMacroDataset(macro_data, vix_series, micro_data,
                                lookback=config.LOOKBACK, pred_len=config.PRED_LEN)
    print(f"Total samples: {len(dataset)}")

    train_idx, val_idx, test_idx, test_dates = _split_indices(dataset, VAL_FRACTION, TEST_FRACTION)
    train_set = Subset(dataset, train_idx)
    val_set = Subset(dataset, val_idx)
    print(f"Train: {len(train_set)}  Val: {len(val_set)}  Test (held out): {len(test_idx)}")
    print(f"  Test date range: {min(test_dates)} to {max(test_dates)}")

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False)

    # 4. Build StockHead
    head = StockHead(n_symbols=n_stocks, d_model=64,
                     embed_dim=16, hidden=16, dropout=0.25).to(device)
    optimizer = torch.optim.AdamW([
        {'params': head.stock_embedding.parameters(), 'weight_decay': EMBED_L2},
        {'params': head.mlp.parameters(), 'weight_decay': WEIGHT_DECAY},
    ], lr=LR)
    mse_fn = torch.nn.MSELoss()

    os.makedirs(os.path.dirname(STOCK_HEAD_PATH), exist_ok=True)

    BASE_DIR = os.path.dirname(STOCK_HEAD_PATH)
    BEST_PATH = os.path.join(BASE_DIR, 'best.pt')
    HIT_CHECKPOINT_PATH = os.path.join(BASE_DIR, 'best_hit.pt')
    best_val_mse = float('inf')
    best_val_hit = 0.0
    epochs_no_improve = 0

    # Shared metadata to embed in every checkpoint
    ckpt_meta = {
        'symbol_names': dataset.symbol_names,
        'd_model': 64,
        'embed_dim': 16,
        'test_dates': test_dates,
        'n_test': len(test_idx),
        'n_val': len(val_idx),
        'n_train': len(train_idx),
        'lookback': dataset.lookback,
        'pred_len': dataset.pred_len,
    }

    # Pre-encode: one-time cost, then only head trains per epoch
    print("Pre-encoding macro features (one pass)...")
    with torch.no_grad():
        train_features, train_idxs, train_targets = [], [], []
        for x, sidx, tgt in train_loader:
            train_features.append(encoder.encode(x.to(device)).cpu())
            train_idxs.append(sidx)
            train_targets.append(tgt)
        train_features = torch.cat(train_features)
        train_idxs = torch.cat(train_idxs)
        train_targets = torch.cat(train_targets).unsqueeze(1)

        val_features, val_idxs, val_targets = [], [], []
        for x, sidx, tgt in val_loader:
            val_features.append(encoder.encode(x.to(device)).cpu())
            val_idxs.append(sidx)
            val_targets.append(tgt)
        val_features = torch.cat(val_features)
        val_idxs = torch.cat(val_idxs)
        val_targets = torch.cat(val_targets).unsqueeze(1)

    print(f"  Encoded {len(train_features)} train + {len(val_features)} val features")
    print(f"  Head params: {sum(p.numel() for p in head.parameters())}")

    # Train loop — only head learns
    for epoch in range(1, EPOCHS + 1):
        head.train()
        perm = torch.randperm(len(train_features))
        cum_loss = 0.0
        for i in range(0, len(train_features), BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            pred = head(train_features[idx].to(device),
                        train_idxs[idx].to(device),
                        embed_dropout=EMBED_DROPOUT)
            tgt = train_targets[idx].to(device)

            mse_loss = mse_fn(pred, tgt)

            if BCE_LAMBDA > 0:
                pred_scaled = pred * BCE_TEMP
                binary_target = (tgt > 0).float()
                bce_loss = F.binary_cross_entropy_with_logits(pred_scaled, binary_target)
                loss = mse_loss + BCE_LAMBDA * bce_loss
            else:
                loss = mse_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            optimizer.step()
            cum_loss += loss.item()

        train_loss = cum_loss / max(1, len(train_features) // BATCH_SIZE)

        head.eval()
        val_mse = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for i in range(0, len(val_features), BATCH_SIZE):
                pred = head(val_features[i:i + BATCH_SIZE].to(device),
                            val_idxs[i:i + BATCH_SIZE].to(device))
                tgt = val_targets[i:i + BATCH_SIZE].to(device)
                val_mse += mse_fn(pred, tgt).item()
                val_correct += ((pred.cpu() > 0) == (tgt.cpu() > 0)).sum().item()
                val_total += tgt.size(0)
        val_mse /= max(1, len(val_features) // BATCH_SIZE)
        val_hit = val_correct / val_total

        print(f"Epoch {epoch:3d}/{EPOCHS}  train_loss={train_loss:.6f}  val_mse={val_mse:.6f}  val_hit={val_hit:.2%}")

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            epochs_no_improve = 0
            torch.save({
                'model_state_dict': head.state_dict(),
                **ckpt_meta,
            }, BEST_PATH)
            print(f"  -> saved MSE-best (val_mse={val_mse:.6f})")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= PATIENCE:
                print(f"Early stopping at epoch {epoch}")
                break

        if val_hit > best_val_hit:
            best_val_hit = val_hit
            torch.save({
                'model_state_dict': head.state_dict(),
                **ckpt_meta,
            }, HIT_CHECKPOINT_PATH)
            print(f"  -> saved HIT-best (val_hit={val_hit:.2%})")

    print(f"Done. Best val_mse={best_val_mse:.6f} at {BEST_PATH}")
    print(f"        Best val_hit={best_val_hit:.2%} at {HIT_CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()
