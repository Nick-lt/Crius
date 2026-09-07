"""
Train multi-horizon StockHeadMulti on frozen encoder.

Usage:
    python -m finetune.train_stock_heads_multi   # horizons [1,5,8]
    python -m finetune.train_stock_heads_multi --horizons 1 5 8

Saves to outputs/models/stock_heads/multi.pt
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import os
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

import config
import fetch_data
from model.macro_forecaster import MacroForecaster
from model.stock_head_multi import StockHeadMulti
from finetune.dataset_multi import StockMacroDatasetMulti

EPOCHS = 80
BATCH_SIZE = 64
LR = 2e-3
WEIGHT_DECAY = 1e-4
EMBED_L2 = 1e-3
EMBED_DROPOUT = 0.15
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15
PATIENCE = 10
BCE_LAMBDA = 0.05
BCE_TEMP = 10.0


def _split_indices(dataset, val_frac, test_frac):
    by_stock = {}
    for i in range(len(dataset)):
        sid = dataset._stock_idxs[i]
        by_stock.setdefault(sid, []).append(i)
    train_idx, val_idx, test_idx, test_dates = [], [], [], []
    for sid, indices in by_stock.items():
        sorted_idx = sorted(indices, key=lambda i: dataset._window_idxs[i])
        n = len(sorted_idx)
        val_cut = max(1, int(n * (1 - val_frac - test_frac)))
        test_cut = max(1, int(n * (1 - test_frac)))
        train_idx.extend(sorted_idx[:val_cut])
        val_idx.extend(sorted_idx[val_cut:test_cut])
        test_idx.extend(sorted_idx[test_cut:])
        for j in sorted_idx[test_cut:]:
            wpos = dataset._window_idxs[j]
            pred_date = dataset._common_idx[wpos + dataset.lookback]
            test_dates.append(str(pred_date.date()))
    return train_idx, val_idx, test_idx, test_dates


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--horizons', nargs='+', type=int, default=[1, 5, 8])
    args = parser.parse_args()
    horizons = args.horizons
    print(f"Horizons: {horizons}")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    print("Loading frozen encoder...")
    encoder = MacroForecaster(n_features=36, lookback=config.LOOKBACK, pred_len=config.PRED_LEN)
    state = torch.load(config.MODEL_PATH, map_location=device, weights_only=True)
    encoder.load_state_dict(state)
    encoder.to(device).eval()
    for p in encoder.parameters():
        p.requires_grad = False

    print("Fetching data...")
    macro_data, vix_series = fetch_data.fetch_macro_data(lookback_days=1400)
    micro_data = {}
    for sym in config.MICRO_SYMBOLS:
        try:
            df = fetch_data.fetch_micro_data(sym, lookback_days=1400)
            if len(df) > config.LOOKBACK + max(horizons):
                micro_data[sym] = df
        except Exception as e:
            print(f"  skip {sym}: {e}")
    print(f"  {len(micro_data)} symbols")

    dataset = StockMacroDatasetMulti(macro_data, vix_series, micro_data,
                                     lookback=config.LOOKBACK, horizons=horizons)
    print(f"Total samples: {len(dataset)}")
    train_idx, val_idx, test_idx, test_dates = _split_indices(dataset, VAL_FRACTION, TEST_FRACTION)
    print(f"Train {len(train_idx)} Val {len(val_idx)} Test {len(test_idx)}")

    train_set = Subset(dataset, train_idx)
    val_set = Subset(dataset, val_idx)
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False)

    head = StockHeadMulti(n_symbols=len(micro_data), d_model=64, embed_dim=16,
                          hidden=32, horizons=horizons, dropout=0.25).to(device)
    optimizer = torch.optim.AdamW([
        {'params': head.stock_embedding.parameters(), 'weight_decay': EMBED_L2},
        {'params': list(head.shared.parameters()) + list(head.heads.parameters()), 'weight_decay': WEIGHT_DECAY},
    ], lr=LR)
    mse_fn = torch.nn.MSELoss()

    # pre-encode
    print("Pre-encoding...")
    with torch.no_grad():
        tr_f, tr_i, tr_t = [], [], []
        for x, sidx, tgt in train_loader:
            tr_f.append(encoder.encode(x.to(device)).cpu())
            tr_i.append(sidx)
            tr_t.append(tgt)
        tr_f = torch.cat(tr_f); tr_i = torch.cat(tr_i); tr_t = torch.cat(tr_t).unsqueeze(1) if tr_t[0].ndim == 1 else torch.cat(tr_t)
        # tr_t shape [N, H]
        if tr_t.ndim == 2 and tr_t.shape[1] != len(horizons):
            tr_t = tr_t.view(-1, len(horizons))

        va_f, va_i, va_t = [], [], []
        for x, sidx, tgt in val_loader:
            va_f.append(encoder.encode(x.to(device)).cpu())
            va_i.append(sidx)
            va_t.append(tgt)
        va_f = torch.cat(va_f); va_i = torch.cat(va_i); va_t = torch.cat(va_t)
        if va_t.ndim == 2 and va_t.shape[1] != len(horizons):
            va_t = va_t.view(-1, len(horizons))
    print(f"  Encoded {len(tr_f)} train + {len(va_f)} val")

    best_val = float('inf')
    best_hit = 0.0
    patience = 0
    out_dir = Path("outputs/models/stock_heads")
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_meta = dict(symbol_names=dataset.symbol_names, horizons=horizons,
                     d_model=64, embed_dim=16, test_dates=test_dates,
                     n_test=len(test_idx), n_val=len(val_idx), n_train=len(train_idx))

    for epoch in range(1, EPOCHS + 1):
        head.train()
        perm = torch.randperm(len(tr_f))
        cum = 0.0
        for i in range(0, len(tr_f), BATCH_SIZE):
            idx = perm[i:i+BATCH_SIZE]
            pred = head(tr_f[idx].to(device), tr_i[idx].to(device), embed_dropout=EMBED_DROPOUT)  # [B,H]
            tgt = tr_t[idx].to(device)
            mse = mse_fn(pred, tgt)
            if BCE_LAMBDA > 0:
                bce = F.binary_cross_entropy_with_logits(pred * BCE_TEMP, (tgt > 0).float())
                loss = mse + BCE_LAMBDA * bce
            else:
                loss = mse
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            optimizer.step()
            cum += loss.item()
        train_loss = cum / max(1, len(tr_f)//BATCH_SIZE)

        head.eval()
        val_mse = 0.0; val_hit = 0; val_n = 0
        with torch.no_grad():
            for i in range(0, len(va_f), BATCH_SIZE):
                pred = head(va_f[i:i+BATCH_SIZE].to(device), va_i[i:i+BATCH_SIZE].to(device))
                tgt = va_t[i:i+BATCH_SIZE].to(device)
                val_mse += mse_fn(pred, tgt).item()
                # hit averaged over horizons
                val_hit += ((pred > 0) == (tgt > 0)).float().mean().item() * pred.size(0)
                val_n += pred.size(0)
        val_mse /= max(1, len(va_f)//BATCH_SIZE)
        val_hit /= max(1, val_n)
        print(f"Epoch {epoch:3d} train={train_loss:.5f} val_mse={val_mse:.5f} val_hit={val_hit:.2%}")
        if val_mse < best_val:
            best_val = val_mse; patience = 0
            torch.save(dict(model_state_dict=head.state_dict(), **ckpt_meta), str(out_dir / "multi.pt"))
            print(f"  -> saved multi.pt val_mse={val_mse:.5f}")
        else:
            patience += 1
            if patience >= PATIENCE:
                print(f"Early stop at {epoch}")
                break
        if val_hit > best_hit:
            best_hit = val_hit
            torch.save(dict(model_state_dict=head.state_dict(), **ckpt_meta), str(out_dir / "multi_hit.pt"))
            print(f"  -> saved multi_hit.pt val_hit={val_hit:.2%}")
    print(f"Done best_mse={best_val:.5f} best_hit={best_hit:.2%}")

if __name__ == "__main__":
    main()
