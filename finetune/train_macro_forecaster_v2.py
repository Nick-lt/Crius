"""
Train MacroForecaster V2 (44 features: OHLCV + returns).

Saves to outputs/models/macro_forecaster/best_v2.pt
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import os, numpy as np, torch
from torch.utils.data import DataLoader, Subset
import fetch_data
from model.macro_forecaster import MacroForecaster
from finetune.dataset_macro_v2 import MacroDatasetV2, N_FEATURES_V2

TRAIN_LOOKBACK_DAYS=1400
EPOCHS=60
BATCH_SIZE=64
LR=1e-4
WEIGHT_DECAY=1e-4
VAL_FRACTION=0.15
PATIENCE=8

def _time_split(ds, val_frac):
    order=sorted(range(len(ds)), key=lambda i: ds.samples[i].end_date)
    cutoff=int(len(order)*(1-val_frac))
    return Subset(ds, order[:cutoff]), Subset(ds, order[cutoff:])

def main():
    device='cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device} n_features={N_FEATURES_V2}")
    print("Fetching macro...")
    macro_data, vix = fetch_data.fetch_macro_data(lookback_days=TRAIN_LOOKBACK_DAYS)
    ds=MacroDatasetV2(macro_data, vix, lookback=120, pred_len=8)
    print(f"Samples: {len(ds)}")
    train_set, val_set=_time_split(ds, VAL_FRACTION)
    print(f"Train {len(train_set)} Val {len(val_set)}")
    train_loader=DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    val_loader=DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False)
    model=MacroForecaster(n_features=N_FEATURES_V2, lookback=120, pred_len=8).to(device)
    print(f"Params {sum(p.numel() for p in model.parameters())}")
    opt=torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn=torch.nn.MSELoss()
    os.makedirs("outputs/models/macro_forecaster", exist_ok=True)
    out="outputs/models/macro_forecaster/best_v2.pt"
    best=float('inf'); patience=0
    for epoch in range(1, EPOCHS+1):
        model.train()
        tr=[]
        for x,y in train_loader:
            x,y=x.to(device), y.to(device).unsqueeze(1)
            opt.zero_grad()
            pred=model(x)
            loss=loss_fn(pred,y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            opt.step()
            tr.append(loss.item())
        model.eval()
        va=[]
        with torch.no_grad():
            for x,y in val_loader:
                x,y=x.to(device), y.to(device).unsqueeze(1)
                va.append(loss_fn(model(x),y).item())
        tr_loss=np.mean(tr) if tr else float('nan')
        va_loss=np.mean(va) if va else float('nan')
        print(f"Epoch {epoch:2d} train {tr_loss:.5f} val {va_loss:.5f}")
        if va_loss < best:
            best=va_loss; patience=0
            torch.save(model.state_dict(), out)
            print(f" -> saved {out} val {va_loss:.5f}")
        else:
            patience+=1
            if patience>=PATIENCE:
                print(f"Early stop {epoch}")
                break
    print(f"Done best {best:.5f} at {out}")

if __name__=="__main__":
    main()
