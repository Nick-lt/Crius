"""Train V3 AUX (58 feat: 50 macro +8 corr soft 60d)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import os, numpy as np, torch
from torch.utils.data import DataLoader, Subset
import fetch_data
from model.macro_forecaster_aux import MacroForecasterAux
from finetune.dataset_macro_v3 import MacroDatasetV3, N_FEATURES_V3
TRAIN_LOOKBACK_DAYS=1400; EPOCHS=60; BATCH_SIZE=64; LR=1e-4; WEIGHT_DECAY=1e-4; VAL_FRACTION=0.15; PATIENCE=8
def _time_split(ds, val_frac):
    n=len(ds); cut=int(n*(1-val_frac))
    # ds ordered by time (common_idx), so contiguous = time split
    return Subset(ds, list(range(cut))), Subset(ds, list(range(cut, n)))
def main():
    device='cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device {device} N={N_FEATURES_V3} V3 AUX 60d-corr soft")
    macro_data, vix = fetch_data.fetch_macro_data(lookback_days=TRAIN_LOOKBACK_DAYS)
    ds=MacroDatasetV3(macro_data, vix, lookback=120, pred_len=8)
    print(f"Samples {len(ds)}")
    tr, va=_time_split(ds, VAL_FRACTION); print(f"Train {len(tr)} Val {len(va)}")
    tr_loader=DataLoader(tr, batch_size=BATCH_SIZE, shuffle=True); va_loader=DataLoader(va, batch_size=BATCH_SIZE)
    model=MacroForecasterAux(n_features=N_FEATURES_V3, lookback=120, pred_len=8).to(device)
    print(f"Params {sum(p.numel() for p in model.parameters())}")
    opt=torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    mse=torch.nn.MSELoss(); bce=torch.nn.BCEWithLogitsLoss()
    os.makedirs("outputs/models/macro_forecaster", exist_ok=True)
    out="outputs/models/macro_forecaster/best_v3_aux.pt"
    best=float('inf'); patience=0
    for epoch in range(1, EPOCHS+1):
        model.train(); tr_ls=[]
        for x,y,y_aux in tr_loader:
            x,y,y_aux=x.to(device), y.to(device).unsqueeze(1), y_aux.to(device)
            opt.zero_grad(); sig, aux=model.forward_aux(x)
            loss=mse(sig,y)+0.3*bce(aux[:,0:1], y_aux[:,0:1])+0.2*bce(aux[:,1:2], y_aux[:,1:2])
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
            tr_ls.append(loss.item())
        model.eval(); va_ls=[]
        with torch.no_grad():
            for x,y,y_aux in va_loader:
                x,y,y_aux=x.to(device), y.to(device).unsqueeze(1), y_aux.to(device)
                sig, aux=model.forward_aux(x)
                va_ls.append((mse(sig,y)+0.3*bce(aux[:,0:1], y_aux[:,0:1])+0.2*bce(aux[:,1:2], y_aux[:,1:2])).item())
        tr_l=np.mean(tr_ls); va_l=np.mean(va_ls)
        print(f"Epoch {epoch:2d} train {tr_l:.5f} val {va_l:.5f}")
        if va_l < best: best=va_l; patience=0; torch.save(model.state_dict(), out); print(f" -> saved {out} val {va_l:.5f}")
        else:
            patience+=1
            if patience>=PATIENCE: print(f"Early stop {epoch}"); break
    print(f"Done best {best:.5f} at {out}")
if __name__=="__main__": main()
