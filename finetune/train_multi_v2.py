"""
Train multi on V2 encoder (44 feat).
Saves to outputs/models/stock_heads/multi_v2.pt
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import os, argparse, numpy as np, torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
import fetch_data
from model.macro_forecaster import MacroForecaster
from model.stock_head_multi import StockHeadMulti
from finetune.dataset_multi_v2 import StockMacroDatasetMultiV2
from finetune.dataset_macro_v2 import N_FEATURES_V2

EPOCHS=80
BATCH_SIZE=64
LR=2e-3
WEIGHT_DECAY=1e-4
EMBED_L2=1e-3
EMBED_DROPOUT=0.15
VAL_FRACTION=0.15
TEST_FRACTION=0.15
PATIENCE=10
BCE_LAMBDA=0.05
BCE_TEMP=10.0

def _split_indices(ds, val_frac, test_frac):
    by_stock={}
    for i in range(len(ds)):
        by_stock.setdefault(ds._stock_idxs[i], []).append(i)
    train_idx, val_idx, test_idx, test_dates=[],[],[],[]
    for sid, idxs in by_stock.items():
        s=sorted(idxs, key=lambda i: ds._window_idxs[i])
        n=len(s)
        val_cut=max(1,int(n*(1-val_frac-test_frac)))
        test_cut=max(1,int(n*(1-test_frac)))
        train_idx.extend(s[:val_cut]); val_idx.extend(s[val_cut:test_cut]); test_idx.extend(s[test_cut:])
        for j in s[test_cut:]:
            wpos=ds._window_idxs[j]
            test_dates.append(str(ds._common_idx[wpos+ds.lookback].date()))
    return train_idx, val_idx, test_idx, test_dates

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--horizons', nargs='+', type=int, default=[1,5,8])
    args=parser.parse_args()
    horizons=args.horizons
    device='cuda' if torch.cuda.is_available() else 'cpu'
    print(f"V2 horizons {horizons} n_feat {N_FEATURES_V2} device {device}")
    enc=MacroForecaster(n_features=N_FEATURES_V2, lookback=120, pred_len=8)
    enc.load_state_dict(torch.load("outputs/models/macro_forecaster/best_v2.pt", map_location=device, weights_only=True))
    enc.to(device).eval()
    for p in enc.parameters(): p.requires_grad=False
    print("Fetching...")
    macro_data, vix=fetch_data.fetch_macro_data(lookback_days=1400)
    micro_data={}
    for sym in __import__('config').MICRO_SYMBOLS:
        try:
            df=fetch_data.fetch_micro_data(sym, lookback_days=1400)
            if len(df)>130: micro_data[sym]=df
        except: pass
    print(len(micro_data),"symbols")
    ds=StockMacroDatasetMultiV2(macro_data, vix, micro_data, lookback=120, horizons=horizons)
    print("samples",len(ds))
    tr_idx, va_idx, te_idx, te_dates=_split_indices(ds, VAL_FRACTION, TEST_FRACTION)
    print(f"Train {len(tr_idx)} Val {len(va_idx)} Test {len(te_idx)}")
    train_loader=DataLoader(Subset(ds, tr_idx), batch_size=BATCH_SIZE, shuffle=True)
    val_loader=DataLoader(Subset(ds, va_idx), batch_size=BATCH_SIZE, shuffle=False)
    head=StockHeadMulti(n_symbols=len(micro_data), d_model=64, embed_dim=16, hidden=32, horizons=horizons, dropout=0.25).to(device)
    opt=torch.optim.AdamW([{'params': head.stock_embedding.parameters(), 'weight_decay': EMBED_L2},{'params': list(head.shared.parameters())+list(head.heads.parameters()), 'weight_decay': WEIGHT_DECAY}], lr=LR)
    mse=torch.nn.MSELoss()
    # pre-encode
    print("Pre-encoding V2...")
    with torch.no_grad():
        tr_f,tr_i,tr_t=[],[],[]
        for x,sidx,tgt in train_loader:
            tr_f.append(enc.encode(x.to(device)).cpu()); tr_i.append(sidx); tr_t.append(tgt)
        tr_f=torch.cat(tr_f); tr_i=torch.cat(tr_i); tr_t=torch.cat(tr_t)
        va_f,va_i,va_t=[],[],[]
        for x,sidx,tgt in val_loader:
            va_f.append(enc.encode(x.to(device)).cpu()); va_i.append(sidx); va_t.append(tgt)
        va_f=torch.cat(va_f); va_i=torch.cat(va_i); va_t=torch.cat(va_t)
    print(f"Encoded {len(tr_f)}+{len(va_f)}")
    best_mse=float('inf'); best_hit=0; patience=0
    out_dir=Path("outputs/models/stock_heads"); out_dir.mkdir(parents=True, exist_ok=True)
    meta=dict(symbol_names=ds.symbol_names, horizons=horizons, d_model=64, embed_dim=16, test_dates=te_dates, n_test=len(te_idx), n_val=len(va_idx), n_train=len(tr_idx), n_features=N_FEATURES_V2)
    for epoch in range(1, EPOCHS+1):
        head.train()
        perm=torch.randperm(len(tr_f)); cum=0
        for i in range(0,len(tr_f),BATCH_SIZE):
            idx=perm[i:i+BATCH_SIZE]
            pred=head(tr_f[idx].to(device), tr_i[idx].to(device), embed_dropout=EMBED_DROPOUT)
            tgt=tr_t[idx].to(device)
            loss=mse(pred,tgt)+BCE_LAMBDA*F.binary_cross_entropy_with_logits(pred*BCE_TEMP, (tgt>0).float()) if BCE_LAMBDA>0 else mse(pred,tgt)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(head.parameters(),1.0); opt.step()
            cum+=loss.item()
        train_loss=cum/max(1,len(tr_f)//BATCH_SIZE)
        head.eval()
        vm=0; vh=0; vn=0
        with torch.no_grad():
            for i in range(0,len(va_f),BATCH_SIZE):
                pred=head(va_f[i:i+BATCH_SIZE].to(device), va_i[i:i+BATCH_SIZE].to(device))
                tgt=va_t[i:i+BATCH_SIZE].to(device)
                vm+=mse(pred,tgt).item()
                vh+=((pred>0)==(tgt>0)).float().mean().item()*pred.size(0)
                vn+=pred.size(0)
        vm/=max(1,len(va_f)//BATCH_SIZE); vh/=max(1,vn)
        print(f"Epoch {epoch:2d} train {train_loss:.5f} val_mse {vm:.5f} val_hit {vh:.2%}")
        if vm < best_mse:
            best_mse=vm; patience=0
            torch.save(dict(model_state_dict=head.state_dict(), **meta), str(out_dir/"multi_v2.pt"))
            print(f" -> multi_v2.pt val_mse {vm:.5f}")
        else:
            patience+=1
            if patience>=PATIENCE:
                print(f"Early stop {epoch}")
                break
        if vh > best_hit:
            best_hit=vh
            torch.save(dict(model_state_dict=head.state_dict(), **meta), str(out_dir/"multi_v2_hit.pt"))
            print(f" -> multi_v2_hit.pt hit {vh:.2%}")
    print(f"Done best_mse {best_mse:.5f} best_hit {best_hit:.2%}")

if __name__=="__main__":
    main()
