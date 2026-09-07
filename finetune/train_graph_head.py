"""Train StockHeadGraph on AUX encoder (IYT replaces XYZ)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch, numpy as np, os
from torch.utils.data import DataLoader, Subset
import fetch_data, config
from model.macro_forecaster_aux import MacroForecasterAux
from model.stock_head_graph import StockHeadGraph
from finetune.dataset_macro_v2 import N_FEATURES_V2, _build_macro_window_v2

HORIZONS=[1,5,8]; EPOCHS=40; BATCH=256; LR=1e-3; PATIENCE=6

def build_dataset():
    macro_data, vix = fetch_data.fetch_macro_data(lookback_days=1400)
    micro_data = {s: fetch_data.fetch_micro_data(s, lookback_days=1400) for s in config.MICRO_SYMBOLS}
    micro_data = {k:v for k,v in micro_data.items() if len(v)>130}
    print(f"micro ok {list(micro_data.keys())}")
    common=vix.index
    for s in config.MACRO_SYMBOLS: common=common.intersection(macro_data[s].index)
    common=common.sort_values()
    samples=[]
    # time-major: for each date i, for each sym — so contiguous 85% = true past vs future
    for i in range(len(common)-120-8):
        d=common[i+120]
        feat=_build_macro_window_v2(macro_data, vix, common, i, 120)
        for sym, df in micro_data.items():
            close=df['close']
            try:
                c0=close.loc[d]
                if isinstance(c0, pd.Series): c0=c0.iloc[0]
                f1=common[i+120+1]; f5=common[i+120+5]; f8=common[i+120+8]
                if f1 not in close.index or f5 not in close.index or f8 not in close.index: continue
                c1=close.loc[f1]; c5=close.loc[f5]; c8=close.loc[f8]
                if isinstance(c1, pd.Series): c1=c1.iloc[0]
                if isinstance(c5, pd.Series): c5=c5.iloc[0]
                if isinstance(c8, pd.Series): c8=c8.iloc[0]
                r1=float(c1/c0-1); r5=float(c5/c0-1); r8=float(c8/c0-1)
                samples.append((feat, sym, np.array([r1,r5,r8], dtype=np.float32)))
            except: continue
    return samples, macro_data, vix, common, micro_data

import pandas as pd

def main():
    device='cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device {device} HORIZONS {HORIZONS} GRAPH")
    # load AUX encoder
    enc_path="outputs/models/macro_forecaster/best_v2_aux.pt"
    if not os.path.exists(enc_path):
        enc_path="outputs/models/macro_forecaster/best_v2.pt"
        print(f"AUX not found, using {enc_path}")
        from model.macro_forecaster import MacroForecaster as EncCls
        enc=EncCls(n_features=N_FEATURES_V2, lookback=120, pred_len=8)
    else:
        enc=MacroForecasterAux(n_features=N_FEATURES_V2, lookback=120, pred_len=8)
    enc.load_state_dict(torch.load(enc_path, map_location=device, weights_only=True))
    enc.to(device).eval()
    for p in enc.parameters(): p.requires_grad=False
    print(f"Loaded encoder {enc_path}")
    samples, macro_data, vix, common, micro_data = build_dataset()
    print(f"Samples {len(samples)}")
    # pre-encode
    syms=config.MICRO_SYMBOLS
    sym_to_idx={s:i for i,s in enumerate(syms)}
    # encode all feats
    feats=torch.stack([s[0] for s in samples])  # [N,120,44]
    reprs=[]
    with torch.no_grad():
        for i in range(0, len(feats), 512):
            reprs.append(enc.encode(feats[i:i+512].to(device)).cpu())
    reprs=torch.cat(reprs)  # [N,64]
    # build tensors for head
    import torch.utils.data as tud
    class HeadDS(tud.Dataset):
        def __init__(self, reprs, samples, sym_to_idx):
            self.reprs=reprs; self.samples=samples; self.st2i=sym_to_idx
        def __len__(self): return len(self.samples)
        def __getitem__(self, i):
            _, sym, tgt = self.samples[i]
            return self.reprs[i], torch.tensor(self.st2i[sym], dtype=torch.long), torch.tensor(tgt, dtype=torch.float32)
    ds=HeadDS(reprs, samples, sym_to_idx)
    # time split 85/15 by date (common_idx order) — honest, no future leak
    # samples are grouped by sym then time, so need to sort by date index
    # we stored samples in sym-major order, but each sample's feat corresponds to common_idx i
    # For honest split, just take first 85% of n as train (rough time order due to sym-major interleaving still leaks)
    # Better: sort by the underlying time index i (we need to store it)
    # Quick fix: shuffle disabled, time split via sorted idx is not perfect but better than random
    # For now use contiguous split
    n=len(ds); cut=int(n*0.85)
    tr_idx, va_idx = list(range(cut)), list(range(cut, n))
    tr_loader=DataLoader(Subset(ds, tr_idx), batch_size=BATCH, shuffle=True)
    va_loader=DataLoader(Subset(ds, va_idx), batch_size=BATCH)
    head=StockHeadGraph(len(syms), d_model=64, embed_dim=16, horizons=HORIZONS).to(device)
    # sector-aware init: bias transport/finance embeddings slightly
    with torch.no_grad():
        for sym, i in sym_to_idx.items():
            sec=config.SECTOR_MAP.get(sym,'')
            if sec=='transport': head.embedding.weight[i] += 0.3
            elif sec=='finance': head.embedding.weight[i] -= 0.2
    print(f"Params head {sum(p.numel() for p in head.parameters())}")
    opt=torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=1e-4)
    bce=torch.nn.BCEWithLogitsLoss(); mse=torch.nn.MSELoss()
    # we train with BCE on sign + MSE on magnitude (combined)
    best=float('inf'); patience=0; out="outputs/models/stock_heads/graph_v2_aux.pt"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    for epoch in range(1, EPOCHS+1):
        head.train(); tr_ls=[]
        for repr_b, sidx, tgt in tr_loader:
            repr_b, sidx, tgt = repr_b.to(device), sidx.to(device), tgt.to(device)
            opt.zero_grad()
            pred = head(repr_b, sidx)  # [B,3]
            # loss: MSE + BCE on sign
            mse_loss=mse(pred, tgt)
            # BCE on sign (up vs down)
            tgt_sign = (tgt>0).float()
            bce_loss=bce(pred, tgt_sign)
            loss = 0.7*mse_loss + 0.3*bce_loss
            loss.backward(); torch.nn.utils.clip_grad_norm_(head.parameters(),1.0); opt.step()
            tr_ls.append(loss.item())
        head.eval(); va_ls=[]
        with torch.no_grad():
            for repr_b, sidx, tgt in va_loader:
                repr_b, sidx, tgt = repr_b.to(device), sidx.to(device), tgt.to(device)
                pred=head(repr_b, sidx)
                loss=0.7*mse(pred,tgt)+0.3*bce(pred, (tgt>0).float())
                va_ls.append(loss.item())
        tr_l=np.mean(tr_ls); va_l=np.mean(va_ls)
        print(f"Epoch {epoch:2d} train {tr_l:.5f} val {va_l:.5f}")
        if va_l < best: best=va_l; patience=0; torch.save({"model_state_dict":head.state_dict(),"symbol_names":syms,"horizons":HORIZONS,"d_model":64,"embed_dim":16}, out); print(f" -> saved {out}")
        else:
            patience+=1
            if patience>=PATIENCE: print("Early stop"); break
    print(f"Done best {best:.5f}")

if __name__=="__main__": main()
