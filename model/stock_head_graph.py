# model/stock_head_graph.py
"""
StockHeadGraph: per-stock multi-horizon head.

Despite the name, symbols do NOT see each other: attention runs over a sequence
of length 1, so it is a residual linear layer (tests/test_pipeline.py pins this
down). Letting a day's 18 symbols attend to each other would not help by itself:
each one's input is the SAME macro vector plus a constant embedding, so there is
no stock-specific state to pass around. An "oil -> transport" link needs
per-stock inputs first; walk_forward.py tests whether those add anything.
"""
import torch, torch.nn as nn

class StockHeadGraph(nn.Module):
    def __init__(self, n_symbols: int, d_model: int = 64, embed_dim: int = 16, horizons=[1,5,8], nhead=4):
        super().__init__()
        self.n_symbols=n_symbols; self.horizons=horizons; self.d_model=d_model
        self.embedding = nn.Embedding(n_symbols, embed_dim)
        self.embed_dropout = nn.Dropout(0.15)
        self.attn = nn.MultiheadAttention(d_model+embed_dim, nhead, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(d_model+embed_dim)
        hidden=32
        self.trunk = nn.Sequential(nn.Linear(d_model+embed_dim, hidden), nn.GELU(), nn.Dropout(0.25), nn.Linear(hidden, hidden), nn.GELU())
        self.heads = nn.ModuleList([nn.Linear(hidden, 1) for _ in horizons])
        # sector init hint: filled later if needed
    def forward(self, repr_batch: torch.Tensor, sym_idx: torch.Tensor):
        # repr_batch [B,d_model], sym_idx [B]
        emb = self.embed_dropout(self.embedding(sym_idx))  # [B,embed]
        x = torch.cat([repr_batch, emb], dim=1).unsqueeze(1)  # [B,1,D]
        attn_out,_ = self.attn(x, x, x)  # [B,1,D]
        x = self.norm(x + attn_out).squeeze(1)  # [B,D]
        h = self.trunk(x)  # [B,hidden]
        outs = [head(h).squeeze(1) for head in self.heads]  # each [B]
        return torch.stack(outs, dim=1)  # [B, H]
    def forward_single(self, repr_batch, sym_idx, horizon_idx=2):
        return self.forward(repr_batch, sym_idx)[:, horizon_idx]
