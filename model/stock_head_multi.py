import torch
import torch.nn as nn


class StockHeadMulti(nn.Module):
    """
    Multi-horizon per-stock head — predicts returns at multiple horizons
    simultaneously from a shared frozen macro representation.

    Horizons: by default [1, 5, 8] trading days.
    Architecture:
        macro_repr [64] ─┐
                         ├── concat → shared MLP → 3 separate linear heads
        stock_embed [16] ┘

    Trading edge vs single-horizon:
      - 1d head = for daytrader / quick 1R (your style)
      - 5d head = swing filter
      - 8d head = original Crius horizon (backward compatible)
      Rider/DT1 can weight horizons by holding period.
    """
    def __init__(self, n_symbols: int = 18, d_model: int = 64,
                 embed_dim: int = 16, hidden: int = 32,
                 horizons: list[int] = None, dropout: float = 0.25):
        super().__init__()
        self.horizons = horizons or [1, 5, 8]
        self.n_horizons = len(self.horizons)
        self.embed_dim = embed_dim
        self.d_model = d_model

        self.stock_embedding = nn.Embedding(n_symbols, embed_dim)
        nn.init.normal_(self.stock_embedding.weight, std=0.02)

        # shared trunk
        self.shared = nn.Sequential(
            nn.Linear(d_model + embed_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # one head per horizon
        self.heads = nn.ModuleList([nn.Linear(hidden, 1) for _ in self.horizons])

    def forward(self, macro_repr: torch.Tensor, stock_idx: torch.Tensor,
                embed_dropout: float = 0.0) -> torch.Tensor:
        """
        macro_repr: [batch, d_model]
        stock_idx:  [batch]
        returns:    [batch, n_horizons] — raw returns per horizon
        """
        emb = self.stock_embedding(stock_idx)
        if embed_dropout > 0 and self.training:
            mask = torch.rand_like(emb[:, :1]) > embed_dropout
            emb = emb * mask.float()
        x = torch.cat([macro_repr, emb], dim=-1)
        h = self.shared(x)
        outs = [head(h) for head in self.heads]  # list of [batch,1]
        return torch.cat(outs, dim=1)  # [batch, n_horizons]

    def forward_single(self, macro_repr, stock_idx, horizon_idx: int = 2, **kw):
        """Convenience: return single horizon prediction [batch,1]."""
        return self.forward(macro_repr, stock_idx, **kw)[:, horizon_idx:horizon_idx+1]
