import torch
import torch.nn as nn


class StockHead(nn.Module):
    """
    Multi-task per-stock return head that shares statistical strength
    across symbols via a learned symbol embedding + common MLP.

    Architecture:
        macro_repr [64]  ┐
                          ├── concat → Linear(80, 16) → GELU → Dropout → Linear(16, 1)
        stock_embed [16] ┘

    - encoder is frozen during training; only embedding + MLP learn
    - L2 on embedding + embedding dropout: zero-vector acts as "average stock"
    """
    def __init__(self, n_symbols: int = 15, d_model: int = 64,
                 embed_dim: int = 16, hidden: int = 16, dropout: float = 0.25):
        super().__init__()
        self.embed_dim = embed_dim
        self.d_model = d_model

        self.stock_embedding = nn.Embedding(n_symbols, embed_dim)
        nn.init.normal_(self.stock_embedding.weight, std=0.02)

        self.mlp = nn.Sequential(
            nn.Linear(d_model + embed_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, macro_repr: torch.Tensor, stock_idx: torch.Tensor,
                embed_dropout: float = 0.0) -> torch.Tensor:
        """
        macro_repr: [batch, d_model] — frozen encoder output
        stock_idx:  [batch] — integer indices into embedding table
        returns:    [batch, 1] — raw return prediction (not tanh-clipped)
        """
        emb = self.stock_embedding(stock_idx)

        if embed_dropout > 0 and self.training:
            mask = torch.rand_like(emb[:, :1]) > embed_dropout
            emb = emb * mask.float()

        x = torch.cat([macro_repr, emb], dim=-1)
        return self.mlp(x)
