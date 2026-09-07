# model/macro_forecaster.py
"""
MacroForecaster: a small Transformer-encoder model that reads a
[lookback, n_features] window of normalized macro market data (OHLCV for
each macro symbol + VIX) and outputs a single scalar "macro signal" in
[-1, +1], where +1 = strongly bullish, -1 = strongly bearish.

Architecture:
    input projection (Linear) -> learned positional embedding
    -> TransformerEncoder (batch_first) -> mean-pool over time
    -> head (Linear -> GELU -> Linear) -> Tanh -> scalar signal
"""

import torch
import torch.nn as nn


class MacroForecaster(nn.Module):
    def __init__(self, n_features: int = 36, lookback: int = 120, pred_len: int = 8,
                 d_model: int = 64, nhead: int = 4, num_layers: int = 3,
                 dim_feedforward: int = 256, dropout: float = 0.1):
        super().__init__()
        self.n_features = n_features
        self.lookback = lookback
        # kept for interface/config compatibility (checkpoint metadata,
        # future multi-step variants); the model itself only emits a
        # single scalar signal today.
        self.pred_len = pred_len

        self.input_proj = nn.Linear(n_features, d_model)
        self.pos_embedding = nn.Parameter(torch.zeros(1, lookback, d_model))
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns the frozen pooled representation [batch, d_model] BEFORE the
        signal head — used by StockHead for per-stock return prediction.
        """
        seq_len = x.size(1)
        h = self.input_proj(x)
        h = h + self.pos_embedding[:, :seq_len, :]
        h = self.encoder(h)
        h = self.norm(h)
        return h.mean(dim=1)  # [batch, d_model]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [batch, lookback, n_features]
        returns: [batch, 1] tensor in [-1, +1]
        """
        pooled = self.encode(x)
        out = self.head(pooled)
        return torch.tanh(out)