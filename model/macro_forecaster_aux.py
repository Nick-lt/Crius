# model/macro_forecaster_aux.py
"""MacroForecaster with auxiliary SPY/IWM direction heads — enforces macro signal carries energy/broad market."""
import torch, torch.nn as nn
from .macro_forecaster import MacroForecaster

class MacroForecasterAux(MacroForecaster):
    def __init__(self, n_features=44, lookback=120, pred_len=8, d_model=64, nhead=4, num_layers=3, dim_feedforward=256, dropout=0.1):
        super().__init__(n_features, lookback, pred_len, d_model, nhead, num_layers, dim_feedforward, dropout)
        self.aux_head = nn.Sequential(
            nn.Linear(d_model, 32), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(32, 2)  # [SPY_dir_logit, IWM_dir_logit]
        )
    def forward_aux(self, x):
        pooled = self.encode(x)
        signal = torch.tanh(self.head(pooled))  # [B,1]
        aux = self.aux_head(pooled)  # [B,2]
        return signal, aux
    def forward(self, x):
        # keep compat: return signal only
        return super().forward(x)
