# run_model.py
"""
Inference helpers: build the model's input tensor from live data and run
a forward pass to get the macro signal.

IMPORTANT: build_feature_tensor() must exactly replicate the normalization
logic in finetune/dataset_macro.py's MacroDataset.build_sample() (per-symbol,
per-window mean/std normalization, feature order, and VIX-as-31st-feature),
just applied to the single most recent window instead of a training sample.
"""

import os

import numpy as np
import pandas as pd
import torch

import config
from model.macro_forecaster import MacroForecaster
from model.stock_head import StockHead
from finetune.dataset_macro import MACRO_SYMBOLS  # source of truth for feature order


def _common_index(macro_data: dict, vix_series: pd.Series) -> pd.DatetimeIndex:
    common_idx = vix_series.index
    for sym in MACRO_SYMBOLS:
        common_idx = common_idx.intersection(macro_data[sym].index)
    return common_idx.sort_values()


def build_feature_tensor(macro_data: dict, vix_series: pd.Series,
                          lookback: int = 120) -> torch.Tensor:
    """
    Replicates dataset_macro.py's build_sample() logic but for the LAST
    window only (i.e. the most recent `lookback` trading days available).

    Returns tensor of shape [1, lookback, 36] ready for model inference
    (7 symbols x 5 OHLCV + VIX as 36th feature).
    Normalization: per-symbol, per-window (mean/std), same as training.
    """
    common_idx = _common_index(macro_data, vix_series)

    if len(common_idx) < lookback:
        raise ValueError(
            f"Not enough overlapping history to build a {lookback}-day window "
            f"(only {len(common_idx)} aligned trading days available)."
        )

    window_idx = common_idx[-lookback:]

    parts = []
    for sym in MACRO_SYMBOLS:
        df = macro_data[sym].loc[window_idx][['open', 'high', 'low', 'close', 'volume']]
        chunk = (df - df.mean()) / (df.std() + 1e-8)
        parts.append(chunk.values)  # [lookback, 5]

    x = np.concatenate(parts, axis=1)  # [lookback, 35]

    vix_window = vix_series.loc[window_idx].values.reshape(-1, 1)
    vix_norm = (vix_window - vix_window.mean()) / (vix_window.std() + 1e-8)
    x = np.concatenate([x, vix_norm], axis=1)  # [lookback, 36]

    tensor = torch.tensor(x, dtype=torch.float32).unsqueeze(0)  # [1, lookback, 36]
    return tensor


def load_model(model_path: str = None, device: str = None) -> MacroForecaster:
    """
    Loads the trained MacroForecaster weights. Exits gracefully (no raw
    exception/traceback) if the checkpoint file doesn't exist.
    """
    model_path = model_path or config.MODEL_PATH
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

    if not os.path.exists(model_path):
        print(f"No trained model found at {model_path}. Run train_macro_forecaster.py first.")
        raise SystemExit(1)

    model = MacroForecaster(n_features=36, lookback=config.LOOKBACK, pred_len=config.PRED_LEN)
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def predict_signal(model: MacroForecaster, tensor: torch.Tensor) -> float:
    """
    Runs model forward pass. Returns scalar in [-1, +1].
    +1 = strong bullish macro signal, -1 = strong bearish.
    """
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        out = model(tensor.to(device))
    return float(out.squeeze().item())


# ── Stock Head (per-symbol multi-task ML projection) ─────────────


def load_stock_head(device: str = None) -> tuple:
    """
    Load the trained StockHead + symbol mapping + frozen encoder.

    Returns (encoder, head, {symbol: stock_idx}) or (None, None, None)
    if the head checkpoint doesn't exist (graceful fallback).
    """
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

    if not os.path.exists(config.STOCK_HEAD_PATH):
        return None, None, None

    ckpt = torch.load(config.STOCK_HEAD_PATH, map_location=device, weights_only=False)
    n_stocks = len(ckpt['symbol_names'])
    head = StockHead(n_symbols=n_stocks, d_model=ckpt.get('d_model', 64),
                     embed_dim=ckpt.get('embed_dim', 16)).to(device)
    head.load_state_dict(ckpt['model_state_dict'])
    head.eval()

    encoder = load_model(device=device)

    sym_to_idx = {sym: i for i, sym in enumerate(ckpt['symbol_names'])}
    return encoder, head, sym_to_idx


def predict_stock_return(encoder: MacroForecaster, head: StockHead,
                         tensor: torch.Tensor, stock_idx: int) -> float:
    """
    Predict raw PRED_LEN forward return for a stock using the multi-task head.

    encoder: frozen MacroForecaster
    head:    trained StockHead
    tensor:  [1, lookback, 36] — from build_feature_tensor()
    stock_idx: int index into head.stock_embedding
    returns: float (e.g. 0.015 = predicted +1.5% over PRED_LEN days)
    """
    device = next(head.parameters()).device
    with torch.no_grad():
        repr_ = encoder.encode(tensor.to(device))  # [1, 64]
        idx_t = torch.tensor([stock_idx], device=device)
        pred = head(repr_, idx_t)  # [1, 1]
    return float(pred.squeeze().item())

def predict_multi_return(encoder: MacroForecaster, head, tensor: torch.Tensor,
                         stock_idx: int) -> dict:
    """
    Multi-horizon prediction wrapper.
    Works with StockHead (single) or StockHeadMulti (vector).
    Returns {horizon: pred_return} dict + 'all' list.
    """
    device = next(head.parameters()).device
    with torch.no_grad():
        repr_ = encoder.encode(tensor.to(device))
        idx_t = torch.tensor([stock_idx], device=device)
        out = head(repr_, idx_t)  # [1, H] or [1,1]
        vec = out.squeeze().cpu().numpy()
        if vec.ndim == 0:
            vec = np.array([float(vec)])
        else:
            vec = np.array(vec, dtype=float).flatten()
        horizons = getattr(head, 'horizons', [config.PRED_LEN])
        return {int(h): float(v) for h, v in zip(horizons, vec)} | {"all": vec.tolist(), "horizons": horizons}

def predict_stock_return_distribution(encoder: MacroForecaster, head: StockHead,
                                      tensor: torch.Tensor, stock_idx: int,
                                      n_samples: int = 20) -> dict:
    """
    MC-dropout uncertainty estimate for a stock prediction.

    Runs `n_samples` stochastic forward passes with dropout enabled
    (both MLP dropout and embedding dropout) and returns distribution stats.

    Returns dict with:
        mean: float — average predicted return
        std: float  — std across samples (uncertainty)
        samples: list[float] — raw samples
        confidence: float ∈ [0,1] — fraction of samples agreeing on sign(mean)
    """
    device = next(head.parameters()).device
    was_training = head.training
    head.train()  # enable dropout
    samples = []
    with torch.no_grad():
        repr_ = encoder.encode(tensor.to(device))  # [1, 64] — encoder stays in eval, no dropout there
        idx_t = torch.tensor([stock_idx], device=device)
        for _ in range(n_samples):
            # use training embed_dropout (0.15) to sample embedding uncertainty
            pred = head(repr_, idx_t, embed_dropout=0.15)
            samples.append(float(pred.squeeze().item()))
    if not was_training:
        head.eval()
    arr = torch.tensor(samples)
    mean = float(arr.mean().item())
    std = float(arr.std().item()) if len(samples) > 1 else 0.0
    # confidence = agreement on sign
    agree = sum(1 for s in samples if (s > 0) == (mean > 0)) / max(1, len(samples))
    return {"mean": mean, "std": std, "samples": samples, "confidence": float(agree)}
