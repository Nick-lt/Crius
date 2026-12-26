"""
Tests verifying training/inference parity for the MacroForecaster feature pipeline.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch

import config
from finetune.dataset_macro import MacroDataset, MACRO_SYMBOLS
from run_model import build_feature_tensor
from model.macro_forecaster import MacroForecaster


def _synthetic_market_data(n_days: int = 300):
    """Deterministic synthetic OHLCV + VIX data for all MACRO_SYMBOLS."""
    today = pd.Timestamp.today().normalize()
    if today.dayofweek >= 5:
        today = today - pd.Timedelta(days=today.dayofweek - 4)
    dates = pd.bdate_range(end=today, periods=n_days)
    np.random.seed(0)
    data = {}
    for sym in MACRO_SYMBOLS:
        seed = sum(ord(c) for c in sym)
        np.random.seed(seed)
        returns = np.random.randn(n_days) * 0.015
        prices = 100 * np.exp(np.cumsum(returns))
        df = pd.DataFrame({
            'open': prices * (1 + np.random.randn(n_days) * 0.002),
            'high': prices * (1 + np.abs(np.random.randn(n_days)) * 0.004),
            'low': prices * (1 - np.abs(np.random.randn(n_days)) * 0.004),
            'close': prices,
            'volume': np.random.randint(5e5, 5e7, n_days),
        }, index=dates)
        data[sym] = df

    np.random.seed(42)
    vix = 15 + np.cumsum(np.random.randn(n_days) * 0.5)
    vix_series = pd.Series(np.clip(vix, 8, 60), index=dates, name='VIX')
    return data, vix_series, dates


def test_feature_tensor_parity():
    """
    build_feature_tensor() must produce the same feature tensor as
    MacroDataset.build_sample() for the same input window.
    """
    n_days = 300
    data, vix_series, _ = _synthetic_market_data(n_days)
    dataset = MacroDataset(data, vix_series, lookback=config.LOOKBACK, pred_len=config.PRED_LEN)

    # Pick a sample index with safe margins on both sides
    idx = 50
    x_expected, _ = dataset.build_sample(idx)

    # Truncate input data so that build_feature_tensor's "last lookback"
    # aligns with the sample's feature window.
    # Sample at idx uses common_idx[idx + lookback] as its exclusive end.
    # We keep only the first (idx + lookback) dates so that
    # common_idx[-lookback:] == common_idx[idx : idx + lookback].
    cutoff = dataset.common_idx[idx + config.LOOKBACK]
    truncated_data = {}
    for sym in MACRO_SYMBOLS:
        truncated_data[sym] = data[sym].loc[:cutoff].iloc[:-1]
    truncated_vix = vix_series.loc[:cutoff].iloc[:-1]

    x_actual = build_feature_tensor(truncated_data, truncated_vix, lookback=config.LOOKBACK)
    assert torch.allclose(x_actual.squeeze(0), x_expected, atol=1e-6), \
        f"Feature tensor mismatch at sample index {idx}"
    print(f"  PASS: feature tensor parity at idx={idx}")


def test_feature_tensor_shape():
    """build_feature_tensor returns shape [1, lookback, n_features]."""
    n_days = 300
    data, vix_series, _ = _synthetic_market_data(n_days)

    tensor = build_feature_tensor(data, vix_series, lookback=config.LOOKBACK)
    n_features = len(MACRO_SYMBOLS) * 5 + 1  # 7*5 + 1 = 36
    assert tensor.shape == (1, config.LOOKBACK, n_features), \
        f"Expected (1, {config.LOOKBACK}, {n_features}), got {tensor.shape}"
    print(f"  PASS: tensor shape = {tensor.shape}")


def test_feature_order():
    """Feature column order matches MACRO_SYMBOLS: per-symbol OHLCV then VIX."""
    n_days = 300
    data, vix_series, dates = _synthetic_market_data(n_days)

    tensor = build_feature_tensor(data, vix_series, lookback=config.LOOKBACK)
    t = tensor.squeeze(0).numpy()  # [lookback, 36]

    # Manually compute the first feature block (first symbol) and compare
    sym = MACRO_SYMBOLS[0]
    window_idx = pd.bdate_range(end=dates[-1], periods=config.LOOKBACK)

    df = data[sym].loc[window_idx][['open', 'high', 'low', 'close', 'volume']]
    expected_block = ((df - df.mean()) / (df.std() + 1e-8)).values

    assert np.allclose(t[:, :5], expected_block, atol=1e-6), \
        f"First symbol ({sym}) features misaligned"
    print(f"  PASS: feature order matches MACRO_SYMBOLS")


def test_signal_range():
    """Model output must always be in [-1, +1] regardless of input."""
    model = MacroForecaster()
    model.eval()
    with torch.no_grad():
        for _ in range(5):
            dummy = torch.randn(8, config.LOOKBACK, len(MACRO_SYMBOLS) * 5 + 1) * 10
            out = model(dummy)
            assert out.shape == (8, 1), f"Expected (8, 1), got {out.shape}"
            assert out.min() >= -1.0 and out.max() <= 1.0, \
                f"Signal out of range: [{out.min():.4f}, {out.max():.4f}]"
    print(f"  PASS: signal in [-1, +1] for all inputs")


def test_feature_count_vs_model():
    """The V1 model matches its own symbol list, and config still offers all of them."""
    expected = len(MACRO_SYMBOLS) * 5 + 1
    assert config.MACRO_SYMBOLS[:len(MACRO_SYMBOLS)] == MACRO_SYMBOLS
    model = MacroForecaster()
    assert model.n_features == expected, \
        f"Model n_features={model.n_features}, expected {expected} " \
        f"(={len(MACRO_SYMBOLS)} symbols * 5 + 1)"
    print(f"  PASS: n_features = {expected} = {len(MACRO_SYMBOLS)}*5+1")


if __name__ == "__main__":
    print("test_feature_tensor_parity...")
    test_feature_tensor_parity()
    print("test_feature_tensor_shape...")
    test_feature_tensor_shape()
    print("test_feature_order...")
    test_feature_order()
    print("test_signal_range...")
    test_signal_range()
    print("test_feature_count_vs_model...")
    test_feature_count_vs_model()
    print("\nAll tests passed!")
