"""
Walk-forward backtest: compare StockHead ML predictions vs. baselines
on the true held-out test set (most recent 15% of each stock's data,
never seen during training or hyperparameter tuning).

Usage:
    python backtest.py            # hit-optimized checkpoint (default)
    python backtest.py --mse      # MSE-optimal checkpoint

Reports:
  - Per-stock & aggregate MSE, MAE, Hit Rate
  - Edge over always-up with a date-block bootstrap CI, rank IC, portfolio Sharpe
  - Test period date range & market regime (SPY return)
  - Per-stock sample sizes
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import numpy as np
import torch
from torch.utils.data import Subset, DataLoader

import config
import fetch_data
from model.macro_forecaster import MacroForecaster
from model.stock_head import StockHead
from finetune.dataset_macro import StockMacroDataset, MACRO_SYMBOLS
from scipy.stats import spearmanr
from eval_stats import evaluate_predictions, format_report
from finetune.splits import SPLIT_ID, split_stock_dataset


def _compute_momentum_baseline(micro_df, pred_date, lookback_days=20):
    closes = micro_df['close'].dropna()
    hist = closes.loc[:pred_date].tail(lookback_days + 1)
    if len(hist) < lookback_days // 2:
        return 0.0
    returns = hist.pct_change().dropna()
    return float(returns.mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mse', action='store_true', help='Use MSE-optimal checkpoint (default: hit-optimized)')
    parser.add_argument('--fee-bps', type=float, default=0.0, help='One-way fee in basis points (e.g. 5 = 0.05%%). Applied round-trip to PnL.')
    parser.add_argument('--threshold', type=float, default=0.0, help='Only trade if |pred| > threshold (e.g. 0.005 = 0.5%%). Filters low-conviction signals.')
    args = parser.parse_args()

    outputs_dir = Path(__file__).resolve().parent / 'outputs' / 'models' / 'stock_heads'
    model_path = str(outputs_dir / ('best.pt' if args.mse else 'best_hit.pt'))

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    print("=" * 66)
    print(f"  BACKTEST: StockHead on held-out TEST set  [{Path(model_path).name}]")
    print("=" * 66)

    # 1. Load frozen encoder
    encoder = MacroForecaster(n_features=36, lookback=config.LOOKBACK, pred_len=config.PRED_LEN)
    encoder.load_state_dict(torch.load(config.MODEL_PATH, map_location=device, weights_only=True))
    encoder.to(device).eval()
    for p in encoder.parameters():
        p.requires_grad = False

    # 2. Load StockHead checkpoint (includes test_dates metadata)
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    head = StockHead(len(ckpt['symbol_names']), ckpt['d_model'], ckpt['embed_dim'])
    head.load_state_dict(ckpt['model_state_dict'])
    head.to(device).eval()
    sym_to_idx = {s: i for i, s in enumerate(ckpt['symbol_names'])}
    n_stocks = len(ckpt['symbol_names'])
    print(f"Loaded StockHead: {n_stocks} symbols")
    print(f"  Saved test date range: {min(ckpt['test_dates'])} to {max(ckpt['test_dates'])}")
    print(f"  Saved test samples: {ckpt['n_test']}")

    # 3. Fetch data (same params as training)
    print("Fetching data...")
    macro_data, vix_series = fetch_data.fetch_macro_data(lookback_days=1400)
    micro_data = {}
    for sym in config.MICRO_SYMBOLS:
        try:
            df = fetch_data.fetch_micro_data(sym, lookback_days=1400)
            if len(df) > config.LOOKBACK + config.PRED_LEN:
                micro_data[sym] = df
        except Exception as e:
            print(f"  skipping {sym}: {e}")
    print(f"  {len(micro_data)} micro symbols")

    # 4. Build dataset and replicate the three-way split
    dataset = StockMacroDataset(macro_data, vix_series, micro_data,
                                lookback=config.LOOKBACK, pred_len=config.PRED_LEN)
    _, _, test_idx = split_stock_dataset(dataset)
    print(f"  Total samples: {len(dataset)}  Test samples: {len(test_idx)}")
    if ckpt.get('split') != SPLIT_ID:
        print("  WARNING: checkpoint predates the shared split. Its encoder was early-stopped on\n"
              "  this very test period, so the numbers below are optimistic. Retrain both models.")

    # 5. Verify test set integrity via date match
    saved_dates_set = set(ckpt['test_dates'])
    actual_test_dates = []
    for i in test_idx:
        wpos = dataset._window_idxs[i]
        d = str(dataset._common_idx[wpos + dataset.lookback].date())
        actual_test_dates.append(d)
    matched = sum(1 for d in actual_test_dates if d in saved_dates_set)
    match_pct = 100.0 * matched / max(1, len(test_idx))
    print(f"  Test date overlap with saved checkpoint: {matched}/{len(test_idx)} ({match_pct:.1f}%)")
    if match_pct < 95:
        print("  WARNING: test set mismatch — data may have drifted from training run")
    print(f"  Test period: {min(actual_test_dates)} to {max(actual_test_dates)}")

    # Market regime: SPY return over the test period
    spy_raw = fetch_data.fetch_micro_data('SPY', lookback_days=1400)
    spy_close = spy_raw['close'].dropna()
    test_start = min(actual_test_dates)
    test_end = max(actual_test_dates)
    spy_perf = spy_close.loc[test_start:test_end]
    if len(spy_perf) > 1:
        spy_ret = (spy_perf.iloc[-1] / spy_perf.iloc[0] - 1) * 100
        print(f"  SPY return over test period: {spy_ret:+.1f}%")
    else:
        print("  SPY return over test period: N/A")

    # 6. Inference on test set
    test_subset = Subset(dataset, test_idx)
    test_loader = DataLoader(test_subset, batch_size=128, shuffle=False)

    test_ml_preds, test_actuals, test_stock_idxs = [], [], []
    print("Running inference on test set...")
    with torch.no_grad():
        for x, sidx, tgt in test_loader:
            macro_repr = encoder.encode(x.to(device))
            ml_pred = head(macro_repr, sidx.to(device)).cpu()
            test_ml_preds.append(ml_pred)
            test_actuals.append(tgt)
            test_stock_idxs.append(sidx)
    test_ml_preds = torch.cat(test_ml_preds).squeeze().numpy()
    test_actuals = torch.cat(test_actuals).numpy()
    test_stock_idxs = torch.cat(test_stock_idxs).numpy()
    print(f"  {len(test_ml_preds)} test predictions collected")

    # 7. Momentum baselines
    print("Computing baselines...")
    test_mom_preds = np.zeros(len(test_ml_preds))

    stock_test_indices = {i: [] for i in range(n_stocks)}
    for vi in range(len(test_idx)):
        sid = int(test_stock_idxs[vi])
        stock_test_indices[sid].append(vi)

    test_stock_names = []
    for stock_idx, indices in stock_test_indices.items():
        if not indices:
            continue
        sym = dataset.symbol_names[stock_idx]
        micro_df = micro_data[sym]
        test_stock_names.extend([sym] * len(indices))

        for vi in indices:
            sample_idx = test_idx[vi]
            window_pos = dataset._window_idxs[sample_idx]
            pred_date = dataset._common_idx[window_pos + config.LOOKBACK]
            mom = _compute_momentum_baseline(micro_df, pred_date)
            test_mom_preds[vi] = mom * config.PRED_LEN

    # 8. Per-stock results
    print("\n" + "=" * 66)
    print("  PER-STOCK RESULTS")
    print("=" * 66)
    print(f"  {'Symbol':>8} {'n':>5} {'ML MSE':>10} {'Mom MSE':>10} {'ML|Mom':>10} {'ML Hit%':>10} {'Mom Hit%':>10}")
    print("  " + "-" * 66)

    all_results = []
    stock_names_unique = list(set(test_stock_names))
    for sym in sorted(stock_names_unique):
        mask = np.array([s == sym for s in test_stock_names])
        actual = test_actuals[mask]
        ml_pred = test_ml_preds[mask]
        mom_pred = test_mom_preds[mask]

        ml_mse = float(np.mean((ml_pred - actual) ** 2))
        mom_mse = float(np.mean((mom_pred - actual) ** 2))
        ml_hit = float(np.mean((ml_pred > 0) == (actual > 0))) * 100
        mom_hit = float(np.mean((mom_pred > 0) == (actual > 0))) * 100
        corr, _ = spearmanr(ml_pred, actual) if len(actual) > 3 else (0, 0)

        all_results.append({
            'symbol': sym, 'n': len(actual),
            'ml_mse': ml_mse, 'mom_mse': mom_mse,
            'ml_hit': ml_hit, 'mom_hit': mom_hit,
            'spearman': corr,
        })
        ratio = f"{ml_mse / mom_mse:.3f}x" if mom_mse > 0 else "N/A"
        print(f"  {sym:>8} {len(actual):>5d} {ml_mse:>10.6f} {mom_mse:>10.6f} {ratio:>10} {ml_hit:>9.1f}% {mom_hit:>9.1f}%")

    # 9. Aggregate: intervals resample whole blocks of dates, because overlapping
    #    8-day windows on 18 correlated stocks are far from independent.
    print("\n" + "=" * 66)
    print("  AGGREGATE (95% CI, date-block bootstrap)")
    print("=" * 66)
    for name, p in (('ML', test_ml_preds), ('Momentum', test_mom_preds)):
        print(f"  {name:<9} MSE {np.mean((p - test_actuals)**2):.6f}  MAE {np.mean(np.abs(p - test_actuals)):.4f}")
    print(f"  {'Zero':<9} MSE {np.mean(test_actuals**2):.6f}  MAE {np.mean(np.abs(test_actuals)):.4f}  (predicts no move)\n")
    for name, p in (('ML', test_ml_preds), ('Momentum', test_mom_preds),
                    ('Always up', np.ones_like(test_ml_preds))):
        for thr in sorted({0.0, args.threshold}):
            if thr and name == 'Always up':
                continue
            m = evaluate_predictions(p, test_actuals, actual_test_dates, config.PRED_LEN,
                                     fee_bps=args.fee_bps, thr=thr)
            print("  " + format_report(f"{name}" + (f" |pred|>{thr}" if thr else ""), m))
    print("\n  'edge' = hit rate minus always predicting up on the same samples.")
    print("  'skill' = the same, corrected for how often the model says up; robust to drift.")
    print("  Only a CI that excludes 0 is evidence.")


if __name__ == "__main__":
    main()
