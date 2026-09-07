"""
Walk-forward backtest: compare StockHead ML predictions vs. baselines
on the true held-out test set (most recent 15% of each stock's data,
never seen during training or hyperparameter tuning).

Usage:
    python backtest.py            # hit-optimized checkpoint (default)
    python backtest.py --mse      # MSE-optimal checkpoint

Reports:
  - Per-stock & aggregate MSE, MAE, Hit Rate
  - 95% Wilson confidence interval for Hit Rate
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
from math import sqrt

import config
import fetch_data
from model.macro_forecaster import MacroForecaster
from model.stock_head import StockHead
from finetune.dataset_macro import StockMacroDataset, MACRO_SYMBOLS
from scipy.stats import spearmanr, norm


def _split_indices(dataset, val_frac, test_frac, purge_gap: int = 0):
    """Replicate the same three-way split used during training.
    If purge_gap>0, drops `purge_gap` windows around each cut to avoid
    information leakage from overlapping lookbacks (purged CV).
    """
    by_stock = {}
    for i in range(len(dataset)):
        sid = dataset._stock_idxs[i]
        by_stock.setdefault(sid, []).append(i)
    train_idx, val_idx, test_idx = [], [], []
    for stock_id, indices in by_stock.items():
        sorted_idx = sorted(indices, key=lambda i: dataset._window_idxs[i])
        n = len(sorted_idx)
        val_cut = max(1, int(n * (1 - val_frac - test_frac)))
        test_cut = max(1, int(n * (1 - test_frac)))
        # purge windows straddling the cuts
        if purge_gap > 0:
            val_start = min(val_cut + purge_gap, n)
            test_start = min(test_cut + purge_gap, n)
            train_idx.extend(sorted_idx[:val_cut])
            val_idx.extend(sorted_idx[val_start:test_cut])
            test_idx.extend(sorted_idx[test_start:])
        else:
            train_idx.extend(sorted_idx[:val_cut])
            val_idx.extend(sorted_idx[val_cut:test_cut])
            test_idx.extend(sorted_idx[test_cut:])
    return train_idx, val_idx, test_idx


def _compute_momentum_baseline(micro_df, pred_date, lookback_days=20):
    closes = micro_df['close'].dropna()
    hist = closes.loc[:pred_date].tail(lookback_days + 1)
    if len(hist) < lookback_days // 2:
        return 0.0
    returns = hist.pct_change().dropna()
    return float(returns.mean())


def wilson_ci(hit_rate, n, z=1.96):
    """Wilson score interval for binomial proportion."""
    if n == 0:
        return 0, 0
    p = hit_rate
    denom = 1 + z*z/n
    centre = (p + z*z/(2*n)) / denom
    margin = z * sqrt((p*(1-p)/n + z*z/(4*n*n))) / denom
    return centre - margin, centre + margin


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mse', action='store_true', help='Use MSE-optimal checkpoint (default: hit-optimized)')
    parser.add_argument('--fee-bps', type=float, default=0.0, help='One-way fee in basis points (e.g. 5 = 0.05%%). Applied round-trip to PnL.')
    parser.add_argument('--purged', action='store_true', help='Purged split: drop PRED_LEN windows around train/val/test cuts')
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
    purge_gap = config.PRED_LEN if args.purged else 0
    _, _, test_idx = _split_indices(dataset, val_frac=0.15, test_frac=0.15, purge_gap=purge_gap)
    print(f"  Total samples: {len(dataset)}  Test samples: {len(test_idx)}" + (" (purged)" if purge_gap else ""))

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

    # 9. Aggregate with confidence intervals
    print("\n" + "=" * 66)
    print("  AGGREGATE (all stocks pooled)")
    print("=" * 66)
    actual_all = test_actuals
    ml_pred_all = test_ml_preds
    mom_pred_all = test_mom_preds

    ml_mse_agg = float(np.mean((ml_pred_all - actual_all)**2))
    mom_mse_agg = float(np.mean((mom_pred_all - actual_all)**2))
    ml_mae_agg = float(np.mean(np.abs(ml_pred_all - actual_all)))
    mom_mae_agg = float(np.mean(np.abs(mom_pred_all - actual_all)))
    ml_hit_agg = float(np.mean((ml_pred_all > 0) == (actual_all > 0)))
    mom_hit_agg = float(np.mean((mom_pred_all > 0) == (actual_all > 0)))
    naive_hit = float(np.mean(actual_all > 0))

    n_total = len(actual_all)
    ml_ci_lo, ml_ci_hi = wilson_ci(ml_hit_agg, n_total)
    mom_ci_lo, mom_ci_hi = wilson_ci(mom_hit_agg, n_total)

    print(f"  Samples: {n_total}")
    print(f"  ML MSE:    {ml_mse_agg:.6f}")
    print(f"  Mom MSE:   {mom_mse_agg:.6f}")
    print(f"  ML MAE:    {ml_mae_agg:.4f}")
    print(f"  Mom MAE:   {mom_mae_agg:.4f}")
    print(f"  ML Hit%:   {ml_hit_agg*100:.1f}%  (95% CI: {ml_ci_lo*100:.1f}%–{ml_ci_hi*100:.1f}%)")
    print(f"  Mom Hit%:  {mom_hit_agg*100:.1f}%  (95% CI: {mom_ci_lo*100:.1f}%–{mom_ci_hi*100:.1f}%)")
    print(f"  Naive%s:   {naive_hit*100:.1f}%  (always predict up)")

    # 10. Trading simulation
    print("\n" + "=" * 66)
    print("  TRADING SIMULATION (long if pred>0, short if pred<0)")
    if args.fee_bps > 0 or args.threshold > 0:
        print(f"  [fee={args.fee_bps}bps one-way | threshold={args.threshold:.4f} | purged={args.purged}]")
    print("=" * 66)

    fee = args.fee_bps / 10000.0  # bps -> fraction

    def simulate_pnl(preds, actuals, fee_oneway=0.0, thresh=0.0):
        # fee applied round-trip: subtract 2*fee from each trade's pnl
        # thresh: only trade if |pred| > thresh; otherwise pnl=0, no fee
        pos = np.sign(preds)
        if thresh > 0:
            mask = np.abs(preds) > thresh
            pos = pos * mask  # 0 where low conviction -> no trade, no fee
            pnl = pos * actuals - np.abs(pos) * 2 * fee_oneway
            # for Sharpe, keep zeros for filtered trades (dilutes but honest)
        else:
            pnl = pos * actuals - 2 * fee_oneway  # fee every trade
            # when fee>0 but no thresh, even losing trades pay fee
            if fee_oneway == 0:
                pnl = pos * actuals
        total = np.sum(pnl)
        # Sharpe on filtered series: std includes zeros (honest)
        sharpe = np.mean(pnl) / (np.std(pnl) + 1e-8) * np.sqrt(252 / config.PRED_LEN)
        n_trades = int(np.sum(np.abs(pos) > 0))
        hit = float(np.mean((np.sign(preds[mask]) == np.sign(actuals[mask])))) if thresh > 0 and n_trades > 0 else float(np.mean((np.sign(preds) == np.sign(actuals)))) if thresh == 0 else 0.0
        return total, sharpe, np.cumsum(pnl), n_trades, hit

    ml_total, ml_sharpe, _, ml_n, ml_hit_thr = simulate_pnl(ml_pred_all, actual_all, fee, args.threshold)
    mom_total, mom_sharpe, _, mom_n, mom_hit_thr = simulate_pnl(mom_pred_all, actual_all, fee, args.threshold)

    print(f"  {'':>15} {'ML Head':>12} {'Momentum':>12}")
    print(f"  {'Cumulative PnL':>15} {ml_total:>+12.4f} {mom_total:>+12.4f}")
    print(f"  {'Annual Sharpe':>15} {ml_sharpe:>+12.2f} {mom_sharpe:>+12.2f}")
    if args.fee_bps > 0 or args.threshold > 0:
        print(f"  {'Trades taken':>15} {ml_n:>12d} {mom_n:>12d}  (of {len(actual_all)} windows)")
        if args.threshold > 0:
            print(f"  {'Hit @thresh':>15} {ml_hit_thr*100:>11.1f}% {mom_hit_thr*100:>11.1f}%")

    print("\n  Stock-level Sharpe:")
    for r in sorted(all_results, key=lambda x: x['spearman'], reverse=True):
        ml_s, _, _, _, _ = simulate_pnl(
            test_ml_preds[np.array(test_stock_names) == r['symbol']],
            test_actuals[np.array(test_stock_names) == r['symbol']],
            fee, args.threshold
        )
        mom_s, _, _, _, _ = simulate_pnl(
            test_mom_preds[np.array(test_stock_names) == r['symbol']],
            test_actuals[np.array(test_stock_names) == r['symbol']],
            fee, args.threshold
        )
        hit_lo, hit_hi = wilson_ci(r['ml_hit'] / 100, r['n'])
        print(f"    {r['symbol']:>8}: ML={ml_s:+7.4f}  Mom={mom_s:+7.4f}  "
              f"Hit={r['ml_hit']:.1f}%  CI=({hit_lo*100:.1f}–{hit_hi*100:.1f})  "
              f"Spearman={r['spearman']:+.3f}  (n={r['n']})")

    print("\n" + "=" * 66)
    print("  DONE")
    print("=" * 66)


if __name__ == "__main__":
    main()
