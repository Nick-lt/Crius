"""
Out-of-sample backtest of the forecaster (forecaster.py).

    python backtest.py [--start 2021-11-01] [--fee-bps 5] [--threshold 0.005]

The model is refitted every quarter on data up to the day before, so no forecast
below comes from a model that has seen its own period. Returns run from the next
close after the forecast. No saved model is needed.

MSE ratio compares with the per-stock average known at the time: below 1 means the
features added something, exactly 1 means the model fell back to that average.
"""
import argparse

import numpy as np

import config
from eval_stats import evaluate_predictions, format_report
from forecaster import _closes, forward_returns, out_of_sample
from market_data import load_market

H = config.PRED_LEN


def running_mean(y: np.ndarray, horizon: int = H) -> np.ndarray:
    """Per-stock mean of the targets already known on each day."""
    known = np.isfinite(y)
    total, n = np.cumsum(np.where(known, y, 0), axis=0), np.cumsum(known, axis=0)
    lag = horizon + 1
    out = np.full(y.shape, np.nan)
    out[lag:] = total[:-lag] / np.where(n[:-lag] > 0, n[:-lag], np.nan)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--start', default='2021-11-01')
    ap.add_argument('--fee-bps', type=float, default=0.0, help='one-way fee, charged both ways')
    ap.add_argument('--threshold', type=float, default=0.0, help='trade only if |forecast| > this')
    args = ap.parse_args()

    macro, vix, micro = load_market()
    signal, stocks, informed = out_of_sample(macro, vix, micro, args.start)
    closes = _closes(micro, stocks.columns, vix.index)
    y_all = forward_returns(closes, H)
    rows = vix.index.get_indexer(stocks.index)
    y, base = y_all[rows], running_mean(y_all)[rows]
    mom = (closes.pct_change(20, fill_method=None)).to_numpy()[rows]
    pred = stocks.to_numpy()
    ok = np.isfinite(y) & np.isfinite(pred) & np.isfinite(base) & np.isfinite(mom)
    dates = np.repeat(np.arange(len(y))[:, None], y.shape[1], 1)

    print(f"{stocks.index[0].date()} to {stocks.index[-1].date()}, {ok.any(axis=1).sum()} days x {y.shape[1]} stocks")
    print(f"Model had a usable feature on {informed.mean():.0%} of days")
    print(f"MSE ratio vs. average known at the time: "
          f"{np.mean((pred - y)[ok] ** 2) / np.mean((base - y)[ok] ** 2):.4f}")
    print(f"Macro signal: min {signal.min():+.2f}, mean {signal.mean():+.2f}, max {signal.max():+.2f}\n")

    print("95% CI by date blocks:")
    for name, p in (('Model', pred), ('Momentum', mom), ('Always up', np.ones_like(pred))):
        for thr in sorted({0.0, args.threshold}) if name == 'Model' else (0.0,):
            m = evaluate_predictions(p[ok], y[ok], dates[ok], H, fee_bps=args.fee_bps, thr=thr)
            print("  " + format_report(name + (f" |pred|>{thr}" if thr else ""), m))

    print(f"\n  {'':6}{'hit':>7}{'always up':>11}{'MSE ratio':>11}")
    for i, s in enumerate(stocks.columns):
        k = ok[:, i]
        if k.any():
            t, p, b = y[k, i], pred[k, i], base[k, i]
            print(f"  {s:6}{np.mean((p > 0) == (t > 0)) * 100:6.1f}%{np.mean(t > 0) * 100:10.1f}%"
                  f"{np.mean((p - t) ** 2) / np.mean((b - t) ** 2):11.3f}")


if __name__ == '__main__':
    main()
