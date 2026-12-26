# main.py
"""
Standalone CLI entry point for the Macro/Micro Forecaster Visualizer.

    python main.py

In support mode (config.MODE == "support"), importing this module does NOT
run the CLI — it only exposes get_signal() / get_charts() / get_full_analysis()
(re-exported from support_api.py) for use as a library.
"""

import sys

import config

# Re-exported for `from main import get_signal, get_charts` in support mode.
from support_api import get_signal, get_charts, get_full_analysis  # noqa: F401


def _print_header():
    print("=" * 60)
    print("  MACRO-MICRO FORECASTER - Standalone Visualizer")
    print("=" * 60)
    print()


def _print_symbol_menu():
    print("Available micro symbols:")
    syms = config.MICRO_SYMBOLS
    rows = []
    for i in range(0, len(syms), 4):
        row = syms[i:i + 4]
        cells = [f"[{i + j + 1}]".ljust(5) + row[j].ljust(7) for j in range(len(row))]
        rows.append("  " + "  ".join(cells))
    print("\n".join(rows))
    print()


def _resolve_symbol(raw: str) -> str:
    raw = raw.strip()
    if raw.isdigit():
        idx = int(raw) - 1
        if 0 <= idx < len(config.MICRO_SYMBOLS):
            return config.MICRO_SYMBOLS[idx]
        raise ValueError(f"Invalid selection number: {raw}")
    return raw.upper()


def _step(label: str, fn, *args, **kwargs):
    print(f"{label}...", end=" ", flush=True)
    result = fn(*args, **kwargs)
    print("ok")
    return result


def run_cli():
    import fetch_data
    import forecaster
    import project_micro
    import visualize

    _print_header()
    _print_symbol_menu()

    raw = input("Select a symbol (enter number or ticker): ")
    try:
        symbol = _resolve_symbol(raw)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)

    print()

    macro_data, vix_series = _step(
        "[1/4] Fetching macro data...    ",
        fetch_data.fetch_macro_data, lookback_days=config.LOOKBACK
    )

    micro_df = _step(
        f"[2/4] Fetching {symbol} data...",
        fetch_data.fetch_micro_data, symbol, lookback_days=config.LOOKBACK
    )

    model = forecaster.load_model()
    signal = model.signal(macro_data, vix_series)
    print(f"[3/4] Running model inference...    ok  Signal: {signal:+.2f}")

    correlations = project_micro.macro_correlations(micro_df, macro_data)
    print(f"[3b/4] Macro correlations for {symbol}...  ok")
    top = sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True)[:3]
    for sym, r in top:
        print(f"         {sym}: r={r:+.3f}")

    # Stocks outside the training list fall back to momentum + signal
    forecast = model.stock_forecast(symbol, macro_data, vix_series, micro_df)
    pred_return = forecast[config.PRED_LEN] if forecast else None
    if forecast is None:
        print(f"[3c/4] {symbol} not in the trained model, using momentum fallback")
    elif forecast['informed'][config.PRED_LEN]:
        print(f"[3c/4] Forecast for {symbol}: {pred_return:+.2%} over {config.PRED_LEN} days")
    else:
        print(f"[3c/4] No usable signal for {symbol}; showing its long-run average, {pred_return:+.2%}")

    projected = project_micro.project_trajectory(
        micro_df, signal=signal, pred_len=config.PRED_LEN, pred_return=pred_return)

    macro_path = visualize.plot_macro_overview(macro_data, vix_series, lookback=config.LOOKBACK)
    micro_path = visualize.plot_micro_projection(micro_df, projected, signal or 0.0,
                                                  symbol, correlations=correlations)
    print("[4/4] Generating charts...    ok")

    print()
    print(f"Charts saved to {config.CHARTS_DIR}/")
    return macro_path, micro_path


if __name__ == "__main__" and config.MODE == "standalone":
    run_cli()
