# support_api.py
"""
Library interface for using the macro/micro forecaster inside other
trading scripts (config.MODE == "support").

    from support_api import get_signal, get_charts, get_full_analysis
"""

import config
import corr_verify
import fetch_data
import forecaster
import project_micro
import visualize


def _signal_label(signal: float) -> str:
    if signal > config.BULLISH_THRESHOLD:
        return "Bullish"
    if signal < config.BEARISH_THRESHOLD:
        return "Bearish"
    return "Neutral"


def _run_pipeline(micro_symbol: str):
    """Shared data fetching + model inference for both get_charts and get_full_analysis."""
    macro_data, vix_series = fetch_data.fetch_macro_data(lookback_days=config.LOOKBACK)
    micro_df = fetch_data.fetch_micro_data(micro_symbol, lookback_days=config.LOOKBACK)

    model = forecaster.load_model()
    signal = model.signal(macro_data, vix_series)

    correlations = project_micro.macro_correlations(micro_df, macro_data)

    macro_rets = corr_verify.returns_frame(macro_data, vix_series.index)
    micro_ret = corr_verify.returns_frame({micro_symbol: micro_df}, vix_series.index)[micro_symbol]
    link = corr_verify.verify_link(micro_ret, macro_rets)

    forecast = model.stock_forecast(micro_symbol, macro_data, vix_series, micro_df)
    pred_return = forecast[config.PRED_LEN] if forecast else None

    projected = project_micro.project_trajectory(
        micro_df, signal=signal, pred_len=config.PRED_LEN,
        correlations=correlations, pred_return=pred_return)

    macro_path = visualize.plot_macro_overview(macro_data, vix_series, lookback=config.LOOKBACK)
    micro_path = visualize.plot_micro_projection(micro_df, projected, signal, micro_symbol,
                                                  correlations=correlations)

    return {
        'signal': signal,
        'signal_label': _signal_label(signal),
        'macro_chart': macro_path,
        'micro_chart': micro_path,
        'vix': float(vix_series.iloc[-1]),
        'projected_prices': projected.tolist(),
        'macro_correlations': correlations,
        'corr_link': link.to_dict(),
        'pred_return': pred_return,
        'pred_informed': bool(forecast and forecast['informed'][config.PRED_LEN]),
        'pred_dist': {'mean': pred_return, 'std': forecast['std'],
                      'confidence': forecast['confidence']} if forecast else None,
        'pred_std': forecast['std'] if forecast else None,
        'pred_confidence': forecast['confidence'] if forecast else None,
    }


def get_signal() -> float:
    """Fetch latest macro data, run model, return signal scalar in [-1, +1]."""
    macro_data, vix_series = fetch_data.fetch_macro_data(lookback_days=config.LOOKBACK)
    return forecaster.load_model().signal(macro_data, vix_series)


def get_charts(micro_symbol: str) -> tuple:
    """
    Generate both charts, return file paths as (macro_path, micro_path).
    """
    result = _run_pipeline(micro_symbol)
    return result['macro_chart'], result['micro_chart']


def get_full_analysis(micro_symbol: str) -> dict:
    """
    Returns:
        {
            'signal': float,          # [-1, +1]
            'signal_label': str,      # 'Bullish' / 'Bearish' / 'Neutral'
            'macro_chart': str,       # file path
            'micro_chart': str,       # file path
            'vix': float,             # current VIX
            'projected_prices': list, # pred_len future price estimates
            'macro_correlations': dict,# {symbol: pearson_r}, full fetched history
            'corr_link': dict,        # 60d verdict: anchor, corr, p_value, admitted, corrs
            'pred_return': float,     # forecast PRED_LEN return, None if not trained on
            'pred_informed': bool,    # False = just the stock's long-run average
            'pred_dist': dict|None,   # {'mean','std','confidence'}
            'pred_std': float|None,   # spread across 50 refitted models
            'pred_confidence': float|None, # share agreeing on the sign, None if not informed
        }
    """
    return _run_pipeline(micro_symbol)
