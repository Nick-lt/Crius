# config.py
"""
Central configuration for the Macro/Micro Forecaster Visualizer.
"""

# "standalone" -> running main.py drives an interactive CLI
# "support"    -> importing main.py exposes only get_signal()/get_charts(), no CLI runs
MODE = "standalone"

# Must match MacroForecaster training config (model/macro_forecaster.py,
# finetune/dataset_macro.py)
LOOKBACK = 120
PRED_LEN = 8

MODEL_PATH = "outputs/models/macro_forecaster/best.pt"
STOCK_HEAD_PATH = "outputs/models/stock_heads/best_hit.pt"  # hit-rate-optimized; use best.pt for lower MSE
CHARTS_DIR = "outputs/charts"

# 8 anchors for correlations, charts and the V3 encoder (58 features).
# The V1 model behind get_signal()/main.py uses only the first 7 (7*5 + VIX = 36);
# its list lives in finetune/dataset_macro.py.
MACRO_SYMBOLS = ['SPY', 'IWM', 'TLT', 'IEF', 'HYG', 'GLD', 'UUP', 'XLE']
MACRO_DISPLAY_NAMES = {
    'SPY': 'S&P 500 (SPY)',
    'IWM': 'Russell 2000 (IWM)',
    'TLT': '20Y+ Treasury (TLT)',
    'IEF': '7-10Y Treasury (IEF)',
    'HYG': 'High Yield Credit (HYG)',
    'GLD': 'Gold (GLD)',
    'UUP': 'US Dollar Bullish (UUP)',
    'XLE': 'Energy (XLE)',
}

MICRO_SYMBOLS = [
    'TSLA', 'NVDA', 'AAPL', 'MSFT', 'AMZN',
    'META', 'GOOGL', 'AMD', 'INTC', 'XLC',
    'NFLX', 'BABA', 'CRM', 'PYPL', 'IYT',
    'JPM', 'UNH', 'COST',
]
# sector map for embedding init
SECTOR_MAP = {
    'TSLA':'consumer', 'NVDA':'tech', 'AAPL':'tech', 'MSFT':'tech', 'AMZN':'consumer',
    'META':'tech', 'GOOGL':'tech', 'AMD':'tech', 'INTC':'tech', 'XLC':'tech',
    'NFLX':'consumer', 'BABA':'consumer', 'CRM':'tech', 'PYPL':'fintech', 'IYT':'transport',
    'JPM':'finance', 'UNH':'health', 'COST':'consumer',
}

# project_micro.py: signal * volatility * SCALING_FACTOR is added to momentum drift
PROJECTION_SCALING_FACTOR = 0.5

# Thresholds for signal labeling / chart coloring
BULLISH_THRESHOLD = 0.2
BEARISH_THRESHOLD = -0.2

VIX_TICKER = "^VIX"
