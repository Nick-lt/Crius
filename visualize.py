# visualize.py — Linear-grade charts for Crius
"""Chart generation: macro z-score overview + micro historical/projected chart.
Linear design system: #08090a canvas, #f7f8f8 text, brand indigo #5e6ad2, subtle white borders.
"""
import os
import matplotlib
import config
if config.MODE == "support":
    matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.gridspec as gridspec  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Linear palette — curated for 8 macro anchors
MACRO_COLORS = {
    'SPY': '#5e6ad2',  # brand indigo
    'IWM': '#7170ff',  # accent violet
    'XLE': '#e74c3c',  # energy = red
    'TLT': '#10b981',  # bonds = emerald
    'IEF': '#0ea5e9',  # bonds light blue
    'HYG': '#f59e0b',  # credit = amber
    'GLD': '#eab308',  # gold
    'UUP': '#8a8f98',  # dollar = muted
}

def _ensure_charts_dir():
    os.makedirs(config.CHARTS_DIR, exist_ok=True)

def _signal_label(signal: float) -> str:
    if signal > config.BULLISH_THRESHOLD:
        return "Bullish"
    if signal < config.BEARISH_THRESHOLD:
        return "Bearish"
    return "Neutral"

def _signal_color(signal: float) -> str:
    if signal > config.BULLISH_THRESHOLD:
        return "#2ecc71"
    if signal < config.BEARISH_THRESHOLD:
        return "#e74c3c"
    return "#f1c40f"

def _style_ax(ax, fig):
    fig.patch.set_facecolor('#08090a')
    ax.set_facecolor('#0f1011')
    for spine in ax.spines.values():
        spine.set_color((1, 1, 1, 0.08))
        spine.set_linewidth(0.8)
    ax.tick_params(colors='#8a8f98', labelsize=9)
    ax.xaxis.label.set_color('#8a8f98')
    ax.yaxis.label.set_color('#8a8f98')
    ax.title.set_color('#f7f8f8')
    ax.grid(True, color=(1, 1, 1, 0.04), linestyle='-', linewidth=0.6, axis='y')
    ax.set_axisbelow(True)

def plot_macro_overview(macro_data: dict, vix_series: pd.Series,
                         lookback: int = None, show: bool = None) -> str:
    lookback = lookback or config.LOOKBACK
    if show is None:
        show = (config.MODE == "standalone")
    _ensure_charts_dir()
    plt.rcParams['font.family'] = 'Inter'
    fig = plt.figure(figsize=(11.5, 6.2), constrained_layout=True)
    fig.patch.set_facecolor('#08090a')
    gs = gridspec.GridSpec(2, 1, height_ratios=[10, 1], hspace=0.06, figure=fig)
    ax = fig.add_subplot(gs[0])
    ax_note = fig.add_subplot(gs[1])
    ax_note.axis('off')
    ax_note.set_facecolor('#08090a')
    _style_ax(ax, fig)

    for sym in config.MACRO_SYMBOLS:
        closes = macro_data[sym]['close'].tail(lookback)
        z = (closes - closes.mean()) / (closes.std() + 1e-8)
        label = config.MACRO_DISPLAY_NAMES.get(sym, sym)
        color = MACRO_COLORS.get(sym, '#d0d6e0')
        ax.plot(z.index, z.values, label=label, color=color, linewidth=1.7, alpha=0.95, solid_joinstyle='round')
        # subtle glow on last segment
        ax.plot(z.index[-2:], z.values[-2:], color=color, linewidth=2.6, alpha=0.18, solid_capstyle='round')

    ax.axhline(0, color=(1, 1, 1, 0.12), linewidth=0.9, linestyle='--', alpha=0.9)
    ax.set_title(f"Macro Environment  ·  Last {lookback} trading days  ·  z-score", fontsize=13, pad=14, weight=500, color='#f7f8f8', loc='left')
    ax.set_xlabel("", color='#62666d')
    ax.set_ylabel("Normalized price", fontsize=10, color='#8a8f98')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d'))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=5, maxticks=8))
    plt.setp(ax.get_xticklabels(), rotation=0, ha='center', fontsize=9, color='#8a8f98')
    # legend: pill style, bottom
    leg = ax.legend(loc='upper left', fontsize=8.5, framealpha=0.0, ncols=4, handlelength=1.6, handletextpad=0.5, columnspacing=1.2, borderpad=0.6)
    for text in leg.get_texts():
        text.set_color('#d0d6e0')
    # VIX pill
    current_vix = float(vix_series.iloc[-1])
    vix_color = '#f1c40f' if current_vix < 20 else ('#e74c3c' if current_vix > 30 else '#f1c40f')
    ax_note.text(0.0, 0.5, f"VIX  {current_vix:.1f}", fontsize=10, weight=600, color=vix_color,
                 va='center', ha='left', transform=ax_note.transAxes,
                 bbox=dict(boxstyle='round,pad=0.32', facecolor=(1, 1, 1, 0.04), edgecolor=(1, 1, 1, 0.08), linewidth=0.8))
    ax_note.text(1.0, 0.5, "z-score · anchored to SPY · XLE = energy basket", fontsize=8, color='#62666d', va='center', ha='right', transform=ax_note.transAxes)

    out_path = os.path.join(config.CHARTS_DIR, "macro_overview.png")
    fig.savefig(out_path, dpi=200, facecolor=fig.get_facecolor(), bbox_inches='tight', pad_inches=0.18)
    if show:
        plt.show()
    plt.close(fig)
    return out_path

def plot_micro_projection(micro_df: pd.DataFrame, projected: pd.Series,
                           signal: float, symbol: str, show: bool = None,
                           correlations: dict = None) -> str:
    if show is None:
        show = (config.MODE == "standalone")
    _ensure_charts_dir()
    fig = plt.figure(figsize=(11.5, 6.2), constrained_layout=True)
    fig.patch.set_facecolor('#08090a')
    gs = gridspec.GridSpec(2, 1, height_ratios=[10, 1], hspace=0.06, figure=fig)
    ax = fig.add_subplot(gs[0])
    ax_note = fig.add_subplot(gs[1])
    ax_note.axis('off')
    ax_note.set_facecolor('#08090a')
    _style_ax(ax, fig)

    historical = micro_df['close']
    # historical
    ax.plot(historical.index, historical.values, color='#ecf0f1', linewidth=1.6, label='Historical', alpha=0.95)
    ax.fill_between(historical.index, historical.values, color='#ecf0f1', alpha=0.02, step=None)
    # projected
    color = _signal_color(signal)
    ax.plot(projected.index, projected.values, color=color, linewidth=2.0, linestyle='--', label='Crius projection', alpha=0.98,
            path_effects=[pe.Stroke(linewidth=4, foreground=color, alpha=0.12), pe.Normal()])
    # seam
    ax.axvline(historical.index[-1], color=(1, 1, 1, 0.18), linewidth=0.9, linestyle=':', alpha=0.9)
    ax.scatter([historical.index[-1]], [historical.values[-1]], color='#f7f8f8', s=18, zorder=5, alpha=0.95, edgecolors=(1, 1, 1, 0.35), linewidth=0.8)
    ax.scatter([projected.index[-1]], [projected.values[-1]], color=color, s=22, zorder=5, alpha=0.95, edgecolors='white', linewidth=0.9)

    label = _signal_label(signal)
    sign_str = f"+{signal:.2f}" if signal >= 0 else f"{signal:.2f}"
    # signal pill top-left
    ax.text(0.02, 0.96, f"  {label}  {sign_str}  ", transform=ax.transAxes, fontsize=10, weight=600, color='#0f1011',
            va='top', ha='left', bbox=dict(boxstyle='round,pad=0.30', facecolor=color, edgecolor=color, alpha=0.95))
    ax.text(0.02, 0.88, f"Macro signal  ·  {symbol}  ·  8D horizon", transform=ax.transAxes, fontsize=8, color='#8a8f98', va='top', ha='left')

    # correlations top-right
    if correlations:
        top = sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True)[:3]
        corr_str = "  ".join(f"{s} {r:+.2f}" for s, r in top)
        ax.text(0.98, 0.96, corr_str, transform=ax.transAxes, fontsize=7.5, color='#d0d6e0', va='top', ha='right',
                bbox=dict(boxstyle='round,pad=0.28', facecolor=(1, 1, 1, 0.04), edgecolor=(1, 1, 1, 0.08)))

    ax.set_title(f"{symbol}  —  Historical & Crius projection", fontsize=13, pad=14, weight=500, color='#f7f8f8', loc='left')
    ax.set_xlabel("", color='#62666d')
    ax.set_ylabel("Close  (USD)", fontsize=10, color='#8a8f98')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d'))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=5, maxticks=8))
    plt.setp(ax.get_xticklabels(), rotation=0, ha='center', fontsize=9, color='#8a8f98')
    leg = ax.legend(loc='lower left', fontsize=8.5, framealpha=0.0, handlelength=1.6)
    for text in leg.get_texts():
        text.set_color('#d0d6e0')

    ax_note.text(0.5, 0.5, "⚠  Projection is illustrative  ·  not financial advice  ·  signal × volatility drift, not a price forecast",
                 fontsize=8, color='#62666d', va='center', ha='center', transform=ax_note.transAxes)

    out_path = os.path.join(config.CHARTS_DIR, f"{symbol}_projection.png")
    fig.savefig(out_path, dpi=200, facecolor=fig.get_facecolor(), bbox_inches='tight', pad_inches=0.18)
    if show:
        plt.show()
    plt.close(fig)
    return out_path
