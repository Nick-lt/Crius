# app.py — Crius Dashboard · Linear design system
"""
Streamlit dashboard — Linear-grade professional UI for Crius Macro/Micro Forecaster.
Run:  streamlit run app.py
"""
import config
config.MODE = "support"

import streamlit as st

from support_api import get_full_analysis

# ── page ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Crius — Macro / Micro Forecaster",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Linear CSS ────────────────────────────────────────────────────────
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
:root {
  --bg: #08090a;
  --panel: #0f1011;
  --surface: #191a1b;
  --border: rgba(255,255,255,0.08);
  --border-subtle: rgba(255,255,255,0.05);
  --text: #f7f8f8;
  --muted: #8a8f98;
  --dim: #62666d;
  --indigo: #5e6ad2;
  --violet: #7170ff;
  --green: #10b981;
  --red: #e74c3c;
  --amber: #f59e0b;
}
/* app bg */
.stApp { background: var(--bg) !important; }
[data-testid="stSidebar"] { background: var(--panel) !important; border-right: 1px solid var(--border-subtle); }
[data-testid="stHeader"] { background: transparent; }
h1, h2, h3, h4 { font-family: 'Inter', system-ui, sans-serif !important; font-feature-settings: "cv01","ss03"; }
p, span, div, label { font-family: 'Inter', system-ui, sans-serif; }
.block-container { padding-top: 1.2rem; max-width: 1280px; }
/* card */
.crius-card {
  background: rgba(255,255,255,0.02);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 16px 18px;
}
.crius-kicker {
  font-family: 'JetBrains Mono', monospace;
  font-size: 11px;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--dim);
}
.crius-title { font-size: 28px; font-weight: 510; letter-spacing: -0.6px; color: var(--text); line-height: 1.1; }
.crius-sub { font-size: 14px; color: var(--muted); line-height: 1.5; }
.pill {
  display: inline-flex; align-items: center; gap: 6px;
  padding: 4px 10px; border-radius: 9999px;
  font-size: 12px; font-weight: 500;
  border: 1px solid var(--border);
  background: rgba(255,255,255,0.04);
  color: var(--text);
}
.pill-bull { background: rgba(16,185,129,0.12); border-color: rgba(16,185,129,0.25); color: #34d399; }
.pill-bear { background: rgba(231,76,60,0.12); border-color: rgba(231,76,60,0.25); color: #f87171; }
.pill-neutral { background: rgba(245,158,11,0.10); border-color: rgba(245,158,11,0.22); color: #fbbf24; }
/* metric */
.metric-label { font-size: 11px; letter-spacing: 0.06em; text-transform: uppercase; color: var(--dim); font-family: 'JetBrains Mono', monospace; }
.metric-value { font-size: 22px; font-weight: 600; color: var(--text); letter-spacing: -0.4px; }
.metric-hint { font-size: 12px; color: var(--muted); }
/* divider */
hr { border-color: var(--border-subtle) !important; }
</style>
""", unsafe_allow_html=True)

# ── helpers ───────────────────────────────────────────────────────────
SIGNAL_COLORS = {"Bullish": "#10b981", "Bearish": "#e74c3c", "Neutral": "#f59e0b"}

def badge(signal: float, label: str) -> str:
    cls = {"Bullish": "pill-bull", "Bearish": "pill-bear", "Neutral": "pill-neutral"}.get(label, "pill-neutral")
    sign = f"+{signal:.2f}" if signal >= 0 else f"{signal:.2f}"
    return f'<span class="pill {cls}"><span style="width:7px;height:7px;border-radius:50%;background:currentColor;display:inline-block;"></span> {label} &nbsp;·&nbsp; {sign}</span>'

# ── header ────────────────────────────────────────────────────────────
st.markdown("""
<div style="display:flex; align-items:center; justify-content:space-between; gap:16px; margin-bottom:10px;">
  <div>
    <div class="crius-kicker">Crius · Macro / Micro Forecaster</div>
    <div class="crius-title">Signal-informed momentum projection</div>
    <div class="crius-sub">8 macro anchors (SPY · IWM · XLE · TLT · IEF · HYG · GLD · UUP) + 60d rolling correlation · Not financial advice.</div>
  </div>
  <div style="text-align:right; min-width: 180px;">
    <div class="crius-kicker">Status</div>
    <div class="pill" style="margin-top:6px;">◈ Live · yfinance · 120d window</div>
  </div>
</div>
""", unsafe_allow_html=True)
st.markdown("<hr style='margin: 12px 0 16px 0;'>", unsafe_allow_html=True)

# ── sidebar ───────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="crius-kicker" style="margin-bottom:8px;">Controls</div>', unsafe_allow_html=True)
    st.markdown('<div style="font-size:13px; color:#d0d6e0; margin-bottom:10px;">Wybierz micro symbol i uruchom analizę. Symbol testowy jest sprawdzany korelacją vs duże kotwice — poniżej progu odrzucamy dla danego dnia.</div>', unsafe_allow_html=True)
    symbol_mode = st.radio("Pick symbol by", ["List", "Custom ticker"], horizontal=True, label_visibility="collapsed")
    if symbol_mode == "List":
        symbol = st.selectbox("Micro symbol", config.MICRO_SYMBOLS, label_visibility="collapsed")
    else:
        symbol = st.text_input("Ticker", value="NVDA", label_visibility="collapsed", placeholder="e.g. NVDA").strip().upper()
        if not symbol:
            symbol = "NVDA"
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    run_clicked = st.button("Run analysis  →", type="primary", use_container_width=True)
    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown('<div class="metric-label">Model</div><div style="font-size:13px;color:#d0d6e0;">Ridge regression, 8 anchors + VIX</div>', unsafe_allow_html=True)
        st.markdown('<div style="height:8px"></div><div class="metric-label">DT1 hybrid</div><div style="font-size:13px;color:#d0d6e0;">OFF by default · <span style="font-family:JetBrains Mono,monospace">DT1_CRIUS_VETO=1</span> + <span style="font-family:JetBrains Mono,monospace">DT1_CORR_THR=0.25</span></div>', unsafe_allow_html=True)
    st.caption("Tip: przetestuj mały ticker w polu Custom — gate sprawdzi, czy korelacja 60d z 8 kotwicami jest silniejsza niż przypadek.")

if "analysis" not in st.session_state:
    st.session_state.analysis = None
    st.session_state.symbol = None

if run_clicked and symbol:
    with st.spinner(f"Fetching data & running Crius for {symbol}…"):
        try:
            st.session_state.analysis = get_full_analysis(symbol)
            st.session_state.symbol = symbol
        except Exception as e:
            st.session_state.analysis = None
            st.error(f"Something went wrong: {e}")

analysis = st.session_state.analysis

# ── empty state ───────────────────────────────────────────────────────
if analysis is None:
    st.markdown("""
<div class="crius-card" style="text-align:center; padding: 28px;">
  <div style="font-size:32px; line-height:1; margin-bottom:10px;">◈</div>
  <div style="font-size:15px; font-weight:500; color:#f7f8f8; margin-bottom:6px;">Pick a symbol in the sidebar and click Run analysis</div>
  <div style="font-size:13px; color:#8a8f98;">Wykresy zostaną wygenerowane z Linear-grade stylem · macro overview (z-score) + micro projection (history + 8D drift).</div>
</div>
""", unsafe_allow_html=True)
else:
    # ── top metrics row ───────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns([1.3, 1, 1, 1.2])
    with c1:
        st.markdown(f"""
<div class="crius-card">
  <div class="metric-label">Macro signal</div>
  <div style="margin-top:8px;">{badge(analysis["signal"], analysis["signal_label"])}</div>
  <div class="metric-hint" style="margin-top:10px;">Thresholds · Bull &gt; +0.20 · Bear &lt; −0.20</div>
</div>
""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
<div class="crius-card">
  <div class="metric-label">VIX</div>
  <div class="metric-value">{analysis['vix']:.1f}</div>
  <div class="metric-hint">CBOE Volatility Index · last close</div>
</div>
""", unsafe_allow_html=True)
    with c3:
        pr = analysis.get("pred_return")
        pr_txt = f"{pr:+.2%}" if pr is not None else "—"
        pred_hint = ("Not in the trained model" if pr is None else "Model forecast"
                     if analysis["pred_informed"] else "No usable signal · long-run average")
        st.markdown(f"""
<div class="crius-card">
  <div class="metric-label">Pred 8D return</div>
  <div class="metric-value">{pr_txt}</div>
  <div class="metric-hint">{pred_hint}</div>
</div>
""", unsafe_allow_html=True)
    with c4:
        sym = st.session_state.symbol
        corrs = analysis.get("macro_correlations") or {}
        top = sorted(corrs.items(), key=lambda x: abs(x[1]), reverse=True)[:2] if corrs else []
        top_txt = " · ".join(f"{s} {r:+.2f}" for s, r in top) if top else "—"
        st.markdown(f"""
<div class="crius-card">
  <div class="metric-label">Symbol</div>
  <div class="metric-value" style="font-family: JetBrains Mono, monospace; font-size:18px;">{sym}</div>
  <div class="metric-hint">Top corr · {top_txt}</div>
</div>
""", unsafe_allow_html=True)

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    # ── charts ────────────────────────────────────────────────────────
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="crius-kicker" style="margin-bottom:8px;">Macro overview · z-score · 120D</div>', unsafe_allow_html=True)
        st.image(analysis["macro_chart"], use_container_width=True)
    with col2:
        st.markdown(f'<div class="crius-kicker" style="margin-bottom:8px;">{st.session_state.symbol} · Historical & Crius projection · 8D</div>', unsafe_allow_html=True)
        st.image(analysis["micro_chart"], use_container_width=True)

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    # ── details expander ──────────────────────────────────────────────
    with st.expander("Details · projected prices & correlations", expanded=False):
        dc1, dc2 = st.columns([1.1, 1])
        with dc1:
            st.markdown('<div class="metric-label">Projected prices (next 8 business days)</div>', unsafe_allow_html=True)
            proj = analysis.get("projected_prices") or []
            # pretty table
            import pandas as pd
            idx = pd.bdate_range(start=pd.Timestamp.today() + pd.Timedelta(days=1), periods=len(proj))
            df = pd.DataFrame({"date": idx.date, "projected_close": [f"{x:.2f}" for x in proj]})
            st.dataframe(df, use_container_width=True, hide_index=True)
            st.caption("Drift = (1+pred_8D)^(1/8)−1 per day — illustrative, not a forecast.")
        with dc2:
            st.markdown('<div class="metric-label">Macro correlations · last 60 days (same test as the gate)</div>', unsafe_allow_html=True)
            link = analysis["corr_link"]
            import pandas as pd
            rows = sorted(link["corrs"].items(), key=lambda x: abs(x[1]), reverse=True)
            df2 = pd.DataFrame(rows, columns=["anchor", "r"])
            df2["r"] = df2["r"].map(lambda x: f"{x:+.3f}")
            verdict = "ADMITTED" if link["admitted"] else "REJECTED"
            st.dataframe(df2, use_container_width=True, hide_index=True)
            st.markdown(f'<span class="pill" style="margin-top:8px;">Max |r| {abs(link["corr"]):.2f} ({link["anchor"]}) · p={link["p_value"]:.3f} · {verdict}</span>', unsafe_allow_html=True)
            st.caption("Admitted = |r| ≥ 0.25 and p ≤ 0.05 after testing all 8 anchors. Same-day co-movement, not a forecast.")
            # pred dist
            pd_conf = analysis.get("pred_confidence")
            pd_std = analysis.get("pred_std")
            conf_txt = "n/a (no usable signal)" if pd_conf is None else f"{pd_conf:.2f}"
            if pd_conf is not None or pd_std is not None:
                st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
                st.markdown(f'<div class="metric-label">Uncertainty (50 refitted models)</div><div style="font-size:13px;color:#d0d6e0;">std {pd_std:.4f} · confidence {conf_txt}</div>' if pd_std is not None else "", unsafe_allow_html=True)

    st.markdown("""
<div style="margin-top: 10px; padding: 10px 12px; border-radius: 10px; background: rgba(255,255,255,0.02); border: 1px solid rgba(255,255,255,0.05); color:#62666d; font-size: 12px; text-align:center;">
⚠ Projection is illustrative only — not financial advice · Crius · 8 anchors · signal × volatility drift · gate: link must beat chance (p ≤ 0.05), then the stock forecast decides direction
</div>
""", unsafe_allow_html=True)
