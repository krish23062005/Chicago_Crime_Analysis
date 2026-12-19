import json
import os
import joblib
import pandas as pd
import streamlit as st

# Civic Cartography palette — single source of truth for CSS and Plotly
PALETTE = {
    "canvas": "#F6F8FA",
    "surface": "#FFFFFF",
    "surface_alt": "#EEF2F6",
    "ink": "#102233",
    "muted": "#556779",
    "subtle": "#6E8091",
    "rule": "#D8E0E8",
    "grid": "#E6ECF2",
    "accent": "#1E6FA8",       # Chicago Civic Blue
    "accent_dark": "#15517C",
    "accent_soft": "#E9F2F9",
    "signal": "#C43C35",       # Signal Crimson (peaks / high risk)
    "signal_soft": "#FCEEEB",
    "amber": "#B46B1B",        # Moderate risk / caution
    "amber_soft": "#FDF4E7",
    "ok": "#1F7A5C",           # Low risk / enforcement contrast
    "ok_soft": "#EBF6F1",
}

PLOTLY_SEQUENTIAL_BLUE = [
    "#D9EAF5", "#A8CCE4", "#6BA6CE", "#3283BB", "#1E6FA8", "#15517C"
]

PLOTLY_SEQUENTIAL_CRIMSON = [
    "#F6DDD9", "#E6ACA4", "#D5746B", "#C43C35", "#9B2C26"
]


# ---------------------------------------------------------------------------
# Cached Data & Model Loaders
# ---------------------------------------------------------------------------

@st.cache_data
def load_top_crimes():
    return pd.read_csv(os.path.join("data", "processed", "top_crime_types.csv"))


@st.cache_data
def load_monthly_crimes():
    return pd.read_csv(os.path.join("data", "processed", "monthly_crimes.csv"))


@st.cache_data
def load_weekday_crimes():
    return pd.read_csv(os.path.join("data", "processed", "weekday_crimes.csv"))


@st.cache_data
def load_top_communities():
    return pd.read_csv(os.path.join("data", "processed", "top_community_areas.csv"))


@st.cache_data
def load_hourly_trends():
    return pd.read_csv(os.path.join("data", "processed", "hourly_crime_trends.csv"))


@st.cache_data
def load_evaluation_metrics():
    return pd.read_csv(os.path.join("data", "processed", "model_evaluation_metrics.csv"))


@st.cache_data
def load_community_dict():
    with open(os.path.join("data", "processed", "community_areas.json"), "r") as f:
        return json.load(f)


@st.cache_data
def load_map_sample():
    path = os.path.join("data", "processed", "crime_map_sample.parquet")
    if os.path.exists(path):
        return pd.read_parquet(path)
    return pd.DataFrame()


@st.cache_resource
def load_crime_model():
    model_path = os.path.join("models", "crime_predictor.pkl")
    if os.path.exists(model_path):
        return joblib.load(model_path)
    return None


# ---------------------------------------------------------------------------
# Plotly Chart Styling Helper
# ---------------------------------------------------------------------------

def style_plotly_fig(fig, title=None, height=360, show_legend=False, margin=None):
    """Apply consistent Civic Cartography styling to a Plotly figure."""
    layout_kwargs = dict(
        font=dict(family="IBM Plex Sans, sans-serif", color=PALETTE["ink"], size=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        showlegend=show_legend,
        margin=margin or dict(l=12, r=18, t=44 if title else 18, b=28),
        hoverlabel=dict(
            bgcolor=PALETTE["ink"],
            bordercolor=PALETTE["ink"],
            font=dict(family="IBM Plex Sans, sans-serif", size=12, color="#FFFFFF"),
        ),
        coloraxis_showscale=False,
        xaxis=dict(
            gridcolor=PALETTE["grid"],
            zeroline=False,
            linecolor=PALETTE["rule"],
            tickfont=dict(color=PALETTE["muted"], size=11),
            title_font=dict(color=PALETTE["muted"], size=12),
        ),
        yaxis=dict(
            gridcolor=PALETTE["grid"],
            zeroline=False,
            linecolor=PALETTE["rule"],
            tickfont=dict(color=PALETTE["muted"], size=11),
            title_font=dict(color=PALETTE["muted"], size=12),
        ),
    )
    if title:
        layout_kwargs["title"] = dict(
            text=title,
            x=0,
            xanchor="left",
            font=dict(family="Plus Jakarta Sans, sans-serif", size=14, color=PALETTE["ink"], weight=600),
            pad=dict(b=10),
        )
    if show_legend:
        layout_kwargs["legend"] = dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(size=12, color=PALETTE["muted"]),
            bgcolor="rgba(0,0,0,0)",
        )
    fig.update_layout(**layout_kwargs)
    return fig


# ---------------------------------------------------------------------------
# Global Stylesheet (Scoped .cca-* classes + restrained Streamlit overrides)
# ---------------------------------------------------------------------------

def apply_custom_css():
    css = """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700&display=swap');

    :root {
        --cca-canvas: #F6F8FA;
        --cca-surface: #FFFFFF;
        --cca-surface-alt: #EEF2F6;
        --cca-ink: #102233;
        --cca-muted: #556779;
        --cca-subtle: #6E8091;
        --cca-rule: #D8E0E8;
        --cca-accent: #1E6FA8;
        --cca-accent-dark: #15517C;
        --cca-accent-soft: #E9F2F9;
        --cca-signal: #C43C35;
        --cca-signal-soft: #FCEEEB;
        --cca-amber: #B46B1B;
        --cca-amber-soft: #FDF4E7;
        --cca-ok: #1F7A5C;
        --cca-ok-soft: #EBF6F1;
    }

    html, body, [class*="css"] {
        font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        color: var(--cca-ink);
    }

    /* Main workspace spacing & calm top bar */
    header[data-testid="stHeader"] {
        background: rgba(246, 248, 250, 0.88);
        backdrop-filter: blur(8px);
        border-bottom: 1px solid rgba(216, 224, 232, 0.65);
    }
    .block-container {
        max-width: 1320px;
        padding-top: 2.2rem !important;
        padding-bottom: 3rem !important;
    }

    /* Sidebar shell */
    section[data-testid="stSidebar"] {
        background-color: var(--cca-surface);
        border-right: 1px solid var(--cca-rule);
    }
    section[data-testid="stSidebar"] > div:first-child {
        padding-top: 1.5rem;
    }
    section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"],
    section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] {
        border-radius: 6px;
        padding: 0.48rem 0.72rem;
        font-size: 0.9rem;
        font-weight: 500;
        color: var(--cca-muted);
        transition: background-color 0.15s ease, color 0.15s ease;
    }
    section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"]:hover {
        background-color: var(--cca-surface-alt);
        color: var(--cca-ink);
    }

    /* Headings */
    h1, h2, h3, h4 {
        font-family: 'Plus Jakarta Sans', 'IBM Plex Sans', sans-serif !important;
        color: var(--cca-ink) !important;
        letter-spacing: -0.02em;
    }
    code, pre {
        font-family: 'IBM Plex Mono', monospace !important;
    }

    /* Focus visibility */
    button:focus-visible, a:focus-visible, input:focus-visible, select:focus-visible {
        outline: 2px solid var(--cca-accent) !important;
        outline-offset: 2px !important;
    }

    /* Reduce motion preference */
    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after {
            animation-duration: 0.01ms !important;
            transition-duration: 0.01ms !important;
        }
    }

    /* Native tabs */
    button[data-baseweb="tab"] {
        font-family: 'IBM Plex Sans', sans-serif;
        font-size: 0.92rem;
        font-weight: 500;
        color: var(--cca-muted);
        padding: 0.65rem 0.25rem;
        margin-right: 1.4rem;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: var(--cca-accent);
        font-weight: 600;
    }

    /* Subtle divider */
    hr {
        border: none;
        border-top: 1px solid var(--cca-rule);
        margin: 1.8rem 0;
    }

    /* Primary buttons */
    button[kind="primary"] {
        background-color: var(--cca-accent) !important;
        border-color: var(--cca-accent) !important;
        color: #FFFFFF !important;
        border-radius: 6px !important;
        font-weight: 600 !important;
        padding: 0.55rem 1.2rem !important;
        box-shadow: none !important;
    }
    button[kind="primary"]:hover {
        background-color: var(--cca-accent-dark) !important;
        border-color: var(--cca-accent-dark) !important;
    }

    /* Native metrics (if used anywhere) */
    div[data-testid="stMetric"] {
        background: var(--cca-surface);
        border: 1px solid var(--cca-rule);
        border-top: 2px solid var(--cca-accent);
        border-radius: 6px;
        padding: 14px 16px;
        box-shadow: none;
    }
    div[data-testid="stMetric"] label {
        color: var(--cca-muted) !important;
        font-size: 0.8rem !important;
        font-weight: 500 !important;
        letter-spacing: 0;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: var(--cca-ink) !important;
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        font-variant-numeric: tabular-nums;
        font-weight: 700 !important;
        font-size: 1.6rem !important;
    }

    /* ---------------- Custom Scoped Components ---------------- */

    .cca-sidebar-brand {
        padding: 0.25rem 0.25rem 1rem 0.25rem;
        border-bottom: 1px solid var(--cca-rule);
        margin-bottom: 1rem;
    }
    .cca-sidebar-brand-mark {
        display: inline-flex;
        align-items: center;
        gap: 0.55rem;
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.02rem;
        font-weight: 700;
        color: var(--cca-ink);
        letter-spacing: -0.02em;
    }
    .cca-star {
        display: inline-block;
        width: 10px;
        height: 10px;
        border-radius: 2px;
        background: var(--cca-signal);
        transform: rotate(45deg);
        flex-shrink: 0;
    }
    .cca-sidebar-sub {
        margin-top: 0.25rem;
        font-size: 0.79rem;
        color: var(--cca-subtle);
        line-height: 1.4;
    }
    .cca-sidebar-meta {
        margin-top: 1.5rem;
        padding-top: 1rem;
        border-top: 1px solid var(--cca-rule);
        font-size: 0.79rem;
        color: var(--cca-muted);
        line-height: 1.6;
    }
    .cca-sidebar-meta strong {
        color: var(--cca-ink);
        font-weight: 600;
    }
    .cca-sidebar-meta-row {
        display: flex;
        justify-content: space-between;
        padding: 0.14rem 0;
        font-variant-numeric: tabular-nums;
    }

    /* Page header */
    .cca-page-header {
        margin-bottom: 1.6rem;
        padding-bottom: 1.15rem;
        border-bottom: 1px solid var(--cca-rule);
    }
    .cca-page-title {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: clamp(1.65rem, 2.5vw, 2.15rem);
        font-weight: 700;
        color: var(--cca-ink);
        letter-spacing: -0.028em;
        line-height: 1.18;
        margin: 0 0 0.5rem 0;
    }
    .cca-page-lead {
        font-size: 0.98rem;
        color: var(--cca-muted);
        line-height: 1.55;
        max-width: 72ch;
        margin: 0;
    }
    .cca-meta-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-top: 0.9rem;
    }
    .cca-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.38rem;
        padding: 0.24rem 0.62rem;
        font-size: 0.78rem;
        font-weight: 500;
        color: var(--cca-ink);
        background: var(--cca-surface);
        border: 1px solid var(--cca-rule);
        border-radius: 999px;
    }
    .cca-pill-dot {
        width: 6px;
        height: 6px;
        border-radius: 50%;
        background: var(--cca-accent);
    }
    .cca-pill-dot.signal { background: var(--cca-signal); }
    .cca-pill-dot.ok { background: var(--cca-ok); }

    /* Open top-ruled KPI strip (flat, editorial, tabular numerals) */
    .cca-kpi-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
        gap: 1.15rem;
        margin: 0 0 1.8rem 0;
    }
    .cca-kpi {
        padding: 0.9rem 0.2rem 0.75rem 0;
        border-top: 2px solid var(--cca-accent);
        border-bottom: 1px solid var(--cca-rule);
    }
    .cca-kpi.signal { border-top-color: var(--cca-signal); }
    .cca-kpi.ok { border-top-color: var(--cca-ok); }
    .cca-kpi-label {
        font-size: 0.81rem;
        font-weight: 500;
        color: var(--cca-muted);
        margin-bottom: 0.3rem;
    }
    .cca-kpi-value {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.65rem;
        font-weight: 700;
        color: var(--cca-ink);
        letter-spacing: -0.025em;
        line-height: 1.15;
        font-variant-numeric: tabular-nums;
    }
    .cca-kpi-note {
        font-size: 0.79rem;
        color: var(--cca-subtle);
        margin-top: 0.28rem;
    }

    /* Section heading */
    .cca-section-head {
        margin: 0.4rem 0 0.85rem 0;
    }
    .cca-section-title {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.18rem;
        font-weight: 600;
        color: var(--cca-ink);
        letter-spacing: -0.015em;
        margin: 0 0 0.2rem 0;
    }
    .cca-section-desc {
        font-size: 0.88rem;
        color: var(--cca-muted);
        max-width: 72ch;
        margin: 0;
        line-height: 1.5;
    }

    /* Clean white panel container */
    .cca-panel {
        background: var(--cca-surface);
        border: 1px solid var(--cca-rule);
        border-radius: 8px;
        padding: 1.15rem 1.25rem;
        height: 100%;
    }
    .cca-panel-title {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 0.96rem;
        font-weight: 600;
        color: var(--cca-ink);
        margin: 0 0 0.45rem 0;
    }
    .cca-panel p, .cca-panel li {
        font-size: 0.89rem;
        color: var(--cca-muted);
        line-height: 1.55;
    }
    .cca-panel ul {
        margin: 0.4rem 0 0 0;
        padding-left: 1.1rem;
    }
    .cca-panel li {
        margin-bottom: 0.35rem;
    }
    .cca-panel strong {
        color: var(--cca-ink);
        font-weight: 600;
    }

    /* Left-accent callout */
    .cca-callout {
        background: var(--cca-accent-soft);
        border-left: 3px solid var(--cca-accent);
        border-radius: 0 6px 6px 0;
        padding: 0.85rem 1rem;
        font-size: 0.89rem;
        color: var(--cca-ink);
        line-height: 1.5;
        margin: 0.65rem 0;
    }
    .cca-callout.signal {
        background: var(--cca-signal-soft);
        border-left-color: var(--cca-signal);
    }
    .cca-callout.amber {
        background: var(--cca-amber-soft);
        border-left-color: var(--cca-amber);
    }
    .cca-callout.ok {
        background: var(--cca-ok-soft);
        border-left-color: var(--cca-ok);
    }
    .cca-callout-title {
        font-weight: 600;
        margin-bottom: 0.2rem;
        color: var(--cca-ink);
    }

    /* Pipeline horizontal strip (genuine sequence: stage 1 -> 5) */
    .cca-pipeline {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
        gap: 0.65rem;
        margin: 0.9rem 0 1.35rem 0;
    }
    .cca-stage {
        background: var(--cca-surface);
        border: 1px solid var(--cca-rule);
        border-top: 2px solid var(--cca-rule);
        border-radius: 6px;
        padding: 0.85rem 0.95rem;
    }
    .cca-stage.accent {
        border-top-color: var(--cca-accent);
    }
    .cca-stage-num {
        font-size: 0.74rem;
        font-weight: 600;
        color: var(--cca-accent);
        margin-bottom: 0.28rem;
        font-variant-numeric: tabular-nums;
    }
    .cca-stage-name {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 0.92rem;
        font-weight: 600;
        color: var(--cca-ink);
        margin-bottom: 0.22rem;
    }
    .cca-stage-desc {
        font-size: 0.8rem;
        color: var(--cca-muted);
        line-height: 1.42;
    }

    /* Module directory link tile */
    .cca-module {
        padding: 0.95rem 0.25rem 0.65rem 0;
        border-top: 1px solid var(--cca-rule);
    }
    .cca-module-title {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 0.98rem;
        font-weight: 600;
        color: var(--cca-ink);
        margin: 0 0 0.28rem 0;
    }
    .cca-module-desc {
        font-size: 0.86rem;
        color: var(--cca-muted);
        line-height: 1.48;
        margin: 0 0 0.55rem 0;
        min-height: 2.6rem;
    }

    /* Predictor probability bars */
    .cca-prob-row {
        margin-bottom: 0.85rem;
    }
    .cca-prob-head {
        display: flex;
        justify-content: space-between;
        font-size: 0.88rem;
        margin-bottom: 0.28rem;
        font-variant-numeric: tabular-nums;
    }
    .cca-prob-name {
        font-weight: 600;
        color: var(--cca-ink);
    }
    .cca-prob-val {
        color: var(--cca-muted);
        font-weight: 500;
    }
    .cca-prob-track {
        width: 100%;
        height: 8px;
        background: var(--cca-surface-alt);
        border-radius: 999px;
        overflow: hidden;
    }
    .cca-prob-fill {
        height: 100%;
        border-radius: 999px;
        background: var(--cca-accent);
    }
    .cca-prob-fill.primary {
        background: var(--cca-accent);
    }
    .cca-prob-fill.secondary {
        background: #6BA6CE;
    }
    .cca-prob-fill.tertiary {
        background: #A8CCE4;
    }

    /* Risk status card */
    .cca-risk-box {
        background: var(--cca-surface);
        border: 1px solid var(--cca-rule);
        border-top: 3px solid var(--cca-ok);
        border-radius: 8px;
        padding: 1.15rem 1.25rem;
        margin-bottom: 0.9rem;
    }
    .cca-risk-box.high { border-top-color: var(--cca-signal); }
    .cca-risk-box.moderate { border-top-color: var(--cca-amber); }
    .cca-risk-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.42rem;
        font-size: 0.8rem;
        font-weight: 600;
        padding: 0.22rem 0.62rem;
        border-radius: 999px;
        margin-bottom: 0.55rem;
    }
    .cca-risk-badge.high { background: var(--cca-signal-soft); color: var(--cca-signal); }
    .cca-risk-badge.moderate { background: var(--cca-amber-soft); color: var(--cca-amber); }
    .cca-risk-badge.low { background: var(--cca-ok-soft); color: var(--cca-ok); }
    .cca-risk-pred {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.45rem;
        font-weight: 700;
        color: var(--cca-ink);
        letter-spacing: -0.02em;
        margin: 0.1rem 0 0.25rem 0;
    }
    .cca-risk-sub {
        font-size: 0.88rem;
        color: var(--cca-muted);
        line-height: 1.5;
        margin: 0;
    }

    /* Figure wrapper caption */
    .cca-footer {
        margin-top: 2.5rem;
        padding-top: 1rem;
        border-top: 1px solid var(--cca-rule);
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        gap: 0.5rem;
        font-size: 0.8rem;
        color: var(--cca-subtle);
    }
    </style>
    """
    compact_css = "\n".join(line.strip() for line in css.splitlines() if line.strip())
    st.markdown(compact_css, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Reusable HTML Component Helpers
# ---------------------------------------------------------------------------

def render_html(markup):
    """Render raw HTML directly without Markdown parsing (prevents indented-code escaping)."""
    compact = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.html(compact)


def render_sidebar_brand():
    with st.sidebar:
        render_html("""
        <div class="cca-sidebar-brand">
            <div class="cca-sidebar-brand-mark">
                <span class="cca-star"></span>
                <span>Chicago Crime Analytics</span>
            </div>
            <div class="cca-sidebar-sub">
                Municipal crime patterns and Spark ML classification
            </div>
        </div>
        """)


def render_sidebar_nav():
    render_sidebar_brand()
    st.sidebar.page_link("app.py", label="Overview", icon=":material/dashboard:")
    st.sidebar.page_link("pages/1_📊_Big_Data_Architecture.py", label="Big Data architecture", icon=":material/hub:")
    st.sidebar.page_link("pages/2_📈_Temporal_&_Spatial_Analytics.py", label="Temporal & spatial", icon=":material/query_stats:")
    st.sidebar.page_link("pages/3_🤖_Machine_Learning_Performance.py", label="ML performance", icon=":material/analytics:")
    st.sidebar.page_link("pages/4_🎯_Interactive_Crime_Prediction.py", label="Crime predictor", icon=":material/radar:")
    render_sidebar_footer()


def render_sidebar_footer():
    with st.sidebar:
        render_html("""
        <div class="cca-sidebar-meta">
            <div style="font-size:0.75rem; color:#6E8091;">
                City of Chicago Data Portal
            </div>
        </div>
        """)


def render_page_header(title, lead):
    render_html(f"""
    <div class="cca-page-header">
        <h1 class="cca-page-title">{title}</h1>
        <p class="cca-page-lead">{lead}</p>
    </div>
    """)


def render_kpi_strip(items):
    """items: list of dicts with keys label, value, note, optional tone ('accent'|'signal'|'ok')."""
    cards = []
    for item in items:
        tone = item.get("tone", "")
        cls = f"cca-kpi {tone}".strip()
        cards.append(
            f'<div class="{cls}">'
            f'<div class="cca-kpi-label">{item["label"]}</div>'
            f'<div class="cca-kpi-value">{item["value"]}</div>'
            f'<div class="cca-kpi-note">{item.get("note", "")}</div>'
            f'</div>'
        )
    render_html(f'<div class="cca-kpi-grid">{"".join(cards)}</div>')


def render_section_head(title, desc=None):
    desc_html = f'<p class="cca-section-desc">{desc}</p>' if desc else ""
    render_html(f"""
    <div class="cca-section-head">
        <h2 class="cca-section-title">{title}</h2>
        {desc_html}
    </div>
    """)


def render_callout(body, title=None, tone=""):
    title_html = f'<div class="cca-callout-title">{title}</div>' if title else ""
    cls = f"cca-callout {tone}".strip()
    render_html(f'<div class="{cls}">{title_html}{body}</div>')


def render_footer():
    render_html("""
    <div class="cca-footer">
        <span>Chicago Crime Analysis &amp; Predictive Modeling</span>
        <span>Apache Spark, Spark SQL, Spark MLlib, Plotly, Streamlit</span>
    </div>
    """)
