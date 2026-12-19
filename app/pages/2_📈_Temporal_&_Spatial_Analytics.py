import os
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils import (
    PALETTE,
    PLOTLY_SEQUENTIAL_BLUE,
    PLOTLY_SEQUENTIAL_CRIMSON,
    apply_custom_css,
    load_hourly_trends,
    load_monthly_crimes,
    load_top_communities,
    load_top_crimes,
    load_weekday_crimes,
    render_callout,
    render_html,
    render_kpi_strip,
    render_page_header,
    render_section_head,
    render_sidebar_nav,
    style_plotly_fig,
)

st.set_page_config(
    page_title="Temporal & Spatial Analytics | Chicago Crime Analytics",
    page_icon=":material/query_stats:",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_custom_css()
render_sidebar_nav()

render_page_header(
    title="Temporal and spatial analytics",
    lead=(
        "Diurnal cycles, seasonal surges, neighborhood disparities, "
        "and enforcement rate gaps across 7.84 million records."
    ),
)

render_kpi_strip([
    {"label": "Peak daily window", "value": "12:00–22:00", "note": "450k+ incidents per hour", "tone": "signal"},
    {"label": "Highest-volume day", "value": "Friday", "note": "1.17M cumulative reports"},
    {"label": "Highest-volume area", "value": "Austin (#25)", "note": "451,277 total incidents", "tone": "signal"},
    {"label": "Top arrest rate", "value": "98.1%", "note": "Narcotics offenses", "tone": "ok"},
])

tab_hourly, tab_calendar, tab_spatial, tab_arrest = st.tabs([
    "Hourly cycles",
    "Monthly & weekly",
    "Community hotspots",
    "Arrest rates",
])

# ----------------- TAB 1: HOURLY DYNAMICS -----------------
with tab_hourly:
    df_hourly = load_hourly_trends()
    col_h1, col_h2 = st.columns([1.65, 1.0], gap="large")

    with col_h1:
        hourly_view = st.radio(
            "Breakdown view",
            ["Total volume", "Street vs. residence", "Domestic vs. non-domestic"],
            horizontal=True,
        )

        if hourly_view == "Total volume":
            fig = px.area(
                df_hourly,
                x="hour",
                y="total_crimes",
                markers=True,
                labels={"hour": "Hour of day (0–23)", "total_crimes": "Reported crimes"},
            )
            fig.update_traces(
                line=dict(color=PALETTE["accent"], width=2.5),
                fillcolor="rgba(30, 111, 168, 0.12)",
                marker=dict(size=5),
                hovertemplate="Hour %{x}:00<br>Incidents: %{y:,}<extra></extra>",
            )
            fig.add_vrect(
                x0=12, x1=22,
                fillcolor=PALETTE["signal"],
                opacity=0.07,
                line_width=0,
                annotation_text="Peak window (12–22h)",
                annotation_position="top left",
                annotation_font=dict(size=11, color=PALETTE["signal"]),
            )
            style_plotly_fig(fig, title="Overall 24-hour crime distribution", height=380)
            fig.update_xaxes(dtick=2)
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

        elif hourly_view == "Street vs. residence":
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df_hourly["hour"], y=df_hourly["street_crimes"],
                mode="lines+markers", name="Street",
                line=dict(color=PALETTE["signal"], width=2.5),
                hovertemplate="Street · %{x}:00 — %{y:,}<extra></extra>",
            ))
            fig.add_trace(go.Scatter(
                x=df_hourly["hour"], y=df_hourly["residence_crimes"],
                mode="lines+markers", name="Residence",
                line=dict(color=PALETTE["accent"], width=2.5),
                hovertemplate="Residence · %{x}:00 — %{y:,}<extra></extra>",
            ))
            style_plotly_fig(fig, title="Street vs. residence incidents by hour", height=380, show_legend=True)
            fig.update_xaxes(title="Hour of day (0–23)", dtick=2)
            fig.update_yaxes(title="Reported crimes")
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

        else:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df_hourly["hour"], y=df_hourly["non_domestic_crimes"],
                mode="lines+markers", name="Non-domestic",
                line=dict(color=PALETTE["accent"], width=2.5),
                hovertemplate="Non-domestic · %{x}:00 — %{y:,}<extra></extra>",
            ))
            fig.add_trace(go.Scatter(
                x=df_hourly["hour"], y=df_hourly["domestic_crimes"],
                mode="lines+markers", name="Domestic",
                line=dict(color=PALETTE["signal"], width=2.5),
                hovertemplate="Domestic · %{x}:00 — %{y:,}<extra></extra>",
            ))
            style_plotly_fig(fig, title="Domestic vs. non-domestic incidents by hour", height=380, show_legend=True)
            fig.update_xaxes(title="Hour of day (0–23)", dtick=2)
            fig.update_yaxes(title="Reported crimes")
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    with col_h2:
        render_html("""
        <div class="cca-panel">
            <div class="cca-panel-title">Key diurnal findings</div>
            <ul>
                <li><strong>Peak window:</strong> Activity climbs sharply after midday and remains elevated between 12:00 PM and 10:00 PM.</li>
                <li><strong>Street inversion:</strong> Outdoor incidents dominate late afternoon and evening hours alongside commuter and nightlife movement.</li>
                <li><strong>Domestic persistence:</strong> Domestic reports stay comparatively flat late at night (21:00–02:00) after overall street volume drops.</li>
            </ul>
        </div>
        """)

        st.markdown("")
        with st.expander("View original PySpark matplotlib artifact"):
            spark_fig = os.path.join("outputs", "figures", "hourly_crime_count.png")
            if os.path.exists(spark_fig):
                st.image(spark_fig, caption="PySpark 7.84M-record hourly aggregation", width="stretch")

# ----------------- TAB 2: CALENDAR TRENDS -----------------
with tab_calendar:
    c1, c2 = st.columns(2, gap="large")

    with c1:
        df_month = load_monthly_crimes()
        fig_month = px.bar(
            df_month,
            x="month_name",
            y="count",
            color="count",
            color_continuous_scale=PLOTLY_SEQUENTIAL_BLUE,
            labels={"month_name": "", "count": "Reported crimes"},
        )
        fig_month.update_traces(
            marker_line_width=0,
            hovertemplate="<b>%{x}</b><br>Incidents: %{y:,}<extra></extra>",
        )
        fig_month.add_vrect(
            x0=3.5, x1=7.5,
            fillcolor=PALETTE["amber"],
            opacity=0.09,
            line_width=0,
            annotation_text="Summer peak (May–Aug)",
            annotation_position="top left",
            annotation_font=dict(size=11, color=PALETTE["amber"]),
        )
        style_plotly_fig(fig_month, title="Monthly crime volume", height=360)
        fig_month.update_xaxes(showgrid=False)
        st.plotly_chart(fig_month, width="stretch", config={"displayModeBar": False})
        st.caption("May through August consistently exceed 700,000 cumulative reports per month.")

    with c2:
        df_week = load_weekday_crimes()
        bar_colors = [
            PALETTE["signal"] if d == "Friday" else PALETTE["accent"]
            for d in df_week["day_name"]
        ]
        fig_week = go.Figure(go.Bar(
            x=df_week["day_name"],
            y=df_week["count"],
            marker_color=bar_colors,
            hovertemplate="<b>%{x}</b><br>Incidents: %{y:,}<extra></extra>",
        ))
        style_plotly_fig(fig_week, title="Day-of-week distribution", height=360)
        fig_week.update_xaxes(showgrid=False)
        fig_week.update_yaxes(title="Reported crimes")
        st.plotly_chart(fig_week, width="stretch", config={"displayModeBar": False})
        st.caption("Friday records the highest weekly total (1.17M incidents), highlighted in crimson.")

    st.markdown("---")
    render_section_head("Day-of-month reporting anomaly")
    render_callout(
        "During PySpark date-parsing analysis, reports cluster sharply on the <strong>1st (310,768 records)</strong> "
        "and <strong>15th (265,642 records)</strong> of the month—roughly 20% above the daily baseline (~256k). "
        "When exact incident dates are unknown or delayed, administrative intake systems commonly default records to "
        "monthly or bi-weekly boundaries.",
        title="Administrative intake spike on day 1 and day 15",
        tone="amber",
    )

# ----------------- TAB 3: SPATIAL DYNAMICS -----------------
with tab_spatial:
    df_ca = load_top_communities()
    c1, c2 = st.columns([1.45, 1.0], gap="large")

    with c1:
        fig_ca = px.bar(
            df_ca,
            x="count",
            y="area_name",
            orientation="h",
            color="count",
            color_continuous_scale=PLOTLY_SEQUENTIAL_CRIMSON,
            labels={"count": "Total reported crimes", "area_name": ""},
        )
        fig_ca.update_traces(
            marker_line_width=0,
            hovertemplate="<b>%{y}</b><br>Incidents: %{x:,}<extra></extra>",
        )
        style_plotly_fig(fig_ca, title="Top 10 community areas by incident volume", height=400)
        fig_ca.update_layout(yaxis=dict(autorange="reversed", showgrid=False, title=""))
        st.plotly_chart(fig_ca, width="stretch", config={"displayModeBar": False})

    with c2:
        st.markdown("#### Ranked hotspot areas")
        st.dataframe(
            df_ca.rename(columns={
                "community_area": "Area #",
                "area_name": "Neighborhood",
                "count": "Total crimes",
            }),
            width="stretch",
            hide_index=True,
            height=355,
        )

    with st.expander("View original PySpark community breakdown artifact"):
        spark_ca_fig = os.path.join("outputs", "figures", "community_areas_crime_breakdown.png")
        if os.path.exists(spark_ca_fig):
            st.image(spark_ca_fig, caption="Multi-category breakdown across top Chicago neighborhoods", width="stretch")

# ----------------- TAB 4: ARREST & ENFORCEMENT -----------------
with tab_arrest:
    c1, c2 = st.columns([1.45, 1.0], gap="large")

    with c1:
        spark_arrest_fig = os.path.join("outputs", "figures", "arrests_over_years.png")
        if os.path.exists(spark_arrest_fig):
            st.image(spark_arrest_fig, caption="Annual arrested vs. non-arrested incidents (PySpark artifact)", width="stretch")
        else:
            st.info("Arrest trend figure is unavailable.")

    with c2:
        render_html("""
        <div class="cca-panel">
            <div class="cca-panel-title">Enforcement observations</div>
            <ul>
                <li><strong>Long-term decline:</strong> Annual reported incidents fell from ~480k/year in the early 2000s to under 270k/year in recent years.</li>
                <li><strong>Aggregate arrest rate:</strong> Overall arrests consistently fall between 22% and 29% across all combined categories.</li>
                <li><strong>Proactive vs. reactive gap:</strong> Direct-observation offenses (narcotics 98.1%, weapons 81.4%) show far higher arrest rates than reported property crimes (theft and burglary under 12%).</li>
            </ul>
        </div>
        """)

    st.markdown("")
    df_types = load_top_crimes().copy()
    df_types["arrest_rate_pct"] = (df_types["arrest_rate"] * 100).round(1)
    df_types = df_types.sort_values("arrest_rate_pct", ascending=False)

    bar_colors = [
        PALETTE["ok"] if r >= 60 else (PALETTE["accent"] if r >= 20 else PALETTE["muted"])
        for r in df_types["arrest_rate_pct"]
    ]
    fig_ar = go.Figure(go.Bar(
        x=df_types["primary_type"],
        y=df_types["arrest_rate_pct"],
        marker_color=bar_colors,
        hovertemplate="<b>%{x}</b><br>Arrest rate: %{y:.1f}%<extra></extra>",
    ))
    style_plotly_fig(fig_ar, title="Arrest rate by primary offense category (%)", height=360)
    fig_ar.update_xaxes(showgrid=False, tickangle=-25)
    fig_ar.update_yaxes(title="Arrest rate (%)", range=[0, 105])
    st.plotly_chart(fig_ar, width="stretch", config={"displayModeBar": False})
