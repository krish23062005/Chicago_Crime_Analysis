import streamlit as st
import plotly.express as px

from utils import (
    PALETTE,
    PLOTLY_SEQUENTIAL_BLUE,
    apply_custom_css,
    load_map_sample,
    load_top_crimes,
    render_html,
    render_kpi_strip,
    render_page_header,
    render_section_head,
    render_sidebar_nav,
    style_plotly_fig,
)

st.set_page_config(
    page_title="Chicago Crime Analytics",
    page_icon=":material/location_city:",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_custom_css()
render_sidebar_nav()

render_page_header(
    title="Chicago Crime Analytics",
    lead=(
        "20+ years of reported incidents across 77 Chicago community areas, "
        "processed with Apache Spark, Spark SQL, and Spark MLlib."
    ),
)

render_kpi_strip([
    {"label": "Records processed", "value": "7,842,937", "note": "Full historical ingestion"},
    {"label": "Raw dataset size", "value": "1.85 GB", "note": "Distributed CSV input"},
    {"label": "Time span", "value": "2001–Present", "note": "20+ years of reporting"},
    {"label": "Community areas", "value": "77", "note": "Official Chicago areas"},
    {"label": "ML accuracy", "value": "56.31%", "note": "34-class Spark MLlib", "tone": "signal"},
])

col_map, col_stats = st.columns([1.55, 1.0], gap="large")

with col_map:
    render_section_head(
        "Geospatial incident distribution",
        "Street-level sample of geolocated reports across Chicago neighborhoods.",
    )
    df_map = load_map_sample()

    if not df_map.empty:
        crime_types = ["All offenses"] + sorted(df_map["Primary Type"].dropna().unique().tolist())
        f_col1, f_col2 = st.columns([2.2, 1.0])
        with f_col1:
            selected_type = st.selectbox("Filter by offense category", crime_types)
        with f_col2:
            years = sorted(df_map["Year"].dropna().unique().tolist())
            year_filter = st.selectbox("Year", ["All years"] + [str(int(y)) for y in years])

        filtered_map = df_map.dropna(subset=["Latitude", "Longitude"]).copy()
        if selected_type != "All offenses":
            filtered_map = filtered_map[filtered_map["Primary Type"] == selected_type]
        if year_filter != "All years":
            filtered_map = filtered_map[filtered_map["Year"] == int(year_filter)]

        if not filtered_map.empty:
            fig_map = px.scatter_map(
                filtered_map,
                lat="Latitude",
                lon="Longitude",
                hover_name="Primary Type",
                hover_data={"Location Description": True, "Year": True, "Latitude": False, "Longitude": False},
                color_discrete_sequence=[PALETTE["signal"] if selected_type != "All offenses" else PALETTE["accent"]],
                zoom=9.6,
                center=dict(lat=41.84, lon=-87.68),
                opacity=0.62,
            )
            fig_map.update_traces(marker=dict(size=6))
            fig_map.update_layout(
                map_style="carto-positron",
                margin=dict(l=0, r=0, t=0, b=0),
                height=420,
                hoverlabel=dict(
                    bgcolor=PALETTE["ink"],
                    bordercolor=PALETTE["ink"],
                    font=dict(family="IBM Plex Sans, sans-serif", size=12, color="#FFFFFF"),
                ),
            )
            st.plotly_chart(fig_map, width="stretch", config={"displayModeBar": True, "scrollZoom": True})
            st.caption(
                f"Showing {len(filtered_map):,} geolocated incidents"
                + (f" matching {selected_type}" if selected_type != "All offenses" else "")
                + (f" in {year_filter}" if year_filter != "All years" else "")
                + "."
            )
        else:
            st.info("No geolocated incidents match the selected filters. Choose another offense category or year.")
    else:
        st.info("Geospatial sample file (data/processed/crime_map_sample.parquet) is unavailable.")

with col_stats:
    render_section_head(
        "Most frequent offense types",
        "Cumulative share across the 7.84M-record aggregation.",
    )
    df_top_crimes = load_top_crimes().head(8).copy()
    df_top_crimes["label_count"] = df_top_crimes["count"].apply(
        lambda x: f"{x/1e6:.2f}M" if x >= 1e6 else f"{x/1e3:.0f}k"
    )

    fig_bar = px.bar(
        df_top_crimes,
        x="count",
        y="primary_type",
        orientation="h",
        text="label_count",
        color="count",
        color_continuous_scale=PLOTLY_SEQUENTIAL_BLUE,
        labels={"count": "Reported incidents", "primary_type": ""},
    )
    fig_bar.update_traces(
        textposition="outside",
        cliponaxis=False,
        marker_line_width=0,
        hovertemplate="<b>%{y}</b><br>Incidents: %{x:,}<extra></extra>",
    )
    style_plotly_fig(fig_bar, height=420, margin=dict(l=4, r=42, t=12, b=36))
    fig_bar.update_layout(
        yaxis=dict(autorange="reversed", showgrid=False, title=""),
        xaxis=dict(showgrid=True, tickformat="~s"),
    )
    st.plotly_chart(fig_bar, width="stretch", config={"displayModeBar": False})
    st.caption("Theft and battery account for nearly 40% of all historical reports.")

st.markdown("---")

render_section_head(
    "Processing pipeline",
    "Flow from raw municipal CSV storage through PySpark transformations to model inference.",
)

render_html("""
<div class="cca-pipeline">
    <div class="cca-stage accent">
        <div class="cca-stage-num">Stage 1</div>
        <div class="cca-stage-name">Raw ingestion</div>
        <div class="cca-stage-desc">1.85 GB CSV loaded with explicit Spark DataFrame schema enforcement.</div>
    </div>
    <div class="cca-stage">
        <div class="cca-stage-num">Stage 2</div>
        <div class="cca-stage-name">Cleaning &amp; joins</div>
        <div class="cca-stage-desc">Timestamp parsing, null filtering, and 77 community area lookups.</div>
    </div>
    <div class="cca-stage">
        <div class="cca-stage-num">Stage 3</div>
        <div class="cca-stage-name">Feature assembly</div>
        <div class="cca-stage-desc">StringIndexer and VectorAssembler over 13 situational predictors.</div>
    </div>
    <div class="cca-stage">
        <div class="cca-stage-num">Stage 4</div>
        <div class="cca-stage-name">SQL &amp; MLlib</div>
        <div class="cca-stage-desc">Distributed aggregations plus multinomial logistic regression (60/40 split).</div>
    </div>
    <div class="cca-stage accent">
        <div class="cca-stage-num">Stage 5</div>
        <div class="cca-stage-name">Interactive delivery</div>
        <div class="cca-stage-desc">Pre-aggregated Parquet/CSV artifacts served via Streamlit and Plotly.</div>
    </div>
</div>
""")
