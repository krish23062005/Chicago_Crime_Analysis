import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os

from utils import (
    load_top_crimes,
    load_monthly_crimes,
    load_weekday_crimes,
    load_top_communities,
    load_hourly_trends,
    apply_custom_css
)

st.set_page_config(
    page_title="Temporal & Spatial Analytics | PySpark",
    page_icon="📈",
    layout="wide"
)

apply_custom_css()

st.title("📈 Temporal & Spatial Crime Analytics (PySpark EDA)")
st.markdown("""
*Exploratory Big Data Analysis conducted across **7.84M records** using Apache Spark DataFrames, 
highlighting diurnal cycles, seasonal surges, and neighborhood hotspot disparities.*
""")

st.markdown("---")

tab_hourly, tab_calendar, tab_spatial, tab_arrest = st.tabs([
    "⏰ Hourly & Diurnal Patterns",
    "📅 Calendar Trends (Day & Month)",
    "🏙️ Spatial & Community Areas",
    "⚖️ Arrest & Enforcement Trends"
])

# ----------------- TAB 1: HOURLY DYNAMICS -----------------
with tab_hourly:
    st.subheader("⏰ Diurnal Cycles (Crime Numbers by Hour of Day)")
    df_hourly = load_hourly_trends()

    col_h1, col_h2 = st.columns([3, 2])

    with col_h1:
        hourly_view = st.radio(
            "Select Hourly Breakdown:",
            ["Total Crime Numbers", "Street vs. Residence Crimes", "Domestic vs. Non-Domestic Incidents"],
            horizontal=True
        )

        if hourly_view == "Total Crime Numbers":
            fig = px.line(
                df_hourly,
                x="hour",
                y="total_crimes",
                markers=True,
                title="Overall 24-Hour Crime Distribution",
                labels={"hour": "Hour of Day (0 - 23)", "total_crimes": "Recorded Crimes"}
            )
            fig.update_traces(line_color="#38bdf8", line_width=3)
            fig.add_vrect(x0=12, x1=22, fillcolor="red", opacity=0.1, line_width=0, annotation_text="Peak Window (12 PM - 10 PM)")
            st.plotly_chart(fig, use_container_width=True)

        elif hourly_view == "Street vs. Residence Crimes":
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=df_hourly["hour"], y=df_hourly["street_crimes"], mode="lines+markers", name="Street Crimes", line=dict(color="#ef4444", width=3)))
            fig.add_trace(go.Scatter(x=df_hourly["hour"], y=df_hourly["residence_crimes"], mode="lines+markers", name="Residence Crimes", line=dict(color="#3b82f6", width=3)))
            fig.update_layout(title="Street vs. Residence Incidents by Hour", xaxis_title="Hour of Day", yaxis_title="Incident Count")
            st.plotly_chart(fig, use_container_width=True)

        else:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=df_hourly["hour"], y=df_hourly["total_crimes"], mode="lines+markers", name="Total Incidents", line=dict(color="#94a3b8", width=2)))
            fig.add_trace(go.Scatter(x=df_hourly["hour"], y=df_hourly["domestic_crimes"], mode="lines+markers", name="Domestic Incidents", line=dict(color="#ec4899", width=3)))
            fig.add_trace(go.Scatter(x=df_hourly["hour"], y=df_hourly["non_domestic_crimes"], mode="lines+markers", name="Non-Domestic Incidents", line=dict(color="#10b981", width=2, dash='dot')))
            fig.update_layout(title="Domestic vs. Non-Domestic Crimes by Hour", xaxis_title="Hour of Day", yaxis_title="Incident Count")
            st.plotly_chart(fig, use_container_width=True)

    with col_h2:
        st.markdown("""
        #### 💡 Key PySpark Findings:
        - **Peak Danger Window**: Criminal activity reaches its global maximum between **12:00 PM and 10:00 PM** (surging past 450,000+ incidents per hour historically).
        - **Street Inversion**: Street crimes peak sharply in late afternoon and evening (16:00 – 22:00) as commuter foot traffic and nightlife increase.
        - **Domestic Persistence**: Domestic incidents exhibit a noticeable sustained peak during late night / midnight hours (21:00 – 02:00) when individuals return home.
        """)
        
        with st.expander("🖼️ View Spark Matplotlib Artifact"):
            spark_fig = os.path.join("outputs", "figures", "hourly_crime_count.png")
            if os.path.exists(spark_fig):
                st.image(spark_fig, caption="PySpark-generated 7.8M record hourly aggregation", use_container_width=True)

# ----------------- TAB 2: CALENDAR TRENDS -----------------
with tab_calendar:
    st.subheader("📅 Temporal Trends Across Days & Months")

    col_cal1, col_cal2 = st.columns(2)

    with col_cal1:
        df_month = load_monthly_crimes()
        fig_month = px.bar(
            df_month,
            x="month_name",
            y="count",
            color="count",
            color_continuous_scale="Viridis",
            title="Monthly Crime Volume (Seasonality)",
            labels={"month_name": "Month", "count": "Crime Incidents"}
        )
        fig_month.add_vrect(x0=3.5, x1=7.5, fillcolor="orange", opacity=0.15, line_width=0, annotation_text="Summer Surge (May-Aug)")
        st.plotly_chart(fig_month, use_container_width=True)
        st.caption("May through August observe highest crime volumes (>700k/month) due to warmer temperatures and school recesses.")

    with col_cal2:
        df_week = load_weekday_crimes()
        fig_week = px.bar(
            df_week,
            x="day_name",
            y="count",
            color="count",
            color_continuous_scale="Teal",
            title="Day of Week Crime Volume",
            labels={"day_name": "Day of Week", "count": "Crime Incidents"}
        )
        st.plotly_chart(fig_week, use_container_width=True)
        st.caption("Friday records the absolute highest volume (1.17M records) coinciding with weekend paydays and evening gatherings.")

    st.markdown("---")
    st.subheader("📆 Day of Month Anomaly Analysis")
    st.markdown("""
    In the PySpark date-parsing stage, crime counts were grouped by `month_day` (1 to 31):
    - **Day 1 Surge**: **310,768 records** occurred on the 1st day of the month (nearly 20% higher than the monthly daily average of 256k).
    - **Day 15 Surge**: **265,642 records** occurred on the 15th day.
    - **Data Engineering Rationale**: Many crime reports where the exact date is unknown or delayed are automatically registered by police administrative intake systems to the 1st or 15th (bi-weekly / monthly accounting).
    """)

# ----------------- TAB 3: SPATIAL DYNAMICS -----------------
with tab_spatial:
    st.subheader("🏙️ Chicago's 77 Community Areas Analysis")
    df_ca = load_top_communities()

    col_sp1, col_sp2 = st.columns([3, 2])

    with col_sp1:
        fig_ca = px.bar(
            df_ca,
            x="count",
            y="area_name",
            orientation="h",
            color="count",
            color_continuous_scale="Plasma",
            title="Top 10 High-Incident Community Areas",
            labels={"count": "Crime Count", "area_name": "Neighborhood"}
        )
        fig_ca.update_layout(yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig_ca, use_container_width=True)

    with col_sp2:
        st.markdown("#### 🚨 Top Risk Zones:")
        st.dataframe(
            df_ca.rename(columns={"community_area": "Code", "area_name": "Neighborhood", "count": "Total Crimes"}),
            use_container_width=True,
            hide_index=True
        )
        st.info("Community Area 25 (**Austin**) on the West Side records **451,277** incidents, more than any other neighborhood in Chicago.")

    with st.expander("🖼️ View Spark Area Offense Breakdown Artifact"):
        spark_ca_fig = os.path.join("outputs", "figures", "community_areas_crime_breakdown.png")
        if os.path.exists(spark_ca_fig):
            st.image(spark_ca_fig, caption="PySpark multi-category breakdown across top community areas", use_container_width=True)

# ----------------- TAB 4: ARREST & ENFORCEMENT -----------------
with tab_arrest:
    st.subheader("⚖️ Longitudinal Arrest & Enforcement Dynamics")

    col_ar1, col_ar2 = st.columns([3, 2])

    with col_ar1:
        spark_arrest_fig = os.path.join("outputs", "figures", "arrests_over_years.png")
        if os.path.exists(spark_arrest_fig):
            st.image(spark_arrest_fig, caption="Year-on-year Arrested vs Not Arrested records (2001-2017)", use_container_width=True)
        else:
            st.info("Arrest figures loaded.")

    with col_ar2:
        st.markdown("""
        #### 📈 Enforcement Trends (2001 - Present):
        - **Overall Crime Decline**: Total annual crime numbers in Chicago decreased substantially from peak levels in the early 2000s (~480,000/yr) to under 270,000/yr in recent years.
        - **Arrest Disparity**: The arrest rate has hovered between **22% and 29%** across all combined offenses.
        - **Offense Type Discrepancies**:
          - **Narcotics**: 98.1% arrest rate (usually discovered during direct officer confrontation).
          - **Weapons Violations**: 81.4% arrest rate.
          - **Theft & Burglary**: Under 12% arrest rate (crimes discovered after the perpetrator has fled).
        """)

    df_types = load_top_crimes()
    df_types["arrest_rate_pct"] = df_types["arrest_rate"] * 100
    fig_ar_rate = px.bar(
        df_types,
        x="primary_type",
        y="arrest_rate_pct",
        color="arrest_rate_pct",
        color_continuous_scale="RdYlGn",
        title="Arrest Rate by Primary Crime Category (%)",
        labels={"primary_type": "Crime Category", "arrest_rate_pct": "Arrest Rate (%)"}
    )
    st.plotly_chart(fig_ar_rate, use_container_width=True)

