import streamlit as st
import pandas as pd
import plotly.express as px
import os

from utils import (
    load_top_crimes,
    load_map_sample,
    load_top_communities,
    apply_custom_css
)

st.set_page_config(
    page_title="Chicago Crime Big Data Analytics | PySpark",
    page_icon="🚔",
    layout="wide",
    initial_sidebar_state="expanded"
)

apply_custom_css()

# Header Section
st.markdown("""
<div style="margin-bottom: 25px;">
    <span class="badge-pyspark">⚡ Apache Spark 4.2</span>
    <span class="badge-bigdata">💾 1.85 GB Big Data Pipeline</span>
    <span class="badge-academic">🎓 B.Tech CSE (AI & ML) - Semester 7</span>
</div>
""", unsafe_allow_html=True)

st.title("🚔 Chicago Crime Analysis & Predictive Modeling")
st.markdown("""
*An end-to-end distributed Big Data Analytics & Machine Learning system leveraging **Apache Spark (PySpark)**, 
**Spark SQL**, and **Spark MLlib** to analyze over **7.84 million crime incidents** across the City of Chicago.*
""")

st.markdown("---")

# KPI Summary Cards
kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
with kpi1:
    st.metric(label="Total Records Processed", value="7,842,937", delta="7.84M Rows")
with kpi2:
    st.metric(label="Dataset Disk Footprint", value="1.85 GB", delta="Distributed CSV")
with kpi3:
    st.metric(label="Historical Span", value="2001 – Present", delta="20+ Years Data")
with kpi4:
    st.metric(label="Community Areas", value="77 Zones", delta="City-Wide Coverage")
with kpi5:
    st.metric(label="Spark ML Model Accuracy", value="56.31%", delta="34 Multiclass")

st.markdown("---")

# Layout: 2 Columns (Geospatial Map + Top Crime Insights)
col_map, col_stats = st.columns([3, 2])

with col_map:
    st.subheader("📍 Geospatial Incident Mapping (Chicago Hotspots)")
    df_map = load_map_sample()
    
    if not df_map.empty:
        # Crime type filter
        crime_types = ["All Crimes"] + sorted(df_map["Primary Type"].unique().tolist())
        selected_type = st.selectbox("Filter map by Crime Category:", crime_types)
        
        filtered_map_df = df_map if selected_type == "All Crimes" else df_map[df_map["Primary Type"] == selected_type]
        
        st.map(
            filtered_map_df[["Latitude", "Longitude"]].dropna().rename(columns={"Latitude": "latitude", "Longitude": "longitude"}),
            zoom=10,
            use_container_width=True
        )
        st.caption(f"Displaying spatial clustering for **{len(filtered_map_df):,}** geolocated incidents across Chicago neighborhoods.")
    else:
        st.info("Geospatial sample data is loading...")

with col_stats:
    st.subheader("📊 Primary Crime Breakdown")
    df_top_crimes = load_top_crimes().head(7)
    
    fig = px.bar(
        df_top_crimes,
        x="count",
        y="primary_type",
        orientation="h",
        color="count",
        color_continuous_scale="Reds",
        labels={"count": "Incident Volume", "primary_type": "Offense Type"},
        title="Top Recorded Crime Categories"
    )
    fig.update_layout(
        showlegend=False,
        yaxis=dict(autorange="reversed"),
        margin=dict(l=0, r=20, t=40, b=20),
        height=380
    )
    st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# Big Data Architecture Flow
st.subheader("🏗️ Apache Spark Distributed Processing Architecture")

st.markdown("""
```mermaid
flowchart LR
    A["Raw Big Data (1.85 GB CSV)"] --> B["PySpark SparkSession"]
    B --> C["Data Cleansing & Schema Enforcement"]
    C --> D["Feature Engineering (StringIndexer / VectorAssembler)"]
    D --> E["Distributed Spark SQL Aggregations"]
    D --> F["Spark MLlib Multinomial Logistic Regression"]
    E --> G["Streamlit Interactive Web Dashboard"]
    F --> G
```
""")

col_arch1, col_arch2, col_arch3 = st.columns(3)
with col_arch1:
    st.markdown("""
    #### ⚡ Distributed Execution
    - High-throughput parallel ingestion using **Spark DataFrames**.
    - Lazy evaluation & Catalyst query optimizer compile transformations into directed acyclic graphs (DAGs).
    - Windows native worker management configured via `PYSPARK_PYTHON`.
    """)
with col_arch2:
    st.markdown("""
    #### 🔍 Analytical Ingestion
    - Temporal parsing of dates into Year, Month, Day, and Hour components.
    - Joining 77 numeric Community Area codes with official geographic ward and neighborhood registries.
    - Categorical level analysis and handling missing coordinate points.
    """)
with col_arch3:
    st.markdown("""
    #### 🎯 Predictive Modeling
    - 60% Train / 40% Test split across millions of records.
    - Multi-class classification using **Spark ML LogisticRegression**.
    - Feature vectorization over 13 situational predictors (location, beat, district, arrest, time).
    """)

st.markdown("---")

# Quick Navigation Guide
st.subheader("🧭 Explore Project Modules")
nav1, nav2, nav3, nav4 = st.columns(4)

with nav1:
    st.markdown("### 📊 Architecture")
    st.write("Examine the 22-column schema, distributed Spark DAG, and interactive Spark SQL queries.")
    st.page_link("pages/1_📊_Big_Data_Architecture.py", label="View Architecture →", icon="📊")

with nav2:
    st.markdown("### 📈 Analytics (EDA)")
    st.write("Explore diurnal patterns, street vs home crimes, seasonal trends, and 77 community area hotspots.")
    st.page_link("pages/2_📈_Temporal_&_Spatial_Analytics.py", label="Explore Analytics →", icon="📈")

with nav3:
    st.markdown("### 🤖 ML Performance")
    st.write("Inspect Spark MLlib convergence history, precision, recall, and F1-score across 34 crime classes.")
    st.page_link("pages/3_🤖_Machine_Learning_Performance.py", label="Model Evaluation →", icon="🤖")

with nav4:
    st.markdown("### 🎯 Live Predictor")
    st.write("Interactive simulation to predict primary crime types and risk severity from real-time inputs.")
    st.page_link("pages/4_🎯_Interactive_Crime_Prediction.py", label="Test Predictor →", icon="🎯")

st.markdown("---")
st.caption("College Big Data Analytics Project | B.Tech CSE (AI & ML) Semester 7 | Apache Spark, PySpark, Python, Streamlit")

