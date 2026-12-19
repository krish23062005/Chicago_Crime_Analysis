import os
import json
import pandas as pd
import streamlit as st

@st.cache_data
def load_top_crimes():
    path = os.path.join("data", "processed", "top_crime_types.csv")
    return pd.read_csv(path)

@st.cache_data
def load_monthly_crimes():
    path = os.path.join("data", "processed", "monthly_crimes.csv")
    return pd.read_csv(path)

@st.cache_data
def load_weekday_crimes():
    path = os.path.join("data", "processed", "weekday_crimes.csv")
    return pd.read_csv(path)

@st.cache_data
def load_top_communities():
    path = os.path.join("data", "processed", "top_community_areas.csv")
    return pd.read_csv(path)

@st.cache_data
def load_hourly_trends():
    path = os.path.join("data", "processed", "hourly_crime_trends.csv")
    return pd.read_csv(path)

@st.cache_data
def load_evaluation_metrics():
    path = os.path.join("data", "processed", "model_evaluation_metrics.csv")
    return pd.read_csv(path)

@st.cache_data
def load_community_dict():
    path = os.path.join("data", "processed", "community_areas.json")
    with open(path, "r") as f:
        return json.load(f)

@st.cache_data
def load_map_sample():
    path = os.path.join("data", "processed", "crime_map_sample.parquet")
    if os.path.exists(path):
        return pd.read_parquet(path)
    return pd.DataFrame()

def apply_custom_css():
    st.markdown("""
    <style>
    /* Metric Card Styling */
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #334155;
        padding: 16px 20px;
        border-radius: 12px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.2);
    }
    div[data-testid="stMetric"] label {
        color: #94a3b8 !important;
        font-size: 0.85rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #38bdf8 !important;
        font-weight: 700 !important;
        font-size: 1.8rem !important;
    }
    /* Headers & Subtext */
    h1, h2, h3 {
        font-family: 'Inter', sans-serif;
    }
    .badge-pyspark {
        display: inline-block;
        padding: 4px 10px;
        font-size: 12px;
        font-weight: 600;
        border-radius: 6px;
        background-color: rgba(226, 92, 40, 0.15);
        color: #fb923c;
        border: 1px solid rgba(226, 92, 40, 0.4);
        margin-right: 6px;
    }
    .badge-bigdata {
        display: inline-block;
        padding: 4px 10px;
        font-size: 12px;
        font-weight: 600;
        border-radius: 6px;
        background-color: rgba(56, 189, 248, 0.15);
        color: #38bdf8;
        border: 1px solid rgba(56, 189, 248, 0.4);
        margin-right: 6px;
    }
    .badge-academic {
        display: inline-block;
        padding: 4px 10px;
        font-size: 12px;
        font-weight: 600;
        border-radius: 6px;
        background-color: rgba(168, 85, 247, 0.15);
        color: #c084fc;
        border: 1px solid rgba(168, 85, 247, 0.4);
    }
    </style>
    """, unsafe_allow_html=True)

