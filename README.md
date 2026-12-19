# Chicago Crime Analysis & Predictive Modeling with Apache Spark

A Big Data Analytics and Machine Learning system for analyzing, visualizing, and predicting crime patterns using **Apache Spark (PySpark)**, **Spark SQL**, **Spark MLlib**, **Plotly**, and **Streamlit**.

---

## 📌 Project Overview
- **Academic Subject**: Big Data Analytics (B.Tech CSE - AI & ML, Semester 7)
- **Dataset**: City of Chicago Police Department Crime Dataset (2001 to Present)
- **Scale**: ~7.84 Million records (~1.85 GB Distributed CSV)
- **Engine**: Apache Spark 4.2 / PySpark (Distributed In-Memory Computing)
- **Dashboard**: Multi-Page Interactive Streamlit Web Application

---

## 🏗️ Architecture & Modules

```
BD project/
├── Crimes_-_2001_to_Present.csv                    # Raw 1.85 GB Chicago Crime Dataset
├── requirements.txt                                # Pinned dependencies
├── app/                                            # Interactive Streamlit Web Application
│   ├── app.py                                      # Executive Landing Page & Chicago Crime Map
│   ├── utils.py                                    # Data loader caching & CSS theme
│   └── pages/
│       ├── 1_📊_Big_Data_Architecture.py           # 22-Column Schema & Spark SQL Simulator
│       ├── 2_📈_Temporal_&_Spatial_Analytics.py    # Hourly, Seasonal & 77 Community Hotspots
│       ├── 3_🤖_Machine_Learning_Performance.py    # Spark ML Multinomial Logistic Regression
│       └── 4_🎯_Interactive_Crime_Prediction.py    # Real-Time Inference & Risk Assessment Tool
├── data/
│   └── processed/                                  # Pre-aggregated tables & geocoded parquet data
├── models/
│   └── crime_predictor.pkl                         # Trained Random Forest / Spark ML pipeline
├── outputs/
│   └── figures/                                    # 10 PySpark-generated analytical plots
└── src/
    └── export_artifacts.py                         # ETL and artifact preparation pipeline
```

---

## 🚀 How to Run the Dashboard

1. **Activate your Python environment** and install requirements (if needed):
   ```powershell
   pip install -r requirements.txt
   ```

2. **Launch the Streamlit Web Application**:
   ```powershell
   streamlit run app/app.py
   ```

3. Open your browser at:
   ```
   http://localhost:8501
   ```

---

## 📊 Key Findings from Big Data Processing

1. **Peak Criminal Hours**: Crimes surge between **12:00 PM and 10:00 PM**. Street crimes peak in the evening, while domestic crimes spike late at night (21:00 to 02:00).
2. **Summer Surges**: May through August witness the highest incident volumes (>700,000 incidents per month).
3. **Friday Surge**: Friday records the highest crime volume across days of the week (1.17M records).
4. **Community Hotspots**: Community Area #25 (**Austin**) records over **451,277 incidents**, nearly double any other neighborhood in Chicago.
5. **Spark ML Classification**: The Multinomial Logistic Regression model achieved **56.31% overall accuracy** across 34 classes, with **THEFT** achieving **99.5% recall** and **NARCOTICS** achieving **98.4% recall**.

