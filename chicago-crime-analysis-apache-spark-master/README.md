# Chicago Crime Dataset Analysis & Predictive Modeling with Apache Spark

A big data analytics and machine learning pipeline for analyzing, visualizing, and predicting crime patterns using **Apache Spark (PySpark)**, **Pandas**, **Matplotlib**, and **Seaborn**.

---

## 📌 Project Overview

This project analyzes the official **Chicago Police Department Crime Dataset (2001 to Present)** consisting of over **7.8 million crime records** (~1.85 GB). 

It demonstrates distributed big data processing, temporal and spatial pattern discovery, and multiclass classification to predict crime types based on situational attributes:

1. **Distributed Data Processing**: High-throughput querying, cleaning, and schema mapping using Apache Spark DataFrames and Spark SQL.
2. **Exploratory Data Analysis (EDA)**: Visualizing crime distributions across hours, days of the week, months, and years.
3. **Spatial & Location Dynamics**: Analyzing crime frequency across Chicago's 77 official community areas and comparing incidents occurring at home (residences) vs. on the street.
4. **Domestic Incident Modeling**: Studying domestic vs. non-domestic incident trends and diurnal cycles.
5. **Machine Learning Classification**: Training a Multinomial Logistic Regression classifier with Spark ML to predict primary crime types using indexed spatial, temporal, and categorical features.

---

## 📁 Repository Structure

```
BD project/
├── Crimes_-_2001_to_Present.csv                    # Dataset (~1.85 GB, 7.8M+ rows)
└── chicago-crime-analysis-apache-spark-master/
    ├── README.md                                   # Project documentation
    └── spark-ml/
        └── chicago-crime-data-on-spark.ipynb       # Fully verified Jupyter notebook
```

---

## 📊 Dataset Details

* **Source**: [City of Chicago Data Portal](https://data.cityofchicago.org/Public-Safety/Crimes-2001-to-Present/ijzp-q8t2)
* **Size**: ~1.85 GB
* **Record Count**: 7,842,937 records
* **Key Columns**:
  * `ID`, `Case Number`, `Date`: Incident identifiers and timestamp.
  * `Primary Type`, `Description`, `IUCR`: Crime classification codes.
  * `Location Description`: Physical setting (e.g., Street, Residence, Sidewalk).
  * `Arrest`, `Domestic`: Boolean indicators for arrest status and domestic violence.
  * `Beat`, `District`, `Ward`, `Community Area`: Spatial and administrative boundaries.
  * `Latitude`, `Longitude`, `Coordinates`: Geographic coordinates.

---

## ⚙️ Prerequisites & Environment Setup

### 1. Requirements
* **Python**: 3.9 to 3.13
* **Java**: Java 11, 17, 21, or 24 (JDK/JRE installed and available on `PATH`)
* **Core Libraries**:
  ```bash
  pip install pyspark pandas numpy matplotlib seaborn jupyter notebook
  ```

---

## 🚀 How to Run the Project

You can run the notebook directly in **Jupyter Notebook**, **JupyterLab**, or **VS Code**:

1. Open your terminal or PowerShell and launch Jupyter:
   ```powershell
   jupyter notebook "spark-ml/chicago-crime-data-on-spark.ipynb"
   ```
   *(Or open `chicago-crime-data-on-spark.ipynb` directly in VS Code)*

2. Click **"Run All"** or step through the cells sequentially.

> **Note**: The notebook includes automated dataset path detection (`../../Crimes_-_2001_to_Present.csv`) and automatically sets `PYSPARK_PYTHON` to your active Python interpreter so no manual path configuration is required.

---

## 🔍 Key Findings & Pipeline Stages

1. **Volume by Crime Category**:
   * The top recorded crime categories are **THEFT**, **BATTERY**, **CRIMINAL DAMAGE**, **NARCOTICS**, and **ASSAULT**.
2. **Arrest Rate Dynamics**:
   * Year-over-year records show that while overall crime volume has declined from peak historical levels, the ratio of arrests to non-arrests varies substantially depending on crime category.
3. **Diurnal Crime Peaks**:
   * Total crimes peak between **12:00 PM and 10:00 PM**, while domestic incidents show sustained frequency in late evening hours.
4. **Street vs. Residence Incidents**:
   * Street crimes surge during late afternoon and evening, whereas residential crimes maintain a steady rate throughout daytime and peak during morning/early afternoon.
5. **Community Area Hotspots**:
   * The 77 Chicago community area codes are joined with official area names. Community Area 25 (**Austin**), Area 8 (**Near North Side**), and Area 43 (**South Shore**) show the highest incident volumes.
6. **Predictive Modeling**:
   * Features (`location_description`, `arrest`, `domestic`, `beat`, `district`, `ward`, `community_area`, `fbi_code`, `hour`, `week_day`, `year_month`, `month_day`, `date_number`) are encoded via `StringIndexer` and `VectorAssembler`.
   * The multinomial logistic regression classifier achieves high precision and recall on major categories like **THEFT** (~84% precision, ~98% recall) and **NARCOTICS** (~61% precision, ~97% recall).

---

## 🛠️ Summary of Compatibility & Bug Fixes

The notebook has been fully updated and tested for modern PySpark, Python 3.13, and Matplotlib 3.10:

* **Windows Python Worker Socket Timeout**: Injected `sys.executable` into `PYSPARK_PYTHON` and `PYSPARK_DRIVER_PYTHON` to prevent Windows from routing worker calls to Microsoft Store alias stubs.
* **Filter Function Collision**: Fixed conflict where `from pyspark.sql.functions import *` shadowed Python's built-in `filter()` function.
* **Undefined Variable (`location_hour`)**: Fixed missing DataFrame definition before Cell 71.
* **Boolean Attribute Errors**: Replaced `rec.arrest.find(...)` with safe column filtering to avoid `AttributeError` on boolean types.
* **Spark ML Boolean Incompatibility**: Added automatic boolean-to-string casting for `StringIndexer` inputs.
* **Matplotlib 3.10 Grid Parameter Deprecations**: Updated `grid(b=True)` and `grid(which='b')` to modern `grid(True, which='both')`.
* **Community Area Join Safety**: Resolved numeric type mismatches between string/integer community area codes.
* **Dynamic Metric Evaluation**: Updated classification evaluation from hardcoded class bounds (`range(34)`) to `range(fittedModel.numClasses)`.