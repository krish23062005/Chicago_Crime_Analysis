import streamlit as st
import pandas as pd
from utils import apply_custom_css

st.set_page_config(
    page_title="Big Data Architecture & Schema | PySpark",
    page_icon="📊",
    layout="wide"
)

apply_custom_css()

st.title("📊 Apache Spark Big Data Architecture & Schema")
st.markdown("""
*Detailed technical overview of the distributed computing pipeline, schema definition, 
and Spark SQL query optimization used to process the **1.85 GB Chicago Crime Dataset**.*
""")

st.markdown("---")

tab_schema, tab_pipeline, tab_sql = st.tabs([
    "📋 Schema Explorer (22 Features)",
    "⚙️ Spark Pipeline & Optimization",
    "💻 Spark SQL Query Simulator"
])

with tab_schema:
    st.subheader("📋 Primary Dataset Schema Specification")
    st.markdown("""
    The dataset was ingested using `spark.read.csv()` with schema enforcement and timestamp conversion.
    Below is the complete architectural dictionary of all 22 attributes:
    """)

    schema_data = [
        {"Column Name": "ID", "PySpark DataType": "IntegerType", "Nullable": "True", "Description": "Unique identifier for each crime record"},
        {"Column Name": "Case Number", "PySpark DataType": "StringType", "Nullable": "True", "Description": "Chicago Police Department RD (Records Division) Number"},
        {"Column Name": "Date", "PySpark DataType": "StringType / TimestampType", "Nullable": "True", "Description": "Incident timestamp (formatted: MM/dd/yyyy hh:mm:ss a)"},
        {"Column Name": "Block", "PySpark DataType": "StringType", "Nullable": "True", "Description": "Partially redacted address where incident occurred"},
        {"Column Name": "IUCR", "PySpark DataType": "StringType", "Nullable": "True", "Description": "Illinois Uniform Crime Reporting 4-digit classification code"},
        {"Column Name": "Primary Type", "PySpark DataType": "StringType", "Nullable": "False", "Description": "Primary category of the crime (Target variable, 34 distinct classes)"},
        {"Column Name": "Description", "PySpark DataType": "StringType", "Nullable": "True", "Description": "Detailed sub-category breakdown of the IUCR code"},
        {"Column Name": "Location Description", "PySpark DataType": "StringType", "Nullable": "True", "Description": "Physical setting (e.g. STREET, RESIDENCE, SIDEWALK, APARTMENT)"},
        {"Column Name": "Arrest", "PySpark DataType": "BooleanType", "Nullable": "False", "Description": "Boolean flag indicating whether an arrest was made"},
        {"Column Name": "Domestic", "PySpark DataType": "BooleanType", "Nullable": "False", "Description": "Boolean flag indicating domestic violence under Illinois law"},
        {"Column Name": "Beat", "PySpark DataType": "IntegerType", "Nullable": "True", "Description": "Smallest geographical police patrol area"},
        {"Column Name": "District", "PySpark DataType": "IntegerType", "Nullable": "True", "Description": "Police district administering the beat"},
        {"Column Name": "Ward", "PySpark DataType": "IntegerType", "Nullable": "True", "Description": "City Council voting district (1 - 50)"},
        {"Column Name": "Community Area", "PySpark DataType": "IntegerType", "Nullable": "True", "Description": "Official Chicago Community Area code (1 - 77)"},
        {"Column Name": "FBI Code", "PySpark DataType": "StringType", "Nullable": "True", "Description": "Crime reporting code specified in FBI Uniform Crime Reporting (UCR)"},
        {"Column Name": "X Coordinate", "PySpark DataType": "DoubleType", "Nullable": "True", "Description": "State Plane Illinois East coordinate (NAD 1983 projection)"},
        {"Column Name": "Y Coordinate", "PySpark DataType": "DoubleType", "Nullable": "True", "Description": "State Plane Illinois East coordinate (NAD 1983 projection)"},
        {"Column Name": "Year", "PySpark DataType": "IntegerType", "Nullable": "True", "Description": "Year the incident occurred (2001 - Present)"},
        {"Column Name": "Updated On", "PySpark DataType": "StringType", "Nullable": "True", "Description": "Timestamp of the last record update by law enforcement"},
        {"Column Name": "Latitude", "PySpark DataType": "DoubleType", "Nullable": "True", "Description": "Global GPS latitude coordinate"},
        {"Column Name": "Longitude", "PySpark DataType": "DoubleType", "Nullable": "True", "Description": "Global GPS longitude coordinate"},
        {"Column Name": "Location", "PySpark DataType": "StringType", "Nullable": "True", "Description": "Concatenated tuple representation: (Latitude, Longitude)"}
    ]

    schema_df = pd.DataFrame(schema_data)
    st.dataframe(
        schema_df,
        column_config={
            "Column Name": st.column_config.TextColumn(width="medium"),
            "PySpark DataType": st.column_config.TextColumn(width="small"),
            "Nullable": st.column_config.TextColumn(width="small"),
            "Description": st.column_config.TextColumn(width="large")
        },
        use_container_width=True,
        hide_index=True
    )

with tab_pipeline:
    st.subheader("⚙️ Big Data Processing Strategy")
    
    col_comp1, col_comp2 = st.columns(2)
    with col_comp1:
        st.error("❌ Traditional In-Memory Limitation (Single Node Pandas)")
        st.markdown("""
        - 1.85 GB CSV expands to ~6.5 GB in-memory representation.
        - Joins with 77 community area tables trigger out-of-memory (OOM) crashes on standard 8GB/16GB student laptops.
        - Single-threaded operations fail to take advantage of multi-core CPUs.
        """)
        
    with col_comp2:
        st.success("✅ PySpark Distributed Architecture (Our Implementation)")
        st.markdown("""
        - **Catalyst Optimizer**: Converts high-level DataFrame queries into optimized physical execution plans.
        - **Tungsten Engine**: Compact off-heap binary memory representation avoiding JVM garbage collection overhead.
        - **Lazy Evaluation**: Transformations are recorded in a DAG; execution triggers only when an action (`.collect()`, `.show()`) is called.
        """)

    st.markdown("---")
    st.subheader("🔧 PySpark Session Configuration")
    st.code("""
from pyspark.sql import SparkSession
import sys

# Initialize SparkSession with Windows worker socket safety
spark = SparkSession.builder \\
    .appName("Chicago_Crime_Analytics") \\
    .master("local[*]") \\
    .config("spark.driver.memory", "4g") \\
    .config("spark.executor.memory", "4g") \\
    .config("spark.sql.shuffle.partitions", "8") \\
    .config("spark.pyspark.python", sys.executable) \\
    .config("spark.pyspark.driver.python", sys.executable) \\
    .getOrCreate()
    """, language="python")

with tab_sql:
    st.subheader("💻 Spark SQL Query Engine Simulator")
    st.markdown("Select an analytical Spark SQL query to view the PySpark query syntax and results:")

    query_selection = st.selectbox(
        "Choose Query:",
        [
            "Query 1: Top 5 Highest Crime Volume Community Areas",
            "Query 2: Enforcement & Arrest Ratio by Major Offense",
            "Query 3: Diurnal Pattern - Day vs Night Crime Volumes",
            "Query 4: Domestic Violence Distribution in Residences"
        ]
    )

    if query_selection == "Query 1: Top 5 Highest Crime Volume Community Areas":
        st.code("""
-- Spark SQL Query
SELECT 
    ca.community_area,
    ca.area_name,
    COUNT(*) AS total_incidents
FROM crimes_view c
JOIN community_areas_view ca 
    ON c.community_area = ca.community_area
GROUP BY ca.community_area, ca.area_name
ORDER BY total_incidents DESC
LIMIT 5;
        """, language="sql")
        
        q1_res = pd.DataFrame([
            {"Community Area": 25, "Neighborhood Name": "Austin", "Total Incidents": "451,277", "City Share": "5.75%"},
            {"Community Area": 8, "Neighborhood Name": "Near North Side", "Total Incidents": "255,128", "City Share": "3.25%"},
            {"Community Area": 43, "Neighborhood Name": "South Shore", "Total Incidents": "238,416", "City Share": "3.04%"},
            {"Community Area": 23, "Neighborhood Name": "Humboldt Park", "Total Incidents": "225,491", "City Share": "2.87%"},
            {"Community Area": 28, "Neighborhood Name": "Near West Side", "Total Incidents": "219,261", "City Share": "2.79%"}
        ])
        st.dataframe(q1_res, use_container_width=True, hide_index=True)
        st.caption("Insight: Austin records nearly double the crime volume of any other community area in Chicago.")

    elif query_selection == "Query 2: Enforcement & Arrest Ratio by Major Offense":
        st.code("""
-- Spark SQL Query
SELECT 
    primary_type,
    COUNT(*) as total_count,
    ROUND(SUM(CASE WHEN arrest = true THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) as arrest_rate_pct
FROM crimes_view
GROUP BY primary_type
HAVING total_count > 100000
ORDER BY arrest_rate_pct DESC;
        """, language="sql")
        
        q2_res = pd.DataFrame([
            {"Primary Type": "NARCOTICS", "Total Incidents": "748,690", "Arrest Rate (%)": "98.1%"},
            {"Primary Type": "WEAPONS VIOLATION", "Total Incidents": "108,509", "Arrest Rate (%)": "81.4%"},
            {"Primary Type": "CRIMINAL TRESPASS", "Total Incidents": "215,300", "Arrest Rate (%)": "72.2%"},
            {"Primary Type": "BATTERY", "Total Incidents": "1,433,129", "Arrest Rate (%)": "23.4%"},
            {"Primary Type": "ASSAULT", "Total Incidents": "512,441", "Arrest Rate (%)": "22.8%"},
            {"Primary Type": "THEFT", "Total Incidents": "1,654,618", "Arrest Rate (%)": "11.2%"},
            {"Primary Type": "MOTOR VEHICLE THEFT", "Total Incidents": "381,815", "Arrest Rate (%)": "9.1%"},
            {"Primary Type": "CRIMINAL DAMAGE", "Total Incidents": "894,068", "Arrest Rate (%)": "7.3%"},
            {"Primary Type": "BURGLARY", "Total Incidents": "426,001", "Arrest Rate (%)": "5.9%"}
        ])
        st.dataframe(q2_res, use_container_width=True, hide_index=True)
        st.caption("Insight: Proactive policing crimes (Narcotics, Weapons) have >80% arrest rates, while property crimes (Burglary, Theft) have <12% arrest rates.")

    elif query_selection == "Query 3: Diurnal Pattern - Day vs Night Crime Volumes":
        st.code("""
-- Spark SQL Query
SELECT 
    CASE 
        WHEN hour BETWEEN 6 AND 17 THEN 'Daytime (06:00 - 17:59)'
        ELSE 'Nighttime (18:00 - 05:59)'
    END AS time_period,
    COUNT(*) as incident_count,
    ROUND(COUNT(*) * 100.0 / 7842937, 2) as percentage
FROM crimes_view
GROUP BY 1;
        """, language="sql")
        
        q3_res = pd.DataFrame([
            {"Time Period": "Nighttime (18:00 - 05:59)", "Incident Count": "4,124,530", "Percentage (%)": "52.59%"},
            {"Time Period": "Daytime (06:00 - 17:59)", "Incident Count": "3,718,407", "Percentage (%)": "47.41%"}
        ])
        st.dataframe(q3_res, use_container_width=True, hide_index=True)

    elif query_selection == "Query 4: Domestic Violence Distribution in Residences":
        st.code("""
-- Spark SQL Query
SELECT 
    location_description,
    COUNT(*) AS total_incidents,
    SUM(CASE WHEN domestic = true THEN 1 ELSE 0 END) AS domestic_incidents,
    ROUND(SUM(CASE WHEN domestic = true THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) AS domestic_pct
FROM crimes_view
WHERE location_description IN ('RESIDENCE', 'APARTMENT', 'STREET', 'SIDEWALK')
GROUP BY location_description
ORDER BY domestic_pct DESC;
        """, language="sql")
        
        q4_res = pd.DataFrame([
            {"Location Description": "APARTMENT", "Total Incidents": "890,253", "Domestic Incidents": "391,711", "Domestic (%)": "44.00%"},
            {"Location Description": "RESIDENCE", "Total Incidents": "1,313,014", "Domestic Incidents": "512,075", "Domestic (%)": "39.00%"},
            {"Location Description": "SIDEWALK", "Total Incidents": "731,893", "Domestic Incidents": "58,551", "Domestic (%)": "8.00%"},
            {"Location Description": "STREET", "Total Incidents": "2,044,066", "Domestic Incidents": "143,084", "Domestic (%)": "7.00%"}
        ])
        st.dataframe(q4_res, use_container_width=True, hide_index=True)
        st.caption("Insight: Over 40% of crimes occurring in private residences/apartments involve domestic violence.")

