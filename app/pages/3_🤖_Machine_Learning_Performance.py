import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os

from utils import load_evaluation_metrics, apply_custom_css

st.set_page_config(
    page_title="Machine Learning Performance | PySpark MLlib",
    page_icon="🤖",
    layout="wide"
)

apply_custom_css()

st.title("🤖 Apache Spark MLlib Classification Performance")
st.markdown("""
*Comprehensive evaluation of the **Multinomial Logistic Regression** model trained on Apache Spark 
across **34 distinct crime classes** utilizing 13 situational, spatial, and temporal features.*
""")

st.markdown("---")

# KPI Summary
m1, m2, m3, m4 = st.columns(4)
with m1:
    st.metric(label="Overall Accuracy", value="56.31%", delta="Multiclass (34 Classes)")
with m2:
    st.metric(label="Train / Test Split", value="60% / 40%", delta="Distributed Split")
with m3:
    st.metric(label="Feature Dimensionality", value="13 Predictors", delta="Indexed & Assembled")
with m4:
    st.metric(label="Convergence Iterations", value="11 Iterations", delta="Loss: 2.42 → 1.38")

st.markdown("---")

tab_metrics, tab_convergence, tab_pipeline = st.tabs([
    "📊 Class-by-Class Metrics Table",
    "📉 Objective Convergence & Loss",
    "⚙️ Spark ML Pipeline Architecture"
])

# ----------------- TAB 1: METRICS TABLE -----------------
with tab_metrics:
    st.subheader("📊 Primary Type Classification Evaluation")
    df_metrics = load_evaluation_metrics()

    col_t1, col_t2 = st.columns([3, 2])

    with col_t1:
        st.markdown("#### Detailed Performance by Crime Offense Category:")
        
        # Format percentages for display
        display_df = df_metrics.copy()
        display_df["precision_pct"] = (display_df["precision_rate"] * 100).round(2).astype(str) + "%"
        display_df["recall_pct"] = (display_df["recall_rate"] * 100).round(2).astype(str) + "%"
        display_df["f1_pct"] = (display_df["f_measure"] * 100).round(2).astype(str) + "%"
        display_df["fpr_pct"] = (display_df["false_positive_rate"] * 100).round(2).astype(str) + "%"

        st.dataframe(
            display_df[["primary_type", "precision_pct", "recall_pct", "f1_pct", "fpr_pct"]].rename(columns={
                "primary_type": "Primary Offense",
                "precision_pct": "Precision",
                "recall_pct": "Recall (TPR)",
                "f1_pct": "F1-Score",
                "fpr_pct": "False Positive Rate"
            }),
            use_container_width=True,
            hide_index=True,
            height=400
        )

    with col_t2:
        st.markdown("#### 🎯 Top Class Detection Rates (F1-Score):")
        top_f1 = df_metrics.head(8)
        fig_bar = px.bar(
            top_f1,
            x="f_measure",
            y="primary_type",
            orientation="h",
            color="f_measure",
            color_continuous_scale="Blues",
            labels={"f_measure": "F1-Score (0 to 1)", "primary_type": "Crime Category"},
            title="Top Performing Crime Categories"
        )
        fig_bar.update_layout(yaxis=dict(autorange="reversed"), margin=dict(l=0, r=20, t=30, b=20), height=380)
        st.plotly_chart(fig_bar, use_container_width=True)

    st.markdown("---")
    st.subheader("💡 Key Data Science & ML Findings:")
    col_k1, col_k2 = st.columns(2)
    with col_k1:
        st.success("🌟 High-Performing Categories")
        st.markdown("""
        - **THEFT (99.5% Recall, 84.6% Precision, 0.914 F1)**:
          The model demonstrates outstanding predictive fidelity for theft due to high sample volume and sharp location correlates (stores, sidewalks).
        - **NARCOTICS (98.4% Recall, 57.4% Precision, 0.725 F1)**:
          Almost every narcotics incident is accompanied by `arrest=true`, giving the model a distinct deterministic signal.
        - **CRIMINAL DAMAGE (79.5% Recall, 61.1% Precision, 0.691 F1)**:
          Strong spatial signatures in beats and street settings.
        """)
    with col_k2:
        st.warning("⚠️ Imbalance Impact on Infrequent Crimes")
        st.markdown("""
        - **Rare Crimes (Arson, Homicide, Stalking, Kidnapping)**:
          Achieve 0% recall in the standard multinomial model because they constitute <0.5% of total records. The objective function minimizes loss by defaulting borderline probabilities to frequent classes.
        - **Recommendation for Production**:
          Implement PySpark class-weighting or SMOTE / stratified re-sampling on the minority classes.
        """)

# ----------------- TAB 2: CONVERGENCE -----------------
with tab_convergence:
    st.subheader("📉 Optimization Convergence (Spark ML LogisticRegression)")

    col_c1, col_c2 = st.columns([3, 2])

    with col_c1:
        # Exact objective history from PySpark notebook output
        objective_history = [
            2.4223555079783234, 2.130389766329316, 1.8528705149280391, 
            1.7061177666508178, 1.6291619722534445, 1.5563852809256, 
            1.4994411834797499, 1.453474684643692, 1.4376842482323837, 
            1.4057701330478098, 1.3810164154776012
        ]
        df_obj = pd.DataFrame({"Iteration": list(range(len(objective_history))), "Objective Loss": objective_history})

        fig_obj = px.line(
            df_obj,
            x="Iteration",
            y="Objective Loss",
            markers=True,
            title="L-BFGS Loss Reduction Across 11 Iterations",
            labels={"Iteration": "Solver Iteration (0-10)", "Objective Loss": "Multinomial Loss"}
        )
        fig_obj.update_traces(line_color="#ec4899", line_width=3)
        st.plotly_chart(fig_obj, use_container_width=True)

    with col_c2:
        st.markdown("""
        #### 🔍 Solver Dynamics:
        - **Algorithm**: Limited-memory BFGS (L-BFGS) optimizer in Spark ML.
        - **Objective Loss**: Dropped sharply from **2.4223** in iteration 0 to **1.3810** by iteration 10.
        - **Multinomial Shape**: Coefficient matrix of shape `34 x 13` (34 target crime classes against 13 assembled feature predictors).
        """)

        spark_conv_fig = os.path.join("outputs", "figures", "model_objective_convergence.png")
        if os.path.exists(spark_conv_fig):
            st.image(spark_conv_fig, caption="Matplotlib convergence plot generated by PySpark", use_container_width=True)

# ----------------- TAB 3: PIPELINE -----------------
with tab_pipeline:
    st.subheader("⚙️ PySpark ML Feature Engineering & Modeling Pipeline")

    st.code("""
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.classification import LogisticRegression

# 1. Feature selection: 13 spatial, temporal, and situational attributes
selected_features = [
    'location_description', 'arrest', 'domestic', 'beat', 'district',
    'ward', 'community_area', 'fbi_code', 'hour', 'week_day',
    'year_month', 'month_day', 'date_number'
]

# 2. String-indexing categorical variables
for feat in selected_features:
    indexer = StringIndexer(inputCol=feat, outputCol=f"{feat}_indexed", handleInvalid="keep")
    df = indexer.fit(df).transform(df)

# 3. String-indexing multi-class target variable
label_indexer = StringIndexer(inputCol="primary_type", outputCol="primary_type_indexed", handleInvalid="keep")
df = label_indexer.fit(df).transform(df)

# 4. Assembling feature vector
assembler = VectorAssembler(inputCols=[f"{f}_indexed" for f in selected_features], outputCol="features")
vectorized_df = assembler.transform(df)

# 5. Distributed Train/Test Split (60% Train, 40% Test)
train_df, test_df = vectorized_df.randomSplit([0.6, 0.4], seed=42)

# 6. Multinomial Logistic Regression Training
lr = LogisticRegression(
    labelCol="primary_type_indexed",
    featuresCol="features",
    maxIter=10,
    family="multinomial"
)
model = lr.fit(train_df)
    """, language="python")

