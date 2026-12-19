import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils import (
    PALETTE,
    PLOTLY_SEQUENTIAL_BLUE,
    apply_custom_css,
    load_evaluation_metrics,
    render_callout,
    render_html,
    render_kpi_strip,
    render_page_header,
    render_section_head,
    render_sidebar_nav,
    style_plotly_fig,
)

st.set_page_config(
    page_title="ML Performance | Chicago Crime Analytics",
    page_icon=":material/analytics:",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_custom_css()
render_sidebar_nav()

render_page_header(
    title="Machine learning performance",
    lead=(
        "Spark MLlib multinomial logistic regression evaluated across 34 offense classes "
        "and 13 indexed situational features (60/40 split)."
    ),
)

render_kpi_strip([
    {"label": "Overall accuracy", "value": "56.31%", "note": "Across 34 offense classes"},
    {"label": "Top class F1-score", "value": "0.914", "note": "Theft (99.5% recall)", "tone": "ok"},
    {"label": "Feature predictors", "value": "13", "note": "Indexed & assembled vector"},
    {"label": "Solver loss drop", "value": "2.42 to 1.38", "note": "L-BFGS convergence", "tone": "signal"},
])

tab_metrics, tab_convergence, tab_pipeline = st.tabs([
    "Class metrics",
    "Loss convergence",
    "MLlib pipeline",
])

# ----------------- TAB 1: METRICS TABLE -----------------
with tab_metrics:
    df_metrics = load_evaluation_metrics().copy()

    col_t1, col_t2 = st.columns([1.45, 1.0], gap="large")

    with col_t1:
        render_section_head("Per-class evaluation metrics", "Search offenses or inspect precision, recall, and F1 scores.")
        search_offense = st.text_input("Filter offense class", placeholder="e.g. THEFT, BATTERY, NARCOTICS")

        display_df = df_metrics[["primary_type", "precision_rate", "recall_rate", "f_measure", "false_positive_rate"]].copy()
        if search_offense.strip():
            display_df = display_df[display_df["primary_type"].str.contains(search_offense.strip(), case=False, na=False)]

        st.dataframe(
            display_df.rename(columns={
                "primary_type": "Offense class",
                "precision_rate": "Precision",
                "recall_rate": "Recall",
                "f_measure": "F1-score",
                "false_positive_rate": "False positive rate",
            }),
            column_config={
                "Offense class": st.column_config.TextColumn(width="medium"),
                "Precision": st.column_config.ProgressColumn(format="%.2f", min_value=0.0, max_value=1.0),
                "Recall": st.column_config.ProgressColumn(format="%.2f", min_value=0.0, max_value=1.0),
                "F1-score": st.column_config.ProgressColumn(format="%.2f", min_value=0.0, max_value=1.0),
                "False positive rate": st.column_config.NumberColumn(format="%.3f"),
            },
            width="stretch",
            hide_index=True,
            height=410,
        )

    with col_t2:
        render_section_head("Top 10 classes by F1-score")
        top_f1 = df_metrics.sort_values("f_measure", ascending=False).head(10)
        fig_bar = px.bar(
            top_f1,
            x="f_measure",
            y="primary_type",
            orientation="h",
            color="f_measure",
            color_continuous_scale=PLOTLY_SEQUENTIAL_BLUE,
            labels={"f_measure": "F1-score (0–1)", "primary_type": ""},
        )
        fig_bar.update_traces(
            marker_line_width=0,
            hovertemplate="<b>%{y}</b><br>F1-score: %{x:.3f}<extra></extra>",
        )
        style_plotly_fig(fig_bar, height=410, margin=dict(l=4, r=18, t=12, b=36))
        fig_bar.update_layout(
            yaxis=dict(autorange="reversed", showgrid=False, title=""),
            xaxis=dict(range=[0, 1.0]),
        )
        st.plotly_chart(fig_bar, width="stretch", config={"displayModeBar": False})

    st.markdown("---")
    k1, k2 = st.columns(2, gap="large")
    with k1:
        render_callout(
            "<ul>"
            "<li><strong>Theft (0.914 F1):</strong> 99.5% recall and 84.6% precision driven by large sample volume and distinct retail/sidewalk signals.</li>"
            "<li><strong>Narcotics (0.725 F1):</strong> 98.4% recall heavily anchored by the arrest outcome flag.</li>"
            "<li><strong>Criminal damage (0.691 F1):</strong> Reliable spatial grouping across patrol beats and residential settings.</li>"
            "</ul>",
            title="High-performing offense categories",
            tone="ok",
        )
    with k2:
        render_callout(
            "<ul>"
            "<li>Rare classes (arson, homicide, stalking, kidnapping) represent under 0.5% of records each and receive 0% recall without re-weighting.</li>"
            "<li>Unweighted multinomial cross-entropy favors high-frequency classes to reduce aggregate loss.</li>"
            "<li>Class-weighted training or stratified sampling is recommended for production deployment.</li>"
            "</ul>",
            title="Class imbalance limitation",
            tone="amber",
        )

# ----------------- TAB 2: CONVERGENCE -----------------
with tab_convergence:
    col_c1, col_c2 = st.columns([1.55, 1.0], gap="large")

    with col_c1:
        objective_history = [
            2.4223555079783234, 2.130389766329316, 1.8528705149280391,
            1.7061177666508178, 1.6291619722534445, 1.5563852809256,
            1.4994411834797499, 1.453474684643692, 1.4376842482323837,
            1.4057701330478098, 1.3810164154776012,
        ]
        df_obj = pd.DataFrame({
            "Iteration": list(range(len(objective_history))),
            "Objective loss": objective_history,
        })

        fig_obj = go.Figure(go.Scatter(
            x=df_obj["Iteration"],
            y=df_obj["Objective loss"],
            mode="lines+markers",
            line=dict(color=PALETTE["signal"], width=2.5),
            marker=dict(size=7, color=PALETTE["signal"]),
            hovertemplate="Iteration %{x}<br>Loss: %{y:.4f}<extra></extra>",
        ))
        fig_obj.add_annotation(
            x=0, y=objective_history[0], text="Start: 2.422",
            showarrow=True, arrowhead=2, ax=32, ay=-20,
            font=dict(size=11, color=PALETTE["ink"]),
        )
        fig_obj.add_annotation(
            x=10, y=objective_history[-1], text="Final: 1.381",
            showarrow=True, arrowhead=2, ax=-36, ay=-28,
            font=dict(size=11, color=PALETTE["ok"]),
        )
        style_plotly_fig(fig_obj, title="L-BFGS multinomial objective loss by iteration", height=380)
        fig_obj.update_xaxes(title="Solver iteration (0–10)", dtick=1)
        fig_obj.update_yaxes(title="Objective loss")
        st.plotly_chart(fig_obj, width="stretch", config={"displayModeBar": False})

    with col_c2:
        render_html("""
        <div class="cca-panel">
            <div class="cca-panel-title">Optimization summary</div>
            <ul>
                <li><strong>Optimizer:</strong> Limited-memory BFGS (L-BFGS) in Spark MLlib.</li>
                <li><strong>Loss reduction:</strong> 43% drop from 2.422 at iteration 0 to 1.381 at iteration 10.</li>
                <li><strong>Coefficient matrix:</strong> Shape <code>34 × 13</code> (target classes by assembled feature count).</li>
            </ul>
        </div>
        """)

# ----------------- TAB 3: PIPELINE -----------------
with tab_pipeline:
    render_section_head(
        "PySpark MLlib feature engineering and training",
        "Complete pipeline from raw DataFrame columns to fitted multinomial logistic regression model.",
    )
    st.code(
        """from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.classification import LogisticRegression

selected_features = [
    "location_description", "arrest", "domestic", "beat", "district",
    "ward", "community_area", "fbi_code", "hour", "week_day",
    "year_month", "month_day", "date_number"
]

for feat in selected_features:
    indexer = StringIndexer(inputCol=feat, outputCol=f"{feat}_indexed", handleInvalid="keep")
    df = indexer.fit(df).transform(df)

label_indexer = StringIndexer(
    inputCol="primary_type",
    outputCol="primary_type_indexed",
    handleInvalid="keep"
)
df = label_indexer.fit(df).transform(df)

assembler = VectorAssembler(
    inputCols=[f"{f}_indexed" for f in selected_features],
    outputCol="features"
)
vectorized_df = assembler.transform(df)

train_df, test_df = vectorized_df.randomSplit([0.6, 0.4], seed=42)

lr = LogisticRegression(
    labelCol="primary_type_indexed",
    featuresCol="features",
    maxIter=10,
    family="multinomial"
)
model = lr.fit(train_df)""",
        language="python",
    )
