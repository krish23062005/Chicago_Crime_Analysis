import numpy as np
import pandas as pd
import streamlit as st

from utils import (
    apply_custom_css,
    load_community_dict,
    load_crime_model,
    render_callout,
    render_html,
    render_page_header,
    render_section_head,
    render_sidebar_nav,
)

st.set_page_config(
    page_title="Crime Predictor | Chicago Crime Analytics",
    page_icon=":material/radar:",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_custom_css()
render_sidebar_nav()

render_page_header(
    title="Interactive crime predictor",
    lead=(
        "Simulate neighborhood, setting, time of day, and incident flags "
        "to estimate offense classifications and contextual risk."
    ),
)

community_dict = load_community_dict()
sorted_communities = sorted(community_dict.items(), key=lambda x: x[1])
community_names = [f"{name} (Area #{code})" for code, name in sorted_communities]
austin_index = next((i for i, label in enumerate(community_names) if "Area #25" in label), 0)

left_col, right_col = st.columns([1.05, 1.15], gap="large")

with left_col:
    render_section_head("Incident parameters", "Adjust the scenario below and run inference.")

    with st.container(border=True):
        location_options = [
            "STREET", "RESIDENCE", "APARTMENT", "SIDEWALK",
            "SMALL RETAIL STORE", "PARKING LOT/GARAGE(NON.RESID.)",
            "ALLEY", "RESTAURANT", "DEPARTMENT STORE", "OTHER",
        ]
        selected_location = st.selectbox("Location setting", location_options, index=0)
        selected_comm_str = st.selectbox("Community area", community_names, index=austin_index)
        selected_comm_code = selected_comm_str.split("Area #")[1].replace(")", "").strip()

        t_col1, t_col2 = st.columns(2)
        with t_col1:
            day_val = st.selectbox(
                "Day of week",
                ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
                index=4,
            )
        with t_col2:
            month_names = [
                "January", "February", "March", "April", "May", "June",
                "July", "August", "September", "October", "November", "December",
            ]
            selected_month_name = st.selectbox("Month", month_names, index=6)
            month_val = month_names.index(selected_month_name) + 1

        hour_val = st.slider("Hour of day (0–23)", min_value=0, max_value=23, value=20, format="%d:00")

        f_col1, f_col2 = st.columns(2)
        with f_col1:
            arrest_str = st.radio("Immediate arrest made", ["No", "Yes"], horizontal=True)
        with f_col2:
            domestic_str = st.radio("Domestic incident", ["No", "Yes"], horizontal=True)

        st.markdown("")
        predict_btn = st.button("Run prediction", type="primary", width="stretch")

with right_col:
    render_section_head("Prediction result", "Model output and situational advisory appear here.")

    if not predict_btn:
        render_html("""
        <div class="cca-panel" style="padding: 2.2rem 1.5rem; text-align: left;">
            <div class="cca-panel-title">Ready to classify</div>
            <p style="margin:0;">
                Configure a location, neighborhood, timestamp, and incident flags on the left,
                then select <strong>Run prediction</strong> to view the top three offense probabilities
                and risk level.
            </p>
        </div>
        """)
    else:
        clf = load_crime_model()
        if clf is None:
            render_callout(
                "Model artifact not found at <code>models/crime_predictor.pkl</code>. "
                "Restore or re-export the model using <code>src/export_artifacts.py</code>.",
                title="Model unavailable",
                tone="signal",
            )
        else:
            input_df = pd.DataFrame([{
                "Location Description": selected_location,
                "Arrest": "True" if arrest_str == "Yes" else "False",
                "Domestic": "True" if domestic_str == "Yes" else "False",
                "Community Area": str(selected_comm_code),
                "Hour": int(hour_val),
                "Month": int(month_val),
                "DayOfWeek": day_val,
            }])

            probs = clf.predict_proba(input_df)[0]
            classes = clf.classes_
            top_indices = np.argsort(probs)[::-1][:3]
            top_classes = [(str(classes[i]), float(probs[i])) for i in top_indices]
            primary_pred, primary_prob = top_classes[0]

            violent_types = ["BATTERY", "ASSAULT", "ROBBERY", "HOMICIDE", "WEAPONS VIOLATION"]
            is_violent = any(t in primary_pred for t in violent_types)
            is_night = hour_val >= 21 or hour_val <= 4

            if is_violent and is_night:
                risk_cls, risk_label = "high", "High risk profile"
                risk_desc = "Elevated likelihood of a personal-safety offense during late-night hours."
            elif is_violent or is_night or primary_pred in ["THEFT", "MOTOR VEHICLE THEFT"]:
                risk_cls, risk_label = "moderate", "Moderate risk profile"
                risk_desc = "Elevated likelihood of opportunistic property crime or escalated street activity."
            else:
                risk_cls, risk_label = "low", "Low risk profile"
                risk_desc = "Baseline historical risk with lower correlation to violent offense categories."

            render_html(f"""
            <div class="cca-risk-box {risk_cls}">
                <span class="cca-risk-badge {risk_cls}">{risk_label}</span>
                <div class="cca-risk-pred">{primary_pred}</div>
                <p class="cca-risk-sub">
                    <strong>Confidence: {primary_prob * 100:.1f}%.</strong> {risk_desc}
                </p>
            </div>
            """)

            # Top 3 probability bars
            bar_tiers = ["primary", "secondary", "tertiary"]
            bars_html = []
            for idx, (c_name, c_prob) in enumerate(top_classes):
                pct = max(1, min(100, c_prob * 100))
                tier = bar_tiers[idx] if idx < len(bar_tiers) else "tertiary"
                bars_html.append(f"""
                <div class="cca-prob-row">
                    <div class="cca-prob-head">
                        <span class="cca-prob-name">{c_name}</span>
                        <span class="cca-prob-val">{c_prob * 100:.1f}%</span>
                    </div>
                    <div class="cca-prob-track">
                        <div class="cca-prob-fill {tier}" style="width: {pct:.1f}%;"></div>
                    </div>
                </div>
                """)

            render_html(f"""
            <div class="cca-panel">
                <div class="cca-panel-title" style="margin-bottom:0.8rem;">Top three predicted offenses</div>
                {"".join(bars_html)}
            </div>
            """)

            # Contextual advisories
            if domestic_str == "Yes":
                render_callout(
                    "Domestic disputes reported in residential settings correlate strongly with battery classifications.",
                    title="Domestic flag noted",
                    tone="amber",
                )
            if selected_location == "STREET" and is_night:
                render_callout(
                    "Late-night street environments show elevated historical rates of vehicle theft, robbery, and narcotics activity.",
                    title="Nighttime street context",
                    tone="signal",
                )
            if arrest_str == "Yes":
                render_callout(
                    "Immediate arrests strongly shift predictions toward proactive enforcement offenses such as narcotics or weapons violations.",
                    title="Enforcement flag noted",
                    tone="ok",
                )

            with st.expander("Inspect raw input features"):
                st.json(input_df.to_dict(orient="records")[0])
