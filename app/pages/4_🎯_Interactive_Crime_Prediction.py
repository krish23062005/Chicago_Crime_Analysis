import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib

from utils import load_community_dict, apply_custom_css

st.set_page_config(
    page_title="Interactive Crime Prediction | ML Inference",
    page_icon="🎯",
    layout="wide"
)

apply_custom_css()

st.title("🎯 Real-Time Crime Type & Incident Risk Predictor")
st.markdown("""
*Simulate incident conditions to generate real-time multi-class crime type classifications 
and risk assessments based on the trained predictive pipeline.*
""")

st.markdown("---")

community_dict = load_community_dict()
# Sort communities alphabetically by name
sorted_communities = sorted(community_dict.items(), key=lambda x: x[1])

# Input Form
with st.container():
    st.subheader("🛠️ Incident Situational Parameters")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        location_options = [
            "STREET", "RESIDENCE", "APARTMENT", "SIDEWALK", 
            "SMALL RETAIL STORE", "PARKING LOT/GARAGE(NON.RESID.)", 
            "ALLEY", "RESTAURANT", "DEPARTMENT STORE", "OTHER"
        ]
        selected_location = st.selectbox("Location Setting:", location_options, index=0)
        
        community_names = [f"{name} (Area #{code})" for code, name in sorted_communities]
        selected_comm_str = st.selectbox("Community Area / Neighborhood:", community_names, index=2)  # Austin is often index 2 or near
        selected_comm_code = selected_comm_str.split("Area #")[1].replace(")", "").strip()

    with col2:
        hour_val = st.slider("Time of Incident (Hour of Day 0-23):", min_value=0, max_value=23, value=20)
        day_val = st.selectbox("Day of the Week:", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"], index=4)
        month_names = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
        selected_month_name = st.selectbox("Month of Year:", month_names, index=6)
        month_val = month_names.index(selected_month_name) + 1

    with col3:
        arrest_str = st.radio("Was an immediate arrest made?", ["No", "Yes"], horizontal=True)
        domestic_str = st.radio("Is this a domestic dispute?", ["No", "Yes"], horizontal=True)
        
        arrest_bool = "True" if arrest_str == "Yes" else "False"
        domestic_bool = "True" if domestic_str == "Yes" else "False"

    st.markdown("")
    predict_btn = st.button("🚨 Predict Incident Classification & Risk Level", type="primary", use_container_width=True)

st.markdown("---")

if predict_btn:
    model_path = os.path.join("models", "crime_predictor.pkl")
    if not os.path.exists(model_path):
        st.error("Model artifact not found. Please ensure `models/crime_predictor.pkl` exists.")
    else:
        clf = joblib.load(model_path)
        
        input_df = pd.DataFrame([{
            'Location Description': selected_location,
            'Arrest': arrest_bool,
            'Domestic': domestic_bool,
            'Community Area': str(selected_comm_code),
            'Hour': int(hour_val),
            'Month': int(month_val),
            'DayOfWeek': day_val
        }])

        probs = clf.predict_proba(input_df)[0]
        classes = clf.classes_
        
        # Rank top 3
        top_indices = np.argsort(probs)[::-1][:3]
        top_classes = [(classes[i], probs[i]) for i in top_indices]
        
        primary_pred, primary_prob = top_classes[0]

        # Determine Risk Level
        violent_types = ["BATTERY", "ASSAULT", "ROBBERY", "HOMICIDE", "WEAPONS VIOLATION"]
        is_violent = any(t in primary_pred for t in violent_types)
        is_night = (hour_val >= 21 or hour_val <= 4)
        
        if is_violent and is_night:
            risk_badge = "🔴 HIGH RISK LEVEL"
            risk_desc = "High probability of personal safety threat during night-time hours in an active patrol sector."
        elif is_violent or is_night or primary_pred in ["THEFT", "MOTOR VEHICLE THEFT"]:
            risk_badge = "🟡 MODERATE RISK LEVEL"
            risk_desc = "Elevated risk of property theft or opportunistic crime under current conditions."
        else:
            risk_badge = "🟢 LOW RISK LEVEL"
            risk_desc = "Standard baseline risk profile. Low historical correlation with severe violent infractions."

        st.subheader("🎯 Classification Results & Assessment")
        
        res1, res2 = st.columns([3, 2])
        
        with res1:
            st.markdown(f"### Top Predicted Primary Offense: **{primary_pred}**")
            st.markdown(f"**Confidence Level:** `{primary_prob * 100:.2f}%`")
            
            st.markdown("#### Top 3 Predicted Offenses Probability Breakdown:")
            for c_name, c_prob in top_classes:
                pct = int(c_prob * 100)
                st.write(f"**{c_name}**: `{c_prob * 100:.1f}%`")
                st.progress(c_prob)

        with res2:
            st.markdown(f"### Assessment: **{risk_badge}**")
            st.info(risk_desc)
            
            st.markdown("#### 🛡️ Situational Context & Advisory:")
            if domestic_str == "Yes":
                st.warning("⚠️ **Domestic Dispute Flagged**: Statistically, domestic disputes in private residences carry high likelihood of escalation to Battery.")
            if selected_location == "STREET" and is_night:
                st.warning("⚠️ **Night Street Environment**: Correlates strongly with vehicle theft, robbery, and narcotics distribution.")
            if arrest_str == "Yes":
                st.success("✅ **Immediate Enforcement Recorded**: High correlation with proactive arrests (Narcotics, Weapons Violation, Criminal Trespass).")

        st.markdown("---")
        with st.expander("🔍 View Raw Features Delivered to Pipeline"):
            st.json(input_df.to_dict(orient="records")[0])
else:
    st.info("👆 Adjust the parameters above and click **Predict Incident Classification & Risk Level** to run model inference.")

