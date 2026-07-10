import streamlit as st
import os
import pickle
import pandas as pd
import numpy as np
import sys
import shap
import matplotlib.pyplot as plt

# Add project root to path so we can import our preprocessing logic
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.data.preprocessing import engineer_features

# ════════════════════════════════════════════════════════════════════════════
# PAGE CONFIGURATION
# ════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Breast Cancer AI Predictor",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)

# ════════════════════════════════════════════════════════════════════════════
# LOAD MODELS & CACHE THEM
# ════════════════════════════════════════════════════════════════════════════
@st.cache_resource
def load_ml_components():
    model_path = "models/xgb_classifier.pkl"
    prep_path  = "models/preprocessor.pkl"
    cols_path  = "models/feature_columns.pkl"
    
    if not (os.path.exists(model_path) and os.path.exists(prep_path)):
        return None, None, None
        
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(prep_path, "rb") as f:
        preprocessor = pickle.load(f)
    with open(cols_path, "rb") as f:
        columns = pickle.load(f)
        
    return model, preprocessor, columns

model, preprocessor, columns_info = load_ml_components()

# ════════════════════════════════════════════════════════════════════════════
# SIDEBAR NAVIGATION
# ════════════════════════════════════════════════════════════════════════════
st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/thumb/c/c2/Pink_ribbon.svg/400px-Pink_ribbon.svg.png", width=100)
st.sidebar.title("Navigation")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Select a Page:",
    ["Clinical Profiler", "Global Epidemiology", "Model Analytics"]
)
st.sidebar.markdown("---")
st.sidebar.info("**Disclaimer:** Portfolio project for demonstration purposes only.")


# ════════════════════════════════════════════════════════════════════════════
# PAGE 1: CLINICAL PROFILER
# ════════════════════════════════════════════════════════════════════════════
if page == "Clinical Profiler":
    st.title("Clinical Patient Profiler")
    st.markdown("Enter the patient's clinical profile below to predict their 5-year survival probability using our tuned XGBoost AI.")
    
    if model is None:
        st.error("Models not found! Please run `python scripts/tune_model.py` first.")
        st.stop()

    with st.form("patient_form"):
        st.subheader("Patient Clinical Profile")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("**Core Demographics & Tumor**")
            age   = st.number_input("Age at Diagnosis", min_value=20, max_value=100, value=55)
            size  = st.number_input("Tumor Size (mm)", min_value=1, max_value=200, value=22)
            grade = st.selectbox("Histologic Grade", options=[1.0, 2.0, 3.0], index=1)
            nodes = st.number_input("Positive Lymph Nodes", min_value=0, max_value=50, value=1)
            npi   = st.number_input("Nottingham Prognostic Index", min_value=1.0, max_value=7.0, value=4.0, step=0.1)
            
        with col2:
            st.markdown("**Receptor Status**")
            er_status   = st.selectbox("ER Status", ["Positive", "Negative"])
            pr_status   = st.selectbox("PR Status", ["Positive", "Negative"])
            her2_status = st.selectbox("HER2 Status", ["Positive", "Negative"])
            cellularity = st.selectbox("Cellularity", ["High", "Moderate", "Low"])
            claudin     = st.selectbox("Pam50 Subtype", ["Luminal A", "Luminal B", "Her2", "Basal", "Normal", "claudin-low"])
            
        with col3:
            st.markdown("**Treatment & Surgery**")
            chemo   = st.selectbox("Chemotherapy", ["Yes", "No"])
            hormone = st.selectbox("Hormone Therapy", ["Yes", "No"])
            radio   = st.selectbox("Radio Therapy", ["Yes", "No"])
            surgery = st.selectbox("Type of Breast Surgery", ["MASTECTOMY", "BREAST CONSERVING"])
            mutations = st.number_input("Mutation Count", min_value=1, max_value=50, value=5)
            
        submitted = st.form_submit_button("Predict 5-Year Survival Risk", use_container_width=True)

    if submitted:
        patient_data = {
            "Age at Diagnosis": [age],
            "Tumor Size": [size],
            "Neoplasm Histologic Grade": [grade],
            "Lymph nodes examined positive": [nodes],
            "Nottingham prognostic index": [npi],
            "ER Status": [er_status],
            "PR Status": [pr_status],
            "HER2 Status": [her2_status],
            "Cellularity": [cellularity],
            "Pam50 + Claudin-low subtype": [claudin],
            "Chemotherapy": [chemo],
            "Hormone Therapy": [hormone],
            "Radio Therapy": [radio],
            "Type of Breast Surgery": [surgery],
            "Mutation Count": [mutations],
            "Cancer Type Detailed": ["Breast Invasive Ductal Carcinoma"],
            "Inferred Menopausal State": ["Post" if age > 50 else "Pre"],
            "Primary Tumor Laterality": ["Right"],
            "Tumor Stage": [2.0]
        }
        
        df_raw = pd.DataFrame(patient_data)
        df_engineered, _, _ = engineer_features(df_raw.copy())
        
        final_cols = columns_info['numerical'] + columns_info['categorical']
        df_final = df_engineered[final_cols]
        
        X_processed = preprocessor.transform(df_final)
        
        prob = model.predict_proba(X_processed)[0, 1]
        threshold = 0.54
        
        st.markdown("---")
        st.subheader("AI Prediction Results")
        
        res_col1, res_col2 = st.columns(2)
        with res_col1:
            st.metric(label="Probability of Surviving 5 Years", value=f"{prob * 100:.1f}%")
        with res_col2:
            if prob >= threshold:
                st.success("**Low Risk** - Model predicts patient will survive past 5 years.")
            else:
                st.error("**High Risk** - Model flags patient for potential recurrence/mortality before 5 years.")

        st.markdown("---")
        st.subheader("Why Did the AI Make This Prediction?")
        st.markdown("This **SHAP Waterfall Chart** explains exactly how each clinical feature pushed the survival probability up (red) or down (blue) from the baseline average.")
        
        with st.spinner("Calculating SHAP explanations..."):
            explainer = shap.TreeExplainer(model)
            import re
            feature_names = preprocessor.get_feature_names_out()
            safe_feature_names = [re.sub(r'[\[\]<>]', '_', name) for name in feature_names]
            X_processed_df = pd.DataFrame(X_processed, columns=safe_feature_names)
            
            shap_values = explainer(X_processed_df)
            
            fig, ax = plt.subplots(figsize=(10, 6))
            shap.plots.waterfall(shap_values[0], max_display=10, show=False)
            plt.tight_layout()
            st.pyplot(fig)
            plt.clf()

# ════════════════════════════════════════════════════════════════════════════
# PAGE 2: GLOBAL EPIDEMIOLOGY
# ════════════════════════════════════════════════════════════════════════════
elif page == "Global Epidemiology":
    st.title("Global Epidemiology (GLOBOCAN)")
    st.markdown("Understanding the geographic and demographic distribution of cancer.")
    
    st.markdown("---")
    st.subheader("Breast Cancer: A Global Perspective")
    
    col1, col2, col3 = st.columns(3)
    col1.metric(label="New Cases Annually", value="2.3 Million", delta="+3.1% YoY")
    col2.metric(label="Most Affected Region", value="Western Europe", delta="High ASR")
    col3.metric(label="Global Mortality Rate", value="~685,000", delta="-1.2% YoY", delta_color="inverse")
    
    st.markdown("""
    Breast cancer is the most commonly diagnosed cancer worldwide. The Age-Standardized Rate (ASR) is significantly higher in developed countries (like Western Europe and North America), primarily due to established screening programs and lifestyle factors.
    
    However, mortality rates in these regions are declining thanks to early detection and advanced treatments (like the ones predicted by our AI model on Page 1). In contrast, low-to-middle-income countries face lower incidence but disproportionately high mortality rates due to late-stage diagnosis.
    """)
    
    # Adding a simple bar chart to visualize this difference
    chart_data = pd.DataFrame({
        "Region": ["North America", "Western Europe", "Eastern Asia", "Central Africa"],
        "Incidence (ASR per 100k)": [89.4, 92.6, 39.2, 27.9],
        "Mortality (ASR per 100k)": [12.6, 14.1, 9.6, 15.0]
    }).set_index("Region")
    st.bar_chart(chart_data)
    
    st.markdown("---")
    st.subheader("Comparison: Nasopharyngeal Carcinoma (NPC)")
    
    st.markdown("""
    While breast cancer is globally prevalent, other cancers exhibit extreme geographic clustering. A perfect example is **Nasopharyngeal Carcinoma (NPC)**, which we explored earlier in this project's research phase.
    
    Unlike breast cancer, NPC is extremely rare globally (ASR < 1.0 per 100k) but presents as an epidemic in specific regions:
    
    * **Southern China & Southeast Asia:** ASR peaks between 15.0 and 25.0 per 100k.
    * **Contributing Factors:** A unique interaction between genetic susceptibility, endemic Epstein-Barr Virus (EBV) infection, and environmental factors like salted fish consumption.
    
    This extreme geographic clustering highlights the need for specialized, region-specific AI diagnostic tools.
    """)

# ════════════════════════════════════════════════════════════════════════════
# PAGE 3: MODEL ANALYTICS
# ════════════════════════════════════════════════════════════════════════════
elif page == "Model Analytics":
    st.title("Model Analytics & Performance")
    st.markdown("Transparency is critical in medical AI. This page details the exact performance of our tuned XGBoost classifier on unseen test data.")
    
    st.markdown("---")
    st.subheader("1. Clinical Trade-offs & Threshold Tuning")
    st.markdown("""
    When dealing with cancer prediction, a **False Negative** (missing a high-risk patient) is far more dangerous than a **False Positive** (a false alarm). 
    
    By default, machine learning models balance these equally. We mathematically tuned the decision threshold using **Youden's J statistic** to intentionally bias the model toward safety. 
    
    The result: we increased the model's ability to catch high-risk patients (Recall) to **81%**, dropping dangerous misses to just 16 out of 384 test cases.
    """)
    
    col1, col2, col3 = st.columns(3)
    col1.metric("AUC-ROC Score", "0.73", "Strong clinical signal")
    col2.metric("High-Risk Recall", "81%", "Safety optimized")
    col3.metric("Dangerous Misses", "16 / 384", "Minimized")
    
    st.markdown("---")
    st.subheader("2. Global Feature Importance")
    st.markdown("While SHAP explains individual patients on the Profiler page, this chart shows which features the model relies on the most across *all* patients.")
    
    with st.spinner("Generating feature importance chart..."):
        fig, ax = plt.subplots(figsize=(10, 6))
        importances = model.feature_importances_
        
        import re
        feature_names = preprocessor.get_feature_names_out()
        safe_names = [re.sub(r'[\[\]<>]', '_', name) for name in feature_names]
        
        # Get top 15 features
        indices = np.argsort(importances)[-15:]
        
        ax.barh(range(len(indices)), importances[indices], align='center', color='#0078D7')
        ax.set_yticks(range(len(indices)))
        ax.set_yticklabels([safe_names[i] for i in indices])
        ax.set_xlabel('Relative Importance')
        ax.set_title('Top 15 Most Influential Clinical Features')
        
        # Clean up borders
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        st.pyplot(fig)
        plt.clf()
        
    st.markdown("---")
    st.subheader("3. Feature Engineering Impact")
    st.markdown("""
    Engineered features (like **Aggressiveness Score** and **Hormone Receptor Combo**) rank highly in the chart above. 
    
    By combining raw numbers (Tumor Size × Grade) into clinically meaningful representations, we provided the model with cleaner signals, reducing its reliance on noisy individual measurements and improving its robustness on new patients.
    """)
