# Breast Cancer 5-Year Survival Predictor 🎗️

An end-to-end Machine Learning pipeline and interactive clinical dashboard designed to predict 5-year survival rates for breast cancer patients. This project leverages the **METABRIC** dataset to build a highly interpretable XGBoost model, optimized specifically for clinical safety (maximizing recall for high-risk patients).

![Clinical Profiler Dashboard](assets/dashboard_profiler.png)
*(Note: Please add your screenshot of the Clinical Profiler here as `assets/dashboard_profiler.png`)*

## Project Overview

This portfolio project demonstrates a complete, industry-ready data science workflow—from raw data ingestion and custom feature engineering to hyperparameter tuning and full web deployment. 

The primary focus is on **clinical interpretability** and **safety**. Rather than optimizing for raw accuracy, the model employs a custom probability threshold tuned via **Youden's J statistic** to ensure dangerous False Negatives (missing a high-risk patient) are rigorously minimized.

---

## Folder Structure

```text
Breast-Cancer-Predictor-Dashboard/
│
├── configs/                  # Configuration files
│   └── config.yaml           # Centralized configuration (model hyperparameters, feature lists)
│
├── data/                     # Data storage (git-ignored to protect patient privacy/large files)
│   ├── raw/                  # Original METABRIC dataset 
│   └── processed/            # Cleaned, engineered datasets ready for training
│
├── models/                   # Serialized model artifacts
│   ├── xgb_classifier.pkl    # The tuned XGBoost model
│   ├── preprocessor.pkl      # Scikit-learn pipeline for scaling & one-hot encoding
│   └── feature_columns.pkl   # Preserved column names for SHAP and Dashboard inference
│
├── src/                      # Core source code (The "Brain")
│   └── data/
│       └── preprocessing.py  # Data cleaning pipeline and custom Feature Engineering logic
│
├── scripts/                  # Executable training scripts
│   ├── train_model.py        # Baseline model training script
│   └── tune_model.py         # Hyperparameter tuning, Cross-Validation, & Threshold Optimization
│
├── dashboard/                # Streamlit Web Application (The "Body")
│   └── app.py                # Multi-page interactive dashboard with SHAP integration
│
├── requirements.txt          # Python dependencies
└── README.md                 # Project documentation
```

---

## Methodology & Key Features

### 1. Advanced Feature Engineering
To provide the model with a stronger clinical signal than raw measurements alone, several domain-specific features were engineered:
* **Aggressiveness Score**: A composite interaction feature multiplying `Tumor Size` by `Histologic Grade`, directly representing how fast-growing and large the tumor is.
* **Hormone Receptor Combo**: A unified categorical feature combining `ER Status` and `PR Status`, as their joint presence significantly impacts treatment pathways.
* **Treatment Intensity**: A boolean flag indicating if a patient underwent a highly aggressive treatment regime (Chemotherapy + Radiotherapy + Surgery).
* **NPI Category & Age Groups**: Discretized continuous variables based on established medical literature to help the tree-based model create cleaner splits.

### 2. Clinical Threshold Tuning (Youden's J)
In oncology prediction, standard model thresholds (0.50) are often unsafe because they treat False Positives (false alarms) and False Negatives (missed risks) equally.
* We mapped out the **ROC Curve** and calculated **Youden's J statistic** (Sensitivity + Specificity - 1) across all possible thresholds.
* The optimal threshold was found to be **0.5411**.
* Applying this threshold drastically improved the model's ability to catch true high-risk patients, reducing dangerous False Negatives down to just 16 cases out of the 384-patient test set.

### 3. Rigorous Validation (5-Fold Stratified CV)
To prevent overfitting and ensure the model generalizes well to unseen patient profiles, we implemented **5-Fold Stratified Cross-Validation** alongside `RandomizedSearchCV` during the hyperparameter tuning phase. This guaranteed that the class imbalances (survival vs. mortality) were equally represented across every training fold.

---

## Results & Evaluation

The tuned XGBoost model achieved robust predictive capabilities while maintaining the strict clinical safety parameters defined during threshold tuning:

* **AUC-ROC Score:** `0.73` (Demonstrating strong, reliable separation between risk classes).
* **High-Risk Recall:** `81%` (Successfully catching 8 out of 10 patients who will not survive past 5 years).
* **Interpretability:** Integrated **SHAP (SHapley Additive exPlanations)** directly into the dashboard. Every single prediction generates a dynamic waterfall chart explaining exactly *why* the AI arrived at its conclusion, bridging the "black-box" trust gap for medical professionals.

![SHAP Interpretability](assets/shap_waterfall.png)
*(Note: Please add your screenshot of the SHAP waterfall chart here as `assets/shap_waterfall.png`)*

---

## 🌍 Global Context (GLOBOCAN)
The dashboard also includes an epidemiology exploration page, comparing the widespread incidence of Breast Cancer to highly clustered, region-specific cancers like Nasopharyngeal Carcinoma (NPC), highlighting the global need for tailored, AI-driven diagnostic tools.

![Global Epidemiology](assets/dashboard_globocan.png)
*(Note: Please add your screenshot of the Global Epidemiology page here as `assets/dashboard_globocan.png`)*

---

## How to Run the Dashboard Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/Breast-Cancer-Predictor-Dashboard.git
   cd Breast-Cancer-Predictor-Dashboard
   ```

2. **Install the required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch the Streamlit app:**
   ```bash
   streamlit run dashboard/app.py
   ```
