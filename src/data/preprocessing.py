import pandas as pd
import numpy as np
import yaml
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


def engineer_features(df):
    """
    Create new clinically-meaningful features from existing raw columns.

    Each feature encodes medical domain knowledge that the model cannot
    easily discover on its own from the raw numbers.

    Returns the DataFrame with 6 new columns added, plus lists of
    the new numerical and categorical column names.
    """
    new_num_cols = []
    new_cat_cols = []

    # Tumour Aggressiveness Score
    # Clinical reasoning: a Grade-3 tumour that is 40mm is far more dangerous than a Grade-1 tumour that is also 40mm. Multiplying captures this combined effect in a single number.
    if 'Tumor Size' in df.columns and 'Neoplasm Histologic Grade' in df.columns:
        df['Aggressiveness_Score'] = (
            df['Tumor Size'].fillna(df['Tumor Size'].median()) *
            df['Neoplasm Histologic Grade'].fillna(df['Neoplasm Histologic Grade'].median())
        )
        new_num_cols.append('Aggressiveness_Score')

    # Hormone Receptor Combo
    # Clinical reasoning: ER+/PR+ (Luminal A) has the best prognosis. ER-/PR- leads to a HER2 check for treatment decisions
    if 'ER Status' in df.columns and 'PR Status' in df.columns:
        er = df['ER Status'].fillna('Unknown')
        pr = df['PR Status'].fillna('Unknown')
        df['Hormone_Receptor_Combo'] = er.str.strip() + '_' + pr.str.strip()
        new_cat_cols.append('Hormone_Receptor_Combo')

    # Treatment Intensity Score
    # Clinical reasoning: receiving all 3 treatments (chemo + hormone + radio) usually signals more aggressive disease warranting multi-modal therapy
    treatment_cols = ['Chemotherapy', 'Hormone Therapy', 'Radio Therapy']
    available = [c for c in treatment_cols if c in df.columns]
    if available:
        intensity = pd.DataFrame(index=df.index)
        for col in available:
            intensity[col] = df[col].map({'Yes': 1, 'No': 0}).fillna(0)
        df['Treatment_Intensity'] = intensity.sum(axis=1)
        new_num_cols.append('Treatment_Intensity')

    # Lymph Node Burden Flag
    # Clinical reasoning: any positive lymph node is a critical threshold.
    if 'Lymph nodes examined positive' in df.columns:
        df['Lymph_Node_Positive'] = (
            df['Lymph nodes examined positive'].fillna(0) > 0
        ).astype(int)
        new_num_cols.append('Lymph_Node_Positive')

    # NPI Clinical Category
    # Clinical reasoning: oncologists use NPI in three clinically validated bands with well-known survival differences. Converting the continuous NPI score to these bands encodes the clinical decision boundaries.
    if 'Nottingham prognostic index' in df.columns:
        npi = df['Nottingham prognostic index'].fillna(
            df['Nottingham prognostic index'].median()
        )
        df['NPI_Category'] = pd.cut(
            npi,
            bins=[0, 3.4, 5.4, 100],
            labels=['Good', 'Moderate', 'Poor']
        ).astype(str)
        new_cat_cols.append('NPI_Category')

    # Age Group 
    # Clinical reasoning: breast cancer biology differs fundamentally across age groups due to menopausal status and hormonal profiles
    # < 40: very aggressive, often BRCA-related
    # 40-50: pre-menopausal
    # 50-60: peri-menopausal transition
    # > 60: post-menopausal, different receptor profile
    if 'Age at Diagnosis' in df.columns:
        df['Age_Group'] = pd.cut(
            df['Age at Diagnosis'].fillna(df['Age at Diagnosis'].median()),
            bins=[0, 40, 50, 60, 120],
            labels=['<40', '40-50', '50-60', '>60']
        ).astype(str)
        new_cat_cols.append('Age_Group')

    return df, new_num_cols, new_cat_cols

def load_config(config_path="configs/config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def load_and_clean_data(config):
    df = pd.read_csv(config['paths']['raw_data'])
    
    # 1 if survival > 60 months, 0 if <= 60 and deceased
    # drop rows where survival < 60 but status is living 
    
    survival_months = df['Overall Survival (Months)']
    vital_status = df['Patient\'s Vital Status']
    
    # 5-year threshold is 60 months
    # 1 = survived 5 years, 0 = died before 5 years
    target = []
    keep_rows = []
    
    for idx, (months, status) in enumerate(zip(survival_months, vital_status)):
        if pd.isna(months) or pd.isna(status):
            keep_rows.append(False)
            target.append(np.nan)
        elif months >= 60:
            keep_rows.append(True)
            target.append(1)
        elif months < 60 and "Died" in status:
            keep_rows.append(True)
            target.append(0)
        else:
            # censored before 5 years, cannot be definitively used for 5yr binary classification
            keep_rows.append(False)
            target.append(np.nan)
            
    df['5_year_survival'] = target
    df = df[keep_rows].copy()
    
    # Feature Engineeringggg
    # run BEFORE selecting feature columns so the new columns are available
    df, new_num_cols, new_cat_cols = engineer_features(df)

    # select base features from config + append engineered features
    num_cols = config['data']['features']['numerical'] + new_num_cols
    cat_cols = config['data']['features']['categorical'] + new_cat_cols

    # only keep columns that actually exist in the dataframe
    num_cols = [c for c in num_cols if c in df.columns]
    cat_cols = [c for c in cat_cols if c in df.columns]

    X = df[num_cols + cat_cols]
    y_class = df['5_year_survival'].astype(int)
    y_reg   = df['Overall Survival (Months)']

    return X, y_class, y_reg, num_cols, cat_cols

def build_preprocessor(num_cols, cat_cols):
    num_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    cat_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_transformer, num_cols),
            ('cat', cat_transformer, cat_cols)
        ])
    
    return preprocessor

if __name__ == "__main__":
    print("Loading config...")
    config = load_config()
    
    print("Cleaning data...")
    X, y_class, y_reg, num_cols, cat_cols = load_and_clean_data(config)
    
    print(f"Dataset shape after cleaning: {X.shape}")
    print(f"5-Year Survival Target distribution:\n{y_class.value_counts()}")
    
    # Split
    X_train, X_test, y_train_class, y_test_class = train_test_split(
        X, y_class, test_size=config['model']['test_size'], random_state=config['model']['random_state'], stratify=y_class
    )
    
    print("Fitting preprocessor...")
    preprocessor = build_preprocessor(num_cols, cat_cols)
    X_train_processed = preprocessor.fit_transform(X_train)
    
    print(f"Processed feature matrix shape: {X_train_processed.shape}")
    print("Preprocessing pipeline ready!")
