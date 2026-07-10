"""
train_model.py
--------------
Phase 2: Train an XGBoost classifier to predict 5-year breast cancer survival.

What this script does (in order):
  1. Load and preprocess the METABRIC clinical dataset
  2. Split data into Train / Test sets (80% / 20%)
  3. Train an XGBoost model on the training set
  4. Evaluate it on the test set using AUC-ROC, F1, and a Confusion Matrix
  5. Save the trained model + preprocessor to the models/ folder
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
import yaml
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, f1_score, classification_report,
    confusion_matrix, RocCurveDisplay
)
from xgboost import XGBClassifier

# Add src/ to path to import preprocessing module 
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.data.preprocessing import load_config, load_and_clean_data, build_preprocessor


# STEP 1: Load Data
print("=" * 55)
print("  BREAST CANCER SURVIVAL PREDICTOR: Model Training")
print("=" * 55)

print("\n[1/5] Loading and cleaning data...")
config = load_config()
X, y_class, y_reg, num_cols, cat_cols = load_and_clean_data(config)

print(f"       Total usable patients : {len(X)}")
print(f"       Clinical features     : {len(num_cols + cat_cols)}")
print(f"       Survived 5 years      : {y_class.sum()} patients")
print(f"       Did not survive       : {(y_class == 0).sum()} patients")


# STEP 2: Train / Test Split
print("\n[2/5] Splitting into Train and Test sets (80% / 20%)")

# stratify=y_class ensures both splits have the same ratio of 
# survivors vs. non-survivors (important for imbalanced data)
X_train, X_test, y_train, y_test = train_test_split(
    X, y_class,
    test_size=config['model']['test_size'],
    random_state=config['model']['random_state'],
    stratify=y_class
)

print(f"      Training set : {len(X_train)} patients")
print(f"      Test set     : {len(X_test)} patients")


# STEP 3: Preprocessing
print("\n[3/5] Preprocessing features...")

# fit the preprocessor ONLY on training data
preprocessor = build_preprocessor(num_cols, cat_cols)
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed  = preprocessor.transform(X_test)

print(f"      Feature matrix shape  : {X_train_processed.shape} (patients × features)")


# STEP 4: Train XGBoost Model
print("\n[4/5] Training XGBoost model...")
print(f"      Building {config['model']['n_estimators']} decision trees...")

# scale_pos_weight handles class imbalance
# tells XGBoost to pay more attention to the minority class (non-survivors)
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

model = XGBClassifier(
    n_estimators   = config['model']['n_estimators'],
    learning_rate  = config['model']['learning_rate'],
    max_depth      = config['model']['max_depth'],
    scale_pos_weight = scale_pos_weight,  # handles class imbalance
    use_label_encoder = False,
    eval_metric    = 'logloss',
    random_state   = config['model']['random_state'],
    n_jobs         = -1  # use all CPU cores
)

model.fit(X_train_processed, y_train)
print("      Training complete")


# STEP 5: Evaluate on Test Set
print("\n[5/5] Evaluating on unseen test data...")

y_pred       = model.predict(X_test_processed)
y_pred_proba = model.predict_proba(X_test_processed)[:, 1]  # probability of surviving

auc  = roc_auc_score(y_test, y_pred_proba)
f1   = f1_score(y_test, y_pred)
cm   = confusion_matrix(y_test, y_pred)

print("\n" + "─" * 40)
print("  MODEL PERFORMANCE RESULTS")
print("─" * 40)
print(f"  AUC-ROC Score : {auc:.4f}  (1.0 = perfect)")
print(f"  F1 Score      : {f1:.4f}  (1.0 = perfect)")
print("─" * 40)
print("\n  Full Classification Report:")
print(classification_report(y_test, y_pred,
      target_names=["Did Not Survive", "Survived 5 Years"]))

print("  Confusion Matrix:")
print(f"  (Rows = Actual, Columns = Predicted)\n")
print(f"                    Predicted: No   Predicted: Yes")
print(f"  Actual: No           {cm[0][0]:>4}           {cm[0][1]:>4}")
print(f"  Actual: Yes          {cm[1][0]:>4}           {cm[1][1]:>4}")


# SAVE MODEL + PREPROCESSOR
os.makedirs("models", exist_ok=True)

with open("models/xgb_classifier.pkl", "wb") as f:
    pickle.dump(model, f)

with open("models/preprocessor.pkl", "wb") as f:
    pickle.dump(preprocessor, f)

# also save column names so the dashboard knows what inputs to expect
with open("models/feature_columns.pkl", "wb") as f:
    pickle.dump({"numerical": num_cols, "categorical": cat_cols}, f)

print(f"\n  Model saved to models/xgb_classifier.pkl")
print(f"  Preprocessor saved to models/preprocessor.pkl")
print(f"  Column info saved to models/feature_columns.pkl")
print("\n" + "=" * 55)
print("  Training complete!")
print("=" * 55)
