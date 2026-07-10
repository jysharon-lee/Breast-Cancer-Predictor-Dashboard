"""
tune_model.py
-------------
Phase 2: Hyperparameter tuning with RandomizedSearchCV + 5-Fold Cross-Validation.

What this script does:
  1. Load and preprocess the METABRIC dataset
  2. Split into Train / Test sets
  3. Define a grid of hyperparameter combinations to try
  4. Use RandomizedSearchCV to find the best combination (5-fold CV)
  5. Re-evaluate the winning model on the unseen test set
  6. Compare it against our baseline model
  7. Save the best model to models/
"""

import os
import sys
import pickle
import warnings
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import roc_auc_score, f1_score, classification_report, confusion_matrix
from xgboost import XGBClassifier

warnings.filterwarnings('ignore')

# add project root to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.data.preprocessing import load_config, load_and_clean_data, build_preprocessor


# STEP 1: Load & Preprocess Data (same as before)
print("=" * 60)
print("  BREAST CANCER PREDICTOR: Hyperparameter Tuning")
print("=" * 60)

print("\n[1/5] Loading data...")
config     = load_config()
X, y_class, y_reg, num_cols, cat_cols = load_and_clean_data(config)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_class,
    test_size          = config['model']['test_size'],
    random_state       = config['model']['random_state'],
    stratify           = y_class
)

preprocessor       = build_preprocessor(num_cols, cat_cols)
X_train_processed  = preprocessor.fit_transform(X_train)
X_test_processed   = preprocessor.transform(X_test)

scale_pos_weight   = (y_train == 0).sum() / (y_train == 1).sum()
print(f"       {len(X_train)} training patients ready")
print(f"       Class imbalance ratio: {scale_pos_weight:.2f}x (non-survivor weight)")


# STEP 2: Baseline Score 
print("\n[2/5] Recording baseline model score...")

baseline = XGBClassifier(
    n_estimators      = 100,
    learning_rate     = 0.1,
    max_depth         = 6,
    scale_pos_weight  = scale_pos_weight,
    use_label_encoder = False,
    eval_metric       = 'logloss',
    random_state      = 42,
    n_jobs            = -1
)
baseline.fit(X_train_processed, y_train)
baseline_pred_proba = baseline.predict_proba(X_test_processed)[:, 1]
baseline_auc        = roc_auc_score(y_test, baseline_pred_proba)
baseline_f1         = f1_score(y_test, baseline.predict(X_test_processed))

print(f"      Baseline AUC-ROC : {baseline_auc:.4f}")
print(f"      Baseline F1      : {baseline_f1:.4f}")


# STEP 3: Define the Hyperparameter Search Grid
print("\n[3/5] Defining hyperparameter search space...")

# each entry is a list of values to try for that setting
# RandomizedSearchCV will randomly sample combinations from these lists
param_grid = {
    # How many trees to build 
    'n_estimators': [100, 200, 300, 400, 500],

    # How deep each tree can grow 
    'max_depth': [3, 4, 5, 6, 7, 8],

    # How much each new tree corrects the previous one
    'learning_rate': [0.01, 0.05, 0.1, 0.15, 0.2],

    # Fraction of training rows used per tree (adds randomness, prevents overfitting)
    'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],

    # Fraction of features used per tree (adds randomness)
    'colsample_bytree': [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],

    # Minimum weight needed in a leaf node (higher = more conservative tree)
    'min_child_weight': [1, 3, 5, 7],

    # L1 regularisation (penalises complexity, helps prevent overfitting)
    'reg_alpha': [0, 0.01, 0.1, 0.5, 1.0],

    # L2 regularisation (another complexity penalty)
    'reg_lambda': [0.5, 1.0, 2.0, 5.0],
}

# n_iter=40: randomly sample just 40 of them.
N_ITER   = 40
N_FOLDS  = 5

print(f"      Will test {N_ITER} random combinations")
print(f"      Each evaluated with {N_FOLDS}-fold cross-validation")
print(f"      Total model fits: {N_ITER * N_FOLDS} (this will take a few minutes...)\n")


# STEP 4: Run RandomizedSearchCV
print("[4/5] Running hyperparameter search...")
print("      Training in progress...\n")

# StratifiedKFold ensures each fold has the same ratio of survivors/non-survivors
cv_strategy = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

base_model = XGBClassifier(
    scale_pos_weight  = scale_pos_weight,
    use_label_encoder = False,
    eval_metric       = 'logloss',
    random_state      = 42,
    n_jobs            = -1
)

search = RandomizedSearchCV(
    estimator          = base_model,
    param_distributions = param_grid,
    n_iter             = N_ITER,
    scoring            = 'roc_auc',
    cv                 = cv_strategy,
    verbose            = 1,       
    random_state       = 42,
    n_jobs             = -1
)

search.fit(X_train_processed, y_train)

best_model  = search.best_estimator_
best_params = search.best_params_
best_cv_auc = search.best_score_

print(f"\n      Search complete")
print(f"      Best cross-validation AUC-ROC: {best_cv_auc:.4f}")


# STEP 5: Evaluate Best Model on Unseen Test Set
print("\n[5/5] Evaluating best model on unseen test set...")

# EXPERIMENTING WITH NEW STUFF: YOUDEN'S J STATISTIC
from sklearn.metrics import roc_curve

# Get the predicted probabilities
y_pred_proba = best_model.predict_proba(X_test_processed)[:, 1]

# Calculate sensitivity (TPR) and specificity (1-FPR) at every threshold
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
specificity = 1 - fpr

# Youden's J = Sensitivity + Specificity - 1
# find the threshold where J is highest
J = tpr + specificity - 1
optimal_idx       = J.argmax()
optimal_threshold = thresholds[optimal_idx]

print(f"\n  Youden's J Optimal Threshold: {optimal_threshold:.4f}")
print(f"  Sensitivity at this point   : {tpr[optimal_idx]:.4f}")
print(f"  Specificity at this point   : {specificity[optimal_idx]:.4f}")

# apply the optimal threshold
y_pred = (y_pred_proba >= optimal_threshold).astype(int)

tuned_auc = roc_auc_score(y_test, y_pred_proba)
tuned_f1  = f1_score(y_test, y_pred)
cm        = confusion_matrix(y_test, y_pred)


# results
print("\n" + "─" * 55)
print("  RESULTS: Baseline vs. Tuned Model")
print("─" * 55)
print(f"  {'Metric':<20} {'Baseline':>12} {'Tuned':>12} {'Δ Change':>10}")
print("─" * 55)

auc_delta = tuned_auc - baseline_auc
f1_delta  = tuned_f1  - baseline_f1

print(f"  {'AUC-ROC':<20} {baseline_auc:>12.4f} {tuned_auc:>12.4f} {auc_delta:>+10.4f}")
print(f"  {'F1 Score':<20} {baseline_f1:>12.4f} {tuned_f1:>12.4f} {f1_delta:>+10.4f}")
print("─" * 55)

print(f"\n  Full Classification Report (Tuned Model):")
print(classification_report(y_test, y_pred,
      target_names=["Did Not Survive", "Survived 5 Years"]))

print("  Confusion Matrix:")
print(f"                    Predicted: No   Predicted: Yes")
print(f"  Actual: No           {cm[0][0]:>4}           {cm[0][1]:>4}")
print(f"  Actual: Yes          {cm[1][0]:>4}           {cm[1][1]:>4}")

print(f"\n  Best Hyperparameters Found:")
for param, value in sorted(best_params.items()):
    print(f"    {param:<25} = {value}")


# Save best model
os.makedirs("models", exist_ok=True)

with open("models/xgb_classifier.pkl", "wb") as f:
    pickle.dump(best_model, f)

with open("models/preprocessor.pkl", "wb") as f:
    pickle.dump(preprocessor, f)

with open("models/feature_columns.pkl", "wb") as f:
    pickle.dump({"numerical": num_cols, "categorical": cat_cols}, f)

print(f"\n  Tuned model saved to models/xgb_classifier.pkl")
print(f"  Preprocessor saved to models/preprocessor.pkl")
print(f"  Column info saved to models/feature_columns.pkl")
print("\n" + "=" * 60)
print("  Tuning complete!")
print("=" * 60)
