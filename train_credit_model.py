"""
train_credit_model.py

Full pipeline:
- Load & clean German credit data
- Feature engineering & one-hot encoding
- Handle imbalance with SMOTE (no data leakage)
- Hyperparameter tuning for RandomForest & XGBoost
- Soft-voting ensemble
- Evaluation (classification report, confusion matrix, ROC AUC)
- Save best model + feature columns for Streamlit app

Run:
    python train_credit_model.py
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    RocCurveDisplay,
)
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import joblib

RANDOM_STATE = 42
DATA_PATH = "german_credit_data.csv"

# Categorical columns you used in your notebook
CATEGORICAL_FEATURES = [
    "Sex",
    "Housing",
    "Saving accounts",
    "Checking account",
    "Purpose",
]


# -------------------------------------------------------------------
# Utility functions
# -------------------------------------------------------------------
def load_and_clean_data(path: str = DATA_PATH) -> pd.DataFrame:
    print(f"\n=== Loading data from {path} ===")
    df = pd.read_csv(path)

    # Drop index column if it exists
    if "Unnamed: 0" in df.columns:
        df = df.drop("Unnamed: 0", axis=1)

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nDataFrame Info:")
    df.info()

    print("\nDescriptive Statistics (numeric):")
    print(df.describe())

    # Impute Saving/Checking accounts like in your notebook
    df["Saving accounts"] = df["Saving accounts"].fillna("No_Account")
    df["Checking account"] = df["Checking account"].fillna("No_Account")

    print("\nMissing values after imputation for Saving/Checking accounts:")
    print(df[["Saving accounts", "Checking account"]].isnull().sum())

    # Show categorical distributions
    cat_cols_to_inspect = CATEGORICAL_FEATURES + ["Risk"]
    print("\nUnique values & frequencies for categorical columns:\n")
    for col in cat_cols_to_inspect:
        print(f"Column: {col}")
        print(df[col].value_counts())
        print("-" * 40)

    return df


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """
    Simple feature engineering:
    - Credit_per_month = Credit amount / Duration
    - Age_bin = binned ages
    """
    df_fe = df.copy()

    df_fe["Credit_per_month"] = df_fe["Credit amount"] / df_fe["Duration"]

    df_fe["Age_bin"] = pd.cut(
        df_fe["Age"],
        bins=[18, 25, 35, 50, 75],
        labels=False,
        include_lowest=True,
    )

    return df_fe


def encode_features_and_target(df_fe: pd.DataFrame):
    """
    - One-hot encode categorical features
    - Encode Risk: good -> 0, bad -> 1
    Returns: X, y, feature_columns
    """
    df_encoded = pd.get_dummies(
        df_fe,
        columns=CATEGORICAL_FEATURES,
        drop_first=False,
    )

    print("\nFirst 5 rows after one-hot encoding:")
    print(df_encoded.head())
    print("\nShape after one-hot encoding:", df_encoded.shape)

    # Encode target
    df_encoded["Risk"] = df_encoded["Risk"].map({"good": 0, "bad": 1})
    if df_encoded["Risk"].isnull().any():
        raise ValueError("Unexpected values in 'Risk' after mapping.")

    print("\nValue counts for encoded 'Risk':")
    print(df_encoded["Risk"].value_counts())

    X = df_encoded.drop("Risk", axis=1)
    y = df_encoded["Risk"].astype(int)

    feature_columns = X.columns.tolist()
    print("\nNumber of features:", len(feature_columns))

    return X, y, feature_columns


def evaluate_model(name, model, X_test, y_test):
    """Print metrics and plot ROC curve. Returns AUC."""
    print(f"\n=== Evaluation: {name} ===")
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print("Classification report:")
    print(classification_report(y_test, y_pred))

    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))

    auc = roc_auc_score(y_test, y_proba)
    print("ROC AUC:", auc)

    RocCurveDisplay.from_predictions(y_test, y_proba)
    plt.title(f"ROC Curve - {name}")
    plt.tight_layout()
    plt.show()

    return auc


def sanity_check_on_full_data(df_original, model, feature_columns):
    """
    Rebuild the feature matrix from the original df,
    run the model, and show how often it predicts 0 vs 1,
    plus a classification report & confusion matrix.
    """
    from sklearn.metrics import classification_report, confusion_matrix

    # ---- Rebuild the same features used in training ----
    df = df_original.copy()

    # Impute again just to be safe
    df["Saving accounts"] = df["Saving accounts"].fillna("No_Account")
    df["Checking account"] = df["Checking account"].fillna("No_Account")

    # Feature engineering (same as in train script)
    df["Credit_per_month"] = df["Credit amount"] / df["Duration"]
    df["Age_bin"] = pd.cut(
        df["Age"],
        bins=[18, 25, 35, 50, 75],
        labels=False,
        include_lowest=True,
    )

    # One-hot encode
    df_encoded = pd.get_dummies(
        df,
        columns=CATEGORICAL_FEATURES,
        drop_first=False,
    )

    # Encode target
    df_encoded["Risk"] = df_encoded["Risk"].map({"good": 0, "bad": 1})

    # Split X, y
    X_full = df_encoded.drop("Risk", axis=1)
    y_full = df_encoded["Risk"].astype(int)

    # Align columns with model
    for col in feature_columns:
        if col not in X_full.columns:
            X_full[col] = 0
    X_full = X_full[feature_columns]

    # ---- Predict on full data ----
    y_pred = model.predict(X_full)
    y_proba = model.predict_proba(X_full)[:, 1]

    print("\n=== Sanity check on FULL dataset ===")
    print("Predicted label counts:")
    print(pd.Series(y_pred).value_counts().rename({0: "good (0)", 1: "bad (1)"}))

    print("\nTrue label counts:")
    print(y_full.value_counts().rename({0: "good (0)", 1: "bad (1)"}))

    print("\nClassification report (full data):")
    print(classification_report(y_full, y_pred))

    print("Confusion matrix (full data):")
    print(confusion_matrix(y_full, y_pred))


# -------------------------------------------------------------------
# Main pipeline
# -------------------------------------------------------------------
def main():
    print(">>> TRAINING SCRIPT STARTED <<<")

    # 1. Load & clean
    df = load_and_clean_data(DATA_PATH)

    # 2. Feature engineering
    print("\n=== Feature engineering ===")
    df_fe = feature_engineering(df)

    # 3. Encoding
    print("\n=== Encoding features & target ===")
    X, y, feature_columns = encode_features_and_target(df_fe)

    # 4. Train/test split (NO SMOTE yet)
    print("\n=== Train/Test Split ===")
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    print("X_train shape:", X_train.shape)
    print("X_test shape:", X_test.shape)
    print("Train 'Risk' value counts before SMOTE:")
    print(y_train.value_counts())

    # 5. SMOTE ONLY on training data (no leakage)
    print("\n=== Applying SMOTE to training data only ===")
    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    print("Train 'Risk' value counts AFTER SMOTE:")
    print(y_train_res.value_counts())

    # 6. Tuning RandomForest
    print("\n=== Hyperparameter Tuning: RandomForest ===")
    rf = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)

    rf_param_dist = {
        "n_estimators": [200, 300, 400, 500],
        "max_depth": [None, 5, 10, 20],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
    }

    rf_search = RandomizedSearchCV(
        estimator=rf,
        param_distributions=rf_param_dist,
        n_iter=20,
        scoring="roc_auc",
        cv=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1,
    )
    rf_search.fit(X_train_res, y_train_res)
    best_rf = rf_search.best_estimator_
    print("Best RF params:", rf_search.best_params_)

    rf_auc = evaluate_model("RandomForest (tuned)", best_rf, X_test, y_test)

    # 7. Tuning XGBoost
    print("\n=== Hyperparameter Tuning: XGBoost ===")
    xgb = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        tree_method="hist",
        use_label_encoder=False,
    )

    xgb_param_dist = {
        "n_estimators": [200, 300, 400],
        "max_depth": [3, 4, 5],
        "learning_rate": [0.01, 0.05, 0.1],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
    }

    xgb_search = RandomizedSearchCV(
        estimator=xgb,
        param_distributions=xgb_param_dist,
        n_iter=20,
        scoring="roc_auc",
        cv=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1,
    )
    xgb_search.fit(X_train_res, y_train_res)
    best_xgb = xgb_search.best_estimator_
    print("Best XGB params:", xgb_search.best_params_)

    xgb_auc = evaluate_model("XGBoost (tuned)", best_xgb, X_test, y_test)

    # 8. Advanced ensemble: soft voting
    print("\n=== Soft Voting Ensemble (RF + XGB) ===")
    voting_clf = VotingClassifier(
        estimators=[("rf", best_rf), ("xgb", best_xgb)],
        voting="soft",
    )
    voting_clf.fit(X_train_res, y_train_res)
    voting_auc = evaluate_model("Soft Voting Ensemble", voting_clf, X_test, y_test)

    # 9. Choose best model based on AUC
    auc_dict = {
        "RandomForest": rf_auc,
        "XGBoost": xgb_auc,
        "VotingEnsemble": voting_auc,
    }
    print("\nAUC scores:", auc_dict)

    best_name = max(auc_dict, key=auc_dict.get)
    print(f">>> Best model on test set: {best_name} (AUC = {auc_dict[best_name]:.4f})")

    if best_name == "RandomForest":
        best_model = best_rf
    elif best_name == "XGBoost":
        best_model = best_xgb
    else:
        best_model = voting_clf

    # 10. Retrain best model on FULL data with SMOTE (for deployment)
    print("\n=== Retraining best model on FULL data with SMOTE ===")
    X_full_res, y_full_res = smote.fit_resample(X, y)
    best_model.fit(X_full_res, y_full_res)

    # 11. Save model + feature columns
    joblib.dump(best_model, "best_credit_model.pkl")
    joblib.dump(feature_columns, "feature_columns.pkl")

    print("\nSaved:")
    print("  best_credit_model.pkl")
    print("  feature_columns.pkl")

    # 12. Sanity check on the full dataset
    sanity_check_on_full_data(df, best_model, feature_columns)

    print("\nDone.")


if __name__ == "__main__":
    main()