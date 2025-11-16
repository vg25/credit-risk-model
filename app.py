"""
app.py

Streamlit dashboard for:
- Dataset overview & simple EDA
- Interactive credit risk prediction for a new applicant

Run:
    streamlit run app.py
"""

import joblib
import numpy as np
import pandas as pd
import streamlit as st

DATA_PATH = "german_credit_data.csv"
CATEGORICAL_FEATURES = [
    "Sex",
    "Housing",
    "Saving accounts",
    "Checking account",
    "Purpose",
]


@st.cache_resource
def load_artifacts():
    model = joblib.load("best_credit_model.pkl")
    feature_columns = joblib.load("feature_columns.pkl")
    return model, feature_columns


@st.cache_data
def load_raw_data():
    df = pd.read_csv(DATA_PATH)
    if "Unnamed: 0" in df.columns:
        df = df.drop("Unnamed: 0", axis=1)
    df["Saving accounts"] = df["Saving accounts"].fillna("No_Account")
    df["Checking account"] = df["Checking account"].fillna("No_Account")
    return df


def apply_feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Same feature engineering as in train_credit_model.py."""
    df_fe = df.copy()
    df_fe["Credit_per_month"] = df_fe["Credit amount"] / df_fe["Duration"]
    df_fe["Age_bin"] = pd.cut(
        df_fe["Age"],
        bins=[18, 25, 35, 50, 75],
        labels=False,
        include_lowest=True,
    )
    return df_fe


def encode_for_model(input_df: pd.DataFrame, feature_columns):
    """
    Apply:
    - Feature engineering
    - One-hot encoding for categorical features
    - Align columns to training feature_columns
    """
    df_fe = apply_feature_engineering(input_df)

    df_encoded = pd.get_dummies(
        df_fe,
        columns=CATEGORICAL_FEATURES,
        drop_first=False,
    )

    # Drop Risk if present (for safety)
    if "Risk" in df_encoded.columns:
        df_encoded = df_encoded.drop("Risk", axis=1)

    # Add missing columns with 0
    for col in feature_columns:
        if col not in df_encoded.columns:
            df_encoded[col] = 0

    # Ensure column order matches training
    df_encoded = df_encoded[feature_columns]

    return df_encoded


def main():
    st.title("Credit Risk Dashboard - German Credit Data")

    model, feature_columns = load_artifacts()
    df_raw = load_raw_data()

    tab_overview, tab_predict = st.tabs(["Overview", "Predict"])

    # ---------------- Overview tab ----------------
    with tab_overview:
        st.subheader("Dataset Overview")
        st.write("First 5 rows:")
        st.dataframe(df_raw.head())

        st.write("Shape:", df_raw.shape)

        st.subheader("Target Distribution (Risk)")
        st.bar_chart(df_raw["Risk"].value_counts())

        st.markdown(
            """
            **Risk encoding in the model:**
            - `good` → 0 (good credit risk)  
            - `bad` → 1 (bad credit risk)
            """
        )

        st.subheader("Basic Stats (numeric)")
        st.write(df_raw[["Age", "Credit amount", "Duration"]].describe())

    # ---------------- Predict tab ----------------
    with tab_predict:
        st.subheader("Predict Credit Risk for a New Applicant")
        st.markdown("Fill in the details in the sidebar and click **Predict**.")

        st.sidebar.header("Applicant Information")

        age = st.sidebar.slider("Age", min_value=18, max_value=75, value=35)

        sex = st.sidebar.selectbox("Sex", ["male", "female"])

        job = st.sidebar.selectbox(
            "Job (0 = unskilled, 3 = highly skilled)",
            options=[0, 1, 2, 3],
            index=1,
        )

        housing = st.sidebar.selectbox("Housing", ["own", "rent", "free"])

        saving_accounts = st.sidebar.selectbox(
            "Saving accounts",
            ["little", "moderate", "quite rich", "rich", "No_Account"],
            index=0,
        )

        checking_account = st.sidebar.selectbox(
            "Checking account",
            ["<0", "0-200", ">200", "No_Account"],
            index=3,
        )

        credit_amount = st.sidebar.number_input(
            "Credit amount",
            min_value=0,
            max_value=20000,
            value=1500,
            step=50,
        )

        duration = st.sidebar.slider(
            "Duration (months)", min_value=4, max_value=72, value=24
        )

        purpose = st.sidebar.selectbox(
            "Purpose",
            [
                "car",
                "furniture/equipment",
                "radio/TV",
                "education",
                "business",
                "domestic appliances",
                "repairs",
                "vacation/others",
            ],
        )

        # Let user choose threshold for classifying as "bad"
        threshold = st.slider(
            "Decision threshold for BAD credit (class 1)",
            min_value=0.1,
            max_value=0.9,
            value=0.5,
            step=0.05,
            help="If predicted probability of bad credit is above this, "
                 "the applicant is classified as BAD (1).",
        )

        if st.button("Predict credit risk"):
            # Build a single-row DF in original format
            input_row = {
                "Age": age,
                "Sex": sex,
                "Job": job,
                "Housing": housing,
                "Saving accounts": saving_accounts,
                "Checking account": checking_account,
                "Credit amount": credit_amount,
                "Duration": duration,
                "Purpose": purpose,
            }
            input_df = pd.DataFrame([input_row])

            # Encode with same pipeline as training
            X_input = encode_for_model(input_df, feature_columns)

            proba_bad = model.predict_proba(X_input)[0, 1]

            # Use user-defined threshold instead of hard-coded 0.5
            pred_label = int(proba_bad >= threshold)

            st.subheader("Prediction Result")
            st.write(f"**Predicted probability of BAD credit (class 1):** {proba_bad:.2%}")
            st.write(f"**Decision threshold:** {threshold:.2f}")

            if pred_label == 1:
                st.error("Final classification: **BAD credit risk** (1)")
            else:
                st.success("Final classification: **GOOD credit risk** (0)")

            st.caption("Note: 1 = bad credit, 0 = good credit. Threshold is adjustable above.")



if __name__ == "__main__":
    main()
