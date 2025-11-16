# Credit Risk Modeling with SMOTE, XGBoost & Streamlit

This project builds an end-to-end **credit risk prediction** pipeline using the German Credit dataset (Kaggle).  
It includes:

- Exploratory Data Analysis (EDA) in a Jupyter notebook  
- Feature engineering & one-hot encoding  
- Handling class imbalance with **SMOTE** (without data leakage)  
- Hyperparameter-tuned **RandomForest** and **XGBoost** models  
- A soft-voting **ensemble**  
- A **Streamlit** web app for interactive credit scoring

---

## Problem Overview

Financial institutions need to decide whether a loan applicant is a **good** or **bad** credit risk.

We frame this as a binary classification problem:

- `0` → **good** credit risk  
- `1` → **bad** credit risk  

The model outputs the **probability of bad credit** for each applicant, plus a final class prediction.

---

## Dataset

- Source: **German Credit Data** from Kaggle  
- Size: 1,000 observations  
- Target column: `Risk` (`good` / `bad`)

Example features used:

- Numerical: `Age`, `Credit amount`, `Duration`
- Categorical: `Sex`, `Housing`, `Saving accounts`, `Checking account`, `Purpose`

> ⚠️ **Note:** The raw CSV is **not** tracked in this repository to respect Kaggle’s terms of use.  
> Download the dataset from Kaggle and place it in the project root as:
>
> ```text
> german_credit_data.csv
> ```

---

## Modeling Approach

### 1. Feature Engineering

In `train_credit_model.py`:

- `Credit_per_month = Credit amount / Duration`
- `Age_bin` = binned age categories (18–25, 25–35, 35–50, 50–75)

### 2. Encoding

- Categorical variables (`Sex`, `Housing`, `Saving accounts`, `Checking account`, `Purpose`) are one-hot encoded using `pd.get_dummies` with `drop_first=False`.
- Target encoding:
  - `good` → `0`
  - `bad` → `1`

### 3. Handling Class Imbalance

The dataset is imbalanced (~70% good vs ~30% bad). To handle this safely:

1. Split the data into **train** and **test** sets.
2. Apply **SMOTE** only on the **training** set.
3. Train models on the resampled training data.
4. Evaluate on the untouched test set.

This avoids **data leakage**.

### 4. Models & Hyperparameter Tuning

The script trains and tunes:

- **RandomForestClassifier**
  - Tuned with `RandomizedSearchCV` using ROC AUC as the scoring metric.
- **XGBClassifier**
  - Tuned with `RandomizedSearchCV` using ROC AUC as the scoring metric.
- **Soft Voting Ensemble**
  - Combines the tuned RandomForest and XGBoost models (`VotingClassifier` with `voting="soft"`).

The model with the best ROC AUC on the test set is selected, retrained on the **full data with SMOTE**, and saved for deployment.

Saved artifacts:

- `best_credit_model.pkl` – final trained model  
- `feature_columns.pkl` – list of feature names used by the model  

---

## Model Performance (Full-data Sanity Check)

On the full dataset (sanity check):

```text
Accuracy: ~0.92

Class 0 (good):
- Precision: 0.93
- Recall:    0.95
- F1-score:  0.94

Class 1 (bad):
- Precision: 0.88
- Recall:    0.83
- F1-score:  0.86
