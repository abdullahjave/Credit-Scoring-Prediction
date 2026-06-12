"""
==================================================================
 CREDIT SCORING PREDICTION - MODEL TRAINING SCRIPT
 CodeAlpha Machine Learning Internship Project
==================================================================
This script performs the complete ML pipeline:
 1. Load Data
 2. EDA (summary stats, missing values, outliers)
 3. Data Cleaning (missing values + outlier handling)
 4. Feature Engineering
 5. Encoding categorical variables
 6. Train/Test Split + Scaling
 7. Train Logistic Regression, Decision Tree, Random Forest
 8. Evaluate with Accuracy, Precision, Recall, F1, ROC-AUC
 9. Confusion Matrix + Classification Report
 10. Feature Importance plot
 11. Select best model & save as model.pkl
==================================================================
"""
import matplotlib
matplotlib.use("Agg")
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")

# ------------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------------
print("Step 1: Loading dataset...")
df = pd.read_csv("data/credit_risk_dataset.csv")
print(f"Dataset shape: {df.shape}")
print(df.head())

# ------------------------------------------------------------------
# 2. BASIC EDA
# ------------------------------------------------------------------
print("\nStep 2: Exploratory Data Analysis")
print(df.info())
print(df.describe())
print("\nMissing values:\n", df.isnull().sum())
print("\nLoan Status distribution:\n", df["loan_status"].value_counts())

# Save a few EDA plots
os_makedirs = "plots"
import os
os.makedirs(os_makedirs, exist_ok=True)

plt.figure(figsize=(6, 4))
sns.countplot(x="loan_status", data=df)
plt.title("Loan Status Distribution (0 = Non-Default, 1 = Default)")
plt.savefig(f"{os_makedirs}/loan_status_distribution.png", bbox_inches="tight")
plt.close()

plt.figure(figsize=(10, 8))
sns.heatmap(df.select_dtypes(include=np.number).corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap (Numeric Features)")
plt.savefig(f"{os_makedirs}/correlation_heatmap.png", bbox_inches="tight")
plt.close()

plt.figure(figsize=(6, 4))
sns.histplot(df["person_age"], bins=30, kde=True)
plt.title("Age Distribution")
plt.savefig(f"{os_makedirs}/age_distribution.png", bbox_inches="tight")
plt.close()

plt.figure(figsize=(6, 4))
sns.histplot(df["person_income"], bins=50, kde=True)
plt.title("Income Distribution")
plt.savefig(f"{os_makedirs}/income_distribution.png", bbox_inches="tight")
plt.close()

plt.figure(figsize=(6, 4))
sns.boxplot(x="loan_status", y="loan_int_rate", data=df)
plt.title("Interest Rate vs Loan Status")
plt.savefig(f"{os_makedirs}/interest_rate_vs_status.png", bbox_inches="tight")
plt.close()

# ------------------------------------------------------------------
# 3. DATA CLEANING - MISSING VALUES & OUTLIERS
# ------------------------------------------------------------------
print("\nStep 3: Cleaning data (missing values & outliers)")

# Fill missing 'person_emp_length' with median
df["person_emp_length"] = df["person_emp_length"].fillna(df["person_emp_length"].median())

# Fill missing 'loan_int_rate' with median (grouped by loan_grade for accuracy)
df["loan_int_rate"] = df.groupby("loan_grade")["loan_int_rate"].transform(
    lambda x: x.fillna(x.median())
)
df["loan_int_rate"] = df["loan_int_rate"].fillna(df["loan_int_rate"].median())

# Remove unrealistic outliers
# Age: keep realistic range (20 - 80)
df = df[df["person_age"] <= 80]

# Employment length: cannot exceed working life realistically (cap at 47)
df = df[df["person_emp_length"] <= 47]

# Income: remove extreme outliers using a high percentile cap
income_cap = df["person_income"].quantile(0.999)
df = df[df["person_income"] <= income_cap]

print(f"Shape after cleaning: {df.shape}")
print("Missing values after cleaning:\n", df.isnull().sum().sum())

# ------------------------------------------------------------------
# 4. FEATURE ENGINEERING
# ------------------------------------------------------------------
print("\nStep 4: Feature Engineering")

# Loan to income ratio (additional engineered ratio besides given one)
df["loan_to_income_ratio"] = df["loan_amnt"] / df["person_income"]

# Age groups (binning) - helps capture non-linear age effects
df["age_group"] = pd.cut(
    df["person_age"],
    bins=[19, 25, 35, 50, 80],
    labels=["Young", "Adult", "Middle_Age", "Senior"]
)

# Income groups (binning)
df["income_group"] = pd.cut(
    df["person_income"],
    bins=[0, 30000, 60000, 100000, df["person_income"].max()],
    labels=["Low", "Medium", "High", "Very_High"]
)

print(df[["loan_to_income_ratio", "age_group", "income_group"]].head())

# ------------------------------------------------------------------
# 5. ENCODING CATEGORICAL FEATURES
# ------------------------------------------------------------------
print("\nStep 5: Encoding categorical features")

categorical_cols = [
    "person_home_ownership", "loan_intent", "loan_grade",
    "cb_person_default_on_file", "age_group", "income_group"
]

label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = df[col].astype(str)
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le
    print(f"{col} classes: {list(le.classes_)}")

# Save the encoders for use in the Streamlit app
joblib.dump(label_encoders, "model/label_encoders.pkl")

# ------------------------------------------------------------------
# 6. TRAIN / TEST SPLIT
# ------------------------------------------------------------------
print("\nStep 6: Splitting data into train/test sets")

X = df.drop("loan_status", axis=1)
y = df["loan_status"]

feature_names = list(X.columns)
print("Features used:", feature_names)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Feature Scaling (important for Logistic Regression)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

joblib.dump(scaler, "model/scaler.pkl")
joblib.dump(feature_names, "model/feature_names.pkl")

print(f"Training set: {X_train.shape}, Testing set: {X_test.shape}")

# ------------------------------------------------------------------
# 7. TRAIN MULTIPLE MODELS
# ------------------------------------------------------------------
print("\nStep 7: Training models...")

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=10, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1)
}

results = {}
trained_models = {}

for name, model in models.items():
    print(f"\nTraining {name}...")

    # Logistic Regression uses scaled data; tree-based models can use raw data
    if name == "Logistic Regression":
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_proba = model.predict_proba(X_test_scaled)[:, 1]
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)

    results[name] = {
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1 Score": f1,
        "ROC-AUC": roc_auc
    }
    trained_models[name] = model

    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print(f"ROC-AUC  : {roc_auc:.4f}")

    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Plot confusion matrix
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Non-Default", "Default"],
                yticklabels=["Non-Default", "Default"])
    plt.title(f"Confusion Matrix - {name}")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.savefig(f"plots/confusion_matrix_{name.replace(' ', '_')}.png", bbox_inches="tight")
    plt.close()

    # Plot ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - {name}")
    plt.legend()
    plt.savefig(f"plots/roc_curve_{name.replace(' ', '_')}.png", bbox_inches="tight")
    plt.close()

# ------------------------------------------------------------------
# 8. COMPARE MODEL PERFORMANCE
# ------------------------------------------------------------------
print("\nStep 8: Model Comparison")
results_df = pd.DataFrame(results).T
results_df = results_df.sort_values("ROC-AUC", ascending=False)
print(results_df)

results_df.to_csv("model/model_comparison.csv")

# Bar chart comparison
plt.figure(figsize=(10, 6))
results_df.plot(kind="bar", figsize=(10, 6))
plt.title("Model Performance Comparison")
plt.ylabel("Score")
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("plots/model_comparison.png", bbox_inches="tight")
plt.close()

# ------------------------------------------------------------------
# 9. FEATURE IMPORTANCE (Random Forest)
# ------------------------------------------------------------------
print("\nStep 9: Feature Importance (Random Forest)")

rf_model = trained_models["Random Forest"]
importances = pd.Series(rf_model.feature_importances_, index=feature_names)
importances = importances.sort_values(ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x=importances.values, y=importances.index)
plt.title("Feature Importance - Random Forest")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("plots/feature_importance.png", bbox_inches="tight")
plt.close()

print(importances)

# ------------------------------------------------------------------
# 10. SELECT BEST MODEL & SAVE
# ------------------------------------------------------------------
print("\nStep 10: Selecting and saving best model")

best_model_name = results_df.index[0]
best_model = trained_models[best_model_name]
print(f"Best Model: {best_model_name}")
print(results_df.loc[best_model_name])

# Save whether the best model needs scaled input
needs_scaling = (best_model_name == "Logistic Regression")

joblib.dump(best_model, "model/model.pkl")
joblib.dump({"best_model_name": best_model_name, "needs_scaling": needs_scaling},
             "model/model_info.pkl")

print("\nModel, scaler, encoders, and feature names saved to 'model/' directory.")
print("Training pipeline completed successfully!")
