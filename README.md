# 💳 Credit Scoring Prediction — Machine Learning Project

A complete end-to-end Machine Learning project that predicts whether a loan
applicant is **Creditworthy** or a **High Risk Customer**, based on personal
and financial information. Built for the **CodeAlpha Machine Learning
Internship**.

---

## 📌 Project Overview

This project uses the `credit_risk_dataset.csv` dataset to build a binary
classification model that predicts `loan_status`:

- **0** → Non-Default (Creditworthy)
- **1** → Default (High Risk)

The project covers the full ML lifecycle: data analysis, cleaning, feature
engineering, model training & comparison, evaluation, and deployment via an
interactive **Streamlit** web application.

---

## 📂 Project Structure

```
credit_risk_project/
│
├── data/
│   └── credit_risk_dataset.csv     # Dataset
│
├── notebook/
│   └── Credit_Scoring_Prediction.ipynb   # Full EDA + model training notebook
│
├── model/
│   ├── model.pkl                   # Best trained model (saved via joblib)
│   ├── scaler.pkl                  # StandardScaler for numeric features
│   ├── label_encoders.pkl          # LabelEncoders for categorical features
│   ├── feature_names.pkl           # Ordered list of model input features
│   ├── model_info.pkl              # Best model name + scaling flag
│   └── model_comparison.csv        # Performance comparison table
│
├── plots/                           # EDA & evaluation visualizations
│
├── train_model.py                  # End-to-end training script
├── app.py                          # Streamlit web application
├── requirements.txt                # Project dependencies
└── README.md                       # Project documentation
```

---

## 📊 Dataset Description

| Column | Description |
|---|---|
| `person_age` | Age of the applicant |
| `person_income` | Annual income |
| `person_home_ownership` | Home ownership status (RENT, OWN, MORTGAGE, OTHER) |
| `person_emp_length` | Employment length in years |
| `loan_intent` | Purpose of the loan |
| `loan_grade` | Loan grade (A–G) |
| `loan_amnt` | Loan amount requested |
| `loan_int_rate` | Loan interest rate |
| `loan_status` | Target variable: 0 = Non-Default, 1 = Default |
| `loan_percent_income` | Loan amount as a percentage of income |
| `cb_person_default_on_file` | Previous default on record (Y/N) |
| `cb_person_cred_hist_length` | Length of credit history in years |

---

## 🔍 Workflow Summary

1. **Data Loading & Analysis** – Inspect shape, types, statistics.
2. **Exploratory Data Analysis (EDA)** – Distribution plots, correlation
   heatmap, target balance, categorical vs target analysis.
3. **Missing Value Handling** – Median imputation for `person_emp_length`
   and grade-grouped median imputation for `loan_int_rate`.
4. **Outlier Handling** – Removed unrealistic ages (>80), employment
   lengths (>47 years), and extreme income outliers (99.9th percentile cap).
5. **Feature Engineering** – Added `loan_to_income_ratio`, `age_group`, and
   `income_group`.
6. **Encoding** – Label Encoding applied to all categorical features.
7. **Train/Test Split** – 80/20 split with stratification; `StandardScaler`
   applied for scale-sensitive models.
8. **Model Training** – Logistic Regression, Decision Tree, Random Forest.
9. **Evaluation** – Accuracy, Precision, Recall, F1-Score, ROC-AUC,
   Confusion Matrix, Classification Report, ROC Curves.
10. **Feature Importance** – Visualized using the Random Forest model.
11. **Model Selection** – Best model chosen based on highest ROC-AUC score.
12. **Model Saving** – Saved using `joblib` for deployment.
13. **Deployment** – Interactive Streamlit web app for real-time predictions.

---

## 🏆 Model Performance (Sample Results)

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---|---|---|---|---|
| **Random Forest** | **0.927** | **0.969** | 0.688 | 0.804 | **0.929** |
| Decision Tree | 0.923 | 0.927 | 0.702 | 0.799 | 0.902 |
| Logistic Regression | 0.851 | 0.755 | 0.471 | 0.580 | 0.856 |

**Best Model:** Random Forest (selected based on ROC-AUC score)

> Exact numbers may vary slightly depending on dataset version and random seed.

---

## 🚀 How to Run This Project in VS Code

### Step 1: Clone / Download the Project
Place all project files in a folder, e.g. `credit_risk_project/`.

### Step 2: Create a Virtual Environment (Recommended)
```bash
python -m venv venv
```

Activate it:
- **Windows:** `venv\Scripts\activate`
- **Mac/Linux:** `source venv/bin/activate`

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Make Sure Dataset is in Place
Ensure `credit_risk_dataset.csv` is inside the `data/` folder:
```
data/credit_risk_dataset.csv
```

### Step 5: Train the Model
Run the training script — this performs EDA, cleaning, feature engineering,
trains all 3 models, evaluates them, and saves the best model:

```bash
python train_model.py
```

This generates:
- `model/model.pkl`, `model/scaler.pkl`, `model/label_encoders.pkl`,
  `model/feature_names.pkl`, `model/model_info.pkl`
- `model/model_comparison.csv`
- Visualization plots inside `plots/`

### Step 6 (Optional): Explore the Notebook
Open `notebook/Credit_Scoring_Prediction.ipynb` in VS Code or Jupyter to
walk through the full analysis step-by-step.

### Step 7: Launch the Streamlit App
```bash
streamlit run app.py
```

The app will open automatically in your browser at `http://localhost:8501`.

---

## 🖥️ Streamlit App Features

- Modern, card-based UI with custom styling
- Input fields for all applicant features (age, income, loan details, etc.)
- Real-time **Predict** button
- Clear result display:
  - ✅ **Creditworthy Customer**
  - ⚠️ **High Risk Customer**
- Prediction probability / confidence score with progress bar
- Input validation and error handling
- Sidebar with project description and model performance comparison
- Expandable "About this Project" and "Input Summary" sections

---

## 🛠️ Technologies Used

- **Python 3.10+**
- **Pandas / NumPy** – Data manipulation
- **Matplotlib / Seaborn** – Visualization
- **Scikit-learn** – Machine learning models & preprocessing
- **Joblib** – Model persistence
- **Streamlit** – Web application deployment

---

## ⚠️ Disclaimer

This project is built for **educational purposes** as part of the CodeAlpha
Machine Learning Internship. Predictions made by this application should
**not** be used for real-world lending or financial decisions.

---

## 👤 Author

Submitted as part of the **CodeAlpha Machine Learning Internship** program.
