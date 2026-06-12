"""
==================================================================
 CREDIT SCORING PREDICTION - STREAMLIT WEB APPLICATION
 CodeAlpha Machine Learning Internship Project
==================================================================
Run with: streamlit run app.py
==================================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ------------------------------------------------------------------
# PAGE CONFIGURATION
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Credit Scoring Prediction",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------------------------------------------------------
# CUSTOM CSS FOR A MODERN, ATTRACTIVE UI
# ------------------------------------------------------------------
st.markdown("""
<style>
    .main-header {
        font-size: 2.6rem;
        font-weight: 800;
        color: #1f4e79;
        text-align: center;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.1rem;
        text-align: center;
        color: #555;
        margin-bottom: 1.5rem;
    }
    .result-box-good {
        background-color: #d4edda;
        border: 2px solid #28a745;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
    }
    .result-box-bad {
        background-color: #f8d7da;
        border: 2px solid #dc3545;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
    }
    .result-title-good {
        color: #155724;
        font-size: 1.8rem;
        font-weight: 700;
    }
    .result-title-bad {
        color: #721c24;
        font-size: 1.8rem;
        font-weight: 700;
    }
    .metric-card {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
    .section-title {
        font-size: 1.3rem;
        font-weight: 700;
        color: #1f4e79;
        margin-top: 1rem;
        border-bottom: 2px solid #1f4e79;
        padding-bottom: 0.3rem;
    }
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------
# LOAD MODEL ARTIFACTS
# ------------------------------------------------------------------
MODEL_DIR = "model"

@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join(MODEL_DIR, "model.pkl"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    label_encoders = joblib.load(os.path.join(MODEL_DIR, "label_encoders.pkl"))
    feature_names = joblib.load(os.path.join(MODEL_DIR, "feature_names.pkl"))
    model_info = joblib.load(os.path.join(MODEL_DIR, "model_info.pkl"))
    return model, scaler, label_encoders, feature_names, model_info

try:
    model, scaler, label_encoders, feature_names, model_info = load_artifacts()
    artifacts_loaded = True
except Exception as e:
    artifacts_loaded = False
    load_error = str(e)

# ------------------------------------------------------------------
# HEADER
# ------------------------------------------------------------------
st.markdown('<div class="main-header">💳 Credit Scoring Prediction System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">AI-powered loan default risk assessment using Machine Learning</div>', unsafe_allow_html=True)

if not artifacts_loaded:
    st.error(
        f"⚠️ Model files not found or failed to load.\n\n"
        f"Error: {load_error}\n\n"
        f"Please run `python train_model.py` first to generate the model files "
        f"inside the 'model/' directory."
    )
    st.stop()

# ------------------------------------------------------------------
# SIDEBAR - PROJECT & MODEL INFORMATION
# ------------------------------------------------------------------
with st.sidebar:
    st.header("📊 Project Information")
    st.markdown("""
    **Project:** Credit Scoring Prediction  
    **Internship:** CodeAlpha Machine Learning Internship  

    This application predicts whether a loan applicant is likely to be a
    **Creditworthy Customer** or a **High Risk Customer** based on personal
    and financial information.
    """)

    st.markdown("---")
    st.header("🤖 Model Information")
    st.markdown(f"""
    - **Best Model:** {model_info['best_model_name']}
    - **Algorithm Type:** Supervised Classification
    - **Target Variable:** Loan Status (0 = Non-Default, 1 = Default)
    - **Models Compared:** Logistic Regression, Decision Tree, Random Forest
    """)

    if os.path.exists(os.path.join(MODEL_DIR, "model_comparison.csv")):
        st.markdown("**Performance Comparison:**")
        comp_df = pd.read_csv(os.path.join(MODEL_DIR, "model_comparison.csv"), index_col=0)
        st.dataframe(comp_df.round(3), use_container_width=True)

    st.markdown("---")
    st.info("Fill in the applicant details on the right and click **Predict** to assess credit risk.")

# ------------------------------------------------------------------
# INPUT FORM
# ------------------------------------------------------------------
st.markdown('<div class="section-title">📝 Applicant Information</div>', unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    person_age = st.number_input("Age (years)", min_value=18, max_value=100, value=30, step=1)
    person_income = st.number_input("Annual Income ($)", min_value=1000, max_value=1000000, value=50000, step=1000)
    person_emp_length = st.number_input("Employment Length (years)", min_value=0.0, max_value=50.0, value=5.0, step=0.5)
    cb_person_cred_hist_length = st.number_input("Credit History Length (years)", min_value=0, max_value=50, value=5, step=1)

with col2:
    person_home_ownership = st.selectbox(
        "Home Ownership", options=list(label_encoders["person_home_ownership"].classes_)
    )
    loan_intent = st.selectbox(
        "Loan Intent (Purpose)", options=list(label_encoders["loan_intent"].classes_)
    )
    loan_grade = st.selectbox(
        "Loan Grade", options=list(label_encoders["loan_grade"].classes_)
    )
    cb_person_default_on_file = st.selectbox(
        "Previous Default on File?", options=list(label_encoders["cb_person_default_on_file"].classes_)
    )

with col3:
    loan_amnt = st.number_input("Loan Amount ($)", min_value=500, max_value=50000, value=10000, step=500)
    loan_int_rate = st.number_input("Loan Interest Rate (%)", min_value=0.0, max_value=30.0, value=11.0, step=0.1)
    loan_percent_income = st.number_input(
        "Loan as % of Income (0 - 1)", min_value=0.0, max_value=1.0, value=0.2, step=0.01,
        help="Loan amount divided by annual income, e.g. 0.2 = 20% of income"
    )

st.markdown("---")
predict_btn = st.button("🔍 Predict Credit Risk", use_container_width=True, type="primary")

# ------------------------------------------------------------------
# PREDICTION LOGIC
# ------------------------------------------------------------------
if predict_btn:

    # -------------------- INPUT VALIDATION --------------------
    errors = []
    if person_income <= 0:
        errors.append("Annual income must be greater than 0.")
    if loan_amnt <= 0:
        errors.append("Loan amount must be greater than 0.")
    if person_age < 18:
        errors.append("Applicant age must be at least 18.")
    if person_emp_length > (person_age - 14):
        errors.append("Employment length cannot realistically exceed (age - 14) years.")
    if cb_person_cred_hist_length > (person_age - 15):
        errors.append("Credit history length cannot realistically exceed (age - 15) years.")

    if errors:
        for err in errors:
            st.error(f"❌ {err}")
    else:
        try:
            # -------------------- FEATURE ENGINEERING --------------------
            loan_to_income_ratio = loan_amnt / person_income

            # Age group binning (same logic as training)
            if person_age <= 25:
                age_group = "Young"
            elif person_age <= 35:
                age_group = "Adult"
            elif person_age <= 50:
                age_group = "Middle_Age"
            else:
                age_group = "Senior"

            # Income group binning (same logic as training)
            if person_income <= 30000:
                income_group = "Low"
            elif person_income <= 60000:
                income_group = "Medium"
            elif person_income <= 100000:
                income_group = "High"
            else:
                income_group = "Very_High"

            # -------------------- ENCODING --------------------
            input_dict = {
                "person_age": person_age,
                "person_income": person_income,
                "person_home_ownership": label_encoders["person_home_ownership"].transform([person_home_ownership])[0],
                "person_emp_length": person_emp_length,
                "loan_intent": label_encoders["loan_intent"].transform([loan_intent])[0],
                "loan_grade": label_encoders["loan_grade"].transform([loan_grade])[0],
                "loan_amnt": loan_amnt,
                "loan_int_rate": loan_int_rate,
                "loan_percent_income": loan_percent_income,
                "cb_person_default_on_file": label_encoders["cb_person_default_on_file"].transform([cb_person_default_on_file])[0],
                "cb_person_cred_hist_length": cb_person_cred_hist_length,
                "loan_to_income_ratio": loan_to_income_ratio,
                "age_group": label_encoders["age_group"].transform([age_group])[0],
                "income_group": label_encoders["income_group"].transform([income_group])[0],
            }

            # Build dataframe in the exact column order used during training
            input_df = pd.DataFrame([input_dict])[feature_names]

            # -------------------- SCALING (if required by model) --------------------
            if model_info["needs_scaling"]:
                input_for_model = scaler.transform(input_df)
            else:
                input_for_model = input_df

            # -------------------- PREDICTION --------------------
            prediction = model.predict(input_for_model)[0]
            probability = model.predict_proba(input_for_model)[0]

            prob_default = probability[1]
            prob_creditworthy = probability[0]

            # -------------------- DISPLAY RESULT --------------------
            st.markdown('<div class="section-title">📋 Prediction Result</div>', unsafe_allow_html=True)

            result_col, prob_col = st.columns([1.3, 1])

            with result_col:
                if prediction == 0:
                    st.markdown(f"""
                    <div class="result-box-good">
                        <div class="result-title-good">✅ Creditworthy Customer</div>
                        <p style="margin-top:0.5rem; color:#155724;">
                            This applicant is predicted to be a <b>low credit risk</b>
                            and is likely to repay the loan successfully.
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="result-box-bad">
                        <div class="result-title-bad">⚠️ High Risk Customer</div>
                        <p style="margin-top:0.5rem; color:#721c24;">
                            This applicant is predicted to be a <b>high credit risk</b>
                            and may default on the loan.
                        </p>
                    </div>
                    """, unsafe_allow_html=True)

            with prob_col:
                st.metric("Probability of Creditworthy", f"{prob_creditworthy*100:.2f}%")
                st.metric("Probability of Default (High Risk)", f"{prob_default*100:.2f}%")
                st.progress(float(prob_default))

            # -------------------- ADDITIONAL DETAILS --------------------
            with st.expander("🔎 View Input Summary & Engineered Features"):
                summary_df = pd.DataFrame({
                    "Feature": [
                        "Age", "Annual Income", "Home Ownership", "Employment Length",
                        "Loan Intent", "Loan Grade", "Loan Amount", "Interest Rate (%)",
                        "Loan % of Income", "Previous Default on File",
                        "Credit History Length", "Loan-to-Income Ratio (engineered)",
                        "Age Group (engineered)", "Income Group (engineered)"
                    ],
                    "Value": [
                        person_age, f"${person_income:,.0f}", person_home_ownership, person_emp_length,
                        loan_intent, loan_grade, f"${loan_amnt:,.0f}", loan_int_rate,
                        loan_percent_income, cb_person_default_on_file,
                        cb_person_cred_hist_length, f"{loan_to_income_ratio:.3f}",
                        age_group, income_group
                    ]
                })
                st.dataframe(summary_df, use_container_width=True, hide_index=True)

        except Exception as e:
            st.error(f"❌ An error occurred during prediction: {e}")

# ------------------------------------------------------------------
# FOOTER / PROJECT DESCRIPTION
# ------------------------------------------------------------------
st.markdown("---")
with st.expander("ℹ️ About this Project"):
    st.markdown("""
    ### Credit Scoring Prediction
    This project predicts the likelihood of a loan applicant defaulting on
    their loan, based on demographic and financial data, using supervised
    machine learning classification models.

    **Pipeline Steps:**
    1. Data loading and exploratory data analysis (EDA)
    2. Missing value imputation and outlier removal
    3. Feature engineering (loan-to-income ratio, age/income groups)
    4. Label encoding of categorical variables
    5. Train/test split with feature scaling
    6. Training and comparing Logistic Regression, Decision Tree, and Random Forest
    7. Evaluation using Accuracy, Precision, Recall, F1-Score, and ROC-AUC
    8. Selecting the best model based on ROC-AUC score
    9. Deployment via this Streamlit web application

    **Disclaimer:** This is an educational project built for the CodeAlpha
    Machine Learning Internship. Predictions should not be used for real
    financial or lending decisions.
    """)

st.markdown(
    "<p style='text-align:center; color:#999;'>Built with ❤️ using Python, Scikit-learn & Streamlit | CodeAlpha ML Internship</p>",
    unsafe_allow_html=True
)
