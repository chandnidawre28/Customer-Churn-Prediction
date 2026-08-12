import streamlit as st
import pandas as pd
import joblib
import os


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown(
    """
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1250px;
}

.section-title {
    font-size: 25px;
    font-weight: 700;
    margin-top: 25px;
    margin-bottom: 20px;
}

.risk-high {
    padding: 25px;
    border-radius: 15px;
    background-color: #fee2e2;
    border: 2px solid #ef4444;
    text-align: center;
    margin-top: 20px;
    margin-bottom: 20px;
}

.risk-medium {
    padding: 25px;
    border-radius: 15px;
    background-color: #fef3c7;
    border: 2px solid #f59e0b;
    text-align: center;
    margin-top: 20px;
    margin-bottom: 20px;
}

.risk-low {
    padding: 25px;
    border-radius: 15px;
    background-color: #dcfce7;
    border: 2px solid #22c55e;
    text-align: center;
    margin-top: 20px;
    margin-bottom: 20px;
}

</style>
""",
    unsafe_allow_html=True
)


# =========================================================
# MODEL PATHS
# =========================================================

MODEL_PATH = "model/churn_model.pkl"
INFO_PATH = "model/model_info.pkl"


# =========================================================
# LOAD MODEL
# =========================================================

@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):
        return None, None

    model = joblib.load(MODEL_PATH)

    model_info = {}

    if os.path.exists(INFO_PATH):
        model_info = joblib.load(INFO_PATH)

    return model, model_info


model, model_info = load_model()


# =========================================================
# MODEL CHECK
# =========================================================

if model is None:

    st.error(
        "⚠️ Model not found. Please make sure "
        "`model/churn_model.pkl` exists inside the `model` folder."
    )

    st.stop()


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.title("📊 Churn AI")

    st.markdown("---")

    page = st.radio(
        "Navigation",
        [
            "🏠 Prediction",
            "📈 Risk Analysis",
            "ℹ️ About Model"
        ]
    )

    st.markdown("---")


# =========================================================
# PREDICTION PAGE
# =========================================================

if page == "🏠 Prediction":

    # =====================================================
    # TITLE
    # =====================================================

    st.title("📊 Customer Churn Prediction")

    st.write(
        "Enter customer information to predict churn risk."
    )


    # =====================================================
    # CUSTOMER PROFILE
    # =====================================================

    st.markdown(
        '<div class="section-title">👤 Customer Profile</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)


    with col1:

        gender = st.selectbox(
            "Gender",
            [
                "Female",
                "Male"
            ]
        )


    with col2:

        senior_citizen = st.selectbox(
            "Senior Citizen",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )


    with col3:

        partner = st.selectbox(
            "Partner",
            [
                "Yes",
                "No"
            ]
        )


    col1, col2, col3 = st.columns(3)


    with col1:

        dependents = st.selectbox(
            "Dependents",
            [
                "Yes",
                "No"
            ]
        )


    with col2:

        tenure = st.number_input(
            "Tenure (months)",
            min_value=0,
            max_value=100,
            value=12,
            step=1
        )


    with col3:

        phone_service = st.selectbox(
            "Phone Service",
            [
                "Yes",
                "No"
            ]
        )


    # =====================================================
    # MODEL-REQUIRED FEATURES
    # =====================================================
    #
    # These fields are not displayed in the interface.
    # They are required because the current trained model
    # expects them.
    # =====================================================

    multiple_lines = "No"
    internet_service = "DSL"
    online_security = "No"
    online_backup = "No"
    device_protection = "No"
    tech_support = "No"
    streaming_tv = "No"
    streaming_movies = "No"


    # =====================================================
    # CONTRACT & BILLING
    # =====================================================

    st.markdown(
        '<div class="section-title">💳 Contract & Billing</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)


    with col1:

        contract = st.selectbox(
            "Contract",
            [
                "Month-to-month",
                "One year",
                "Two year"
            ]
        )


    with col2:

        paperless_billing = st.selectbox(
            "Paperless Billing",
            [
                "Yes",
                "No"
            ]
        )


    with col3:

        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )


    # =====================================================
    # FINANCIAL INFORMATION
    # =====================================================

    st.markdown(
        '<div class="section-title">💰 Financial Information</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)


    with col1:

        monthly_charges = st.number_input(
            "Monthly Charges ($)",
            min_value=0.0,
            max_value=200.0,
            value=70.50,
            step=0.50
        )


    with col2:

        total_charges = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            max_value=10000.0,
            value=800.00,
            step=10.00
        )


    # =====================================================
    # PREDICT BUTTON
    # =====================================================

    st.markdown("---")

    predict_button = st.button(
        "🔮 Predict Churn Risk",
        use_container_width=True,
        type="primary"
    )


    # =====================================================
    # PREDICTION
    # =====================================================

    if predict_button:

        # =================================================
        # FEATURE ENGINEERING
        # =================================================

        if tenure <= 12:

            tenure_group = "0-12 Months"

        elif tenure <= 24:

            tenure_group = "13-24 Months"

        elif tenure <= 48:

            tenure_group = "25-48 Months"

        else:

            tenure_group = "49+ Months"


        if monthly_charges < 40:

            monthly_charge_category = "Low"

        elif monthly_charges < 80:

            monthly_charge_category = "Medium"

        else:

            monthly_charge_category = "High"


        # =================================================
        # CREATE MODEL INPUT
        # =================================================

        input_data = pd.DataFrame({

            "gender": [gender],

            "SeniorCitizen": [senior_citizen],

            "Partner": [partner],

            "Dependents": [dependents],

            "tenure": [tenure],

            "PhoneService": [phone_service],

            "MultipleLines": [multiple_lines],

            "InternetService": [internet_service],

            "OnlineSecurity": [online_security],

            "OnlineBackup": [online_backup],

            "DeviceProtection": [device_protection],

            "TechSupport": [tech_support],

            "StreamingTV": [streaming_tv],

            "StreamingMovies": [streaming_movies],

            "Contract": [contract],

            "PaperlessBilling": [paperless_billing],

            "PaymentMethod": [payment_method],

            "MonthlyCharges": [monthly_charges],

            "TotalCharges": [total_charges],

            "TenureGroup": [tenure_group],

            "MonthlyChargeCategory": [monthly_charge_category]

        })


        # =================================================
        # PREDICT
        # =================================================

        try:

            prediction = model.predict(
                input_data
            )[0]

            probability = model.predict_proba(
                input_data
            )[0][1]

            probability_percent = probability * 100

        except Exception as e:

            st.error("❌ Prediction failed.")

            st.exception(e)

            st.stop()


        # =================================================
        # RESULT
        # =================================================

        st.markdown("---")

        st.markdown(
            '<div class="section-title">🎯 Prediction Result</div>',
            unsafe_allow_html=True
        )


        # =================================================
        # RISK LEVEL
        # =================================================

        if probability_percent >= 70:

            risk_level = "High"

        elif probability_percent >= 40:

            risk_level = "Medium"

        else:

            risk_level = "Low"


        if prediction == 1:

            prediction_text = "Likely to Churn"

        else:

            prediction_text = "Likely to Stay"


        # =================================================
        # METRICS
        # =================================================

        col1, col2, col3 = st.columns(3)


        with col1:

            st.metric(
                "Churn Probability",
                f"{probability_percent:.2f}%"
            )


        with col2:

            st.metric(
                "Risk Level",
                risk_level
            )


        with col3:

            st.metric(
                "Prediction",
                prediction_text
            )


        # =================================================
        # RISK MESSAGE
        # =================================================

        if probability_percent >= 70:

            st.markdown(
                f"""
<div class="risk-high">

<h2>🔴 High Churn Risk</h2>

<p>
This customer has a predicted churn probability
of <b>{probability_percent:.2f}%</b>.
</p>

<p>
Immediate retention action is recommended.
</p>

</div>
""",
                unsafe_allow_html=True
            )


        elif probability_percent >= 40:

            st.markdown(
                f"""
<div class="risk-medium">

<h2>🟡 Medium Churn Risk</h2>

<p>
This customer has a predicted churn probability
of <b>{probability_percent:.2f}%</b>.
</p>

<p>
Consider additional customer engagement.
</p>

</div>
""",
                unsafe_allow_html=True
            )


        else:

            st.markdown(
                f"""
<div class="risk-low">

<h2>🟢 Low Churn Risk</h2>

<p>
This customer has a predicted churn probability
of <b>{probability_percent:.2f}%</b>.
</p>

<p>
The customer is currently less likely to churn.
</p>

</div>
""",
                unsafe_allow_html=True
            )


        # =================================================
        # PROBABILITY
        # =================================================

        st.subheader("Churn Probability")

        st.progress(
            min(int(probability_percent), 100)
        )


        # =================================================
        # RETENTION RECOMMENDATIONS
        # =================================================

        if prediction == 1:

            st.subheader(
                "💡 Recommended Retention Actions"
            )

            recommendations = []


            if contract == "Month-to-month":

                recommendations.append(
                    "Offer a discounted long-term contract."
                )


            if monthly_charges > 80:

                recommendations.append(
                    "Review the customer's monthly charges and offer a suitable plan."
                )


            if tenure < 12:

                recommendations.append(
                    "Provide an early-stage loyalty incentive."
                )


            if payment_method == "Electronic check":

                recommendations.append(
                    "Consider promoting automatic payment options."
                )


            if paperless_billing == "Yes":

                recommendations.append(
                    "Provide personalized billing or loyalty benefits."
                )


            if not recommendations:

                recommendations.append(
                    "Offer a personalized retention discount or loyalty benefit."
                )


            for recommendation in recommendations:

                st.write(
                    "• " + recommendation
                )


# =========================================================
# RISK ANALYSIS PAGE
# =========================================================

elif page == "📈 Risk Analysis":

    st.title("📈 Customer Risk Analysis")

    st.write(
        "Understand the risk categories used by the prediction system."
    )

    st.markdown("---")


    col1, col2, col3 = st.columns(3)


    with col1:

        st.metric(
            "🟢 Low Risk",
            "< 40%"
        )


    with col2:

        st.metric(
            "🟡 Medium Risk",
            "40% – 70%"
        )


    with col3:

        st.metric(
            "🔴 High Risk",
            "> 70%"
        )


    st.markdown("---")


    st.subheader("Risk Interpretation")

    st.write(
        """
**Low Risk**

Customer has a relatively low predicted probability of churn.

**Medium Risk**

Customer may require additional engagement or monitoring.

**High Risk**

Customer has a high predicted probability of churn and may benefit
from immediate retention actions.
"""
    )


# =========================================================
# ABOUT MODEL PAGE
# =========================================================

elif page == "ℹ️ About Model":

    st.title("ℹ️ About the Model")

    st.write(
        "This application uses a machine learning pipeline trained "
        "on the Telco Customer Churn dataset."
    )


    st.subheader("🤖 Models Evaluated")

    st.write(
        """
• Logistic Regression

• Decision Tree

• Random Forest
"""
    )


    st.subheader("⚙️ Data Preprocessing")

    st.write(
        """
Numerical features are standardized using StandardScaler.

Categorical features are transformed using OneHotEncoder.

The preprocessing and machine learning model are combined
inside a Scikit-learn Pipeline.
"""
    )


    st.subheader("🛠️ Feature Engineering")

    st.write(
        """
Two additional features were created:

• TenureGroup

• MonthlyChargeCategory
"""
    )


    st.subheader("🏆 Model Selection")

    st.write(
        "The best model is selected according to ROC-AUC performance."
    )


    if model_info:

        model_name = model_info.get(
            "model_name",
            "Best performing model"
        )

        st.success(
            f"Selected Model: {model_name}"
        )


        features = model_info.get(
            "features",
            []
        )


        if features:

            st.subheader("📋 Model Features")

            st.write(
                ", ".join(features)
            )