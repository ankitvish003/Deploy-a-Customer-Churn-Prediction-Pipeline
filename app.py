import pandas as pd
import streamlit as st

from train import train

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📉")


@st.cache_resource
def get_model():
    return train()


model, metrics = get_model()

st.title("📉 Customer Churn Prediction")
st.caption(f"Model: {metrics['model']} | ROC-AUC: {metrics['roc_auc']} | Accuracy: {metrics['accuracy']}")

tenure = st.slider("Tenure (months)", 1, 72, 12)
monthly = st.slider("Monthly charges", 20.0, 120.0, 70.0)
contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
payment = st.selectbox("Payment method", ["Electronic check", "Mailed check",
                       "Bank transfer (automatic)", "Credit card (automatic)"])
support = st.radio("Tech support", ["Yes", "No"], horizontal=True)

if st.button("Predict", type="primary"):
    row = pd.DataFrame([{
        "tenure": tenure, "MonthlyCharges": monthly, "TotalCharges": tenure * monthly,
        "Contract": contract, "InternetService": internet,
        "PaymentMethod": payment, "TechSupport": support,
    }])
    p = model.predict_proba(row)[0, 1]
    st.metric("Churn probability", f"{p:.1%}")
    st.progress(float(p))
    if p >= 0.5:
        st.error("High risk: customer may leave.")
    else:
        st.success("Low risk: customer is likely to stay.")
