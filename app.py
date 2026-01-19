import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load model and scaler
model = joblib.load("churn_model.pkl")
scaler = joblib.load("scaler.pkl")

st.set_page_config(page_title="Expresso Churn Prediction", layout="centered")

st.title("📱 Expresso Customer Churn Prediction")
st.write("Fill in the customer information and click Predict.")

# Example input fields — adjust to match your dataset columns
tenure = st.number_input("Tenure (months)", min_value=0, max_value=120, value=12)
revenue = st.number_input("Monthly Revenue", min_value=0.0, value=50.0)
calls = st.number_input("Number of Calls", min_value=0, value=100)
sms = st.number_input("Number of SMS", min_value=0, value=50)
internet_usage = st.number_input("Internet Usage (MB)", min_value=0.0, value=500.0)

if st.button("🔍 Predict Churn"):
    input_data = np.array([[tenure, revenue, calls, sms, internet_usage]])
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)

    if prediction[0] == 1:
        st.error("⚠️ This customer is likely to churn.")
    else:
        st.success("✅ This customer is not likely to churn.")
