import streamlit as st
import joblib
import numpy as np
import pandas as pd

# 1. Load artifacts
scaler = joblib.load("scaler.pkl")
model = joblib.load("model.pkl")

st.title("CHURN PREDICTION APP")
st.divider()
st.write("Enter the values and hit the predict button for getting a prediction")
st.divider()

# 2. Collect ALL 8 raw features your model was actually trained on
age = st.number_input("Enter age", min_value=10, max_value=100, value=30)
gender = st.selectbox("Enter the Gender", ["Male", "Female"])
tenure = st.number_input("Enter Tenure", min_value=0, max_value=120, value=10)
monthlycharge = st.number_input("Enter Monthly Charge", min_value=30, max_value=150, value=50)
totalcharges = st.number_input("Enter Total Charges", min_value=0.0, max_value=10000.0, value=500.0)  # was MISSING
contract = st.selectbox("Contract Type", ["Month-to-Month", "One-Year", "Two-Year"])  # exact spelling/case from training data
internet = st.selectbox("Internet Service", ["", "DSL", "Fiber Optic"])  # "" = matches the fillna("") used in training
techsupport = st.selectbox("Tech Support", ["No", "Yes"])  # was MISSING

st.divider()
predictbutton = st.button("predict")

if predictbutton:
    input_data = {
        'Age': [age],
        'Gender': [1 if gender == "Female" else 0],
        'Tenure': [tenure],
        'MonthlyCharges': [monthlycharge],
        'ContractType': [contract],
        'InternetService': [internet],
        'TotalCharges': [totalcharges],
        'TechSupport': [techsupport],
    }
    input_df = pd.DataFrame(input_data)

    input_encoded = pd.get_dummies(input_df, drop_first=True)

    # Ground truth order, straight from the fitted scaler — no guessing
    expected_columns = list(scaler.feature_names_in_)

    # reindex: adds any missing dummy columns as 0 AND forces the exact fit-time order
    input_final = input_encoded.reindex(columns=expected_columns, fill_value=0)

    X_scaled = scaler.transform(input_final)
    prediction = model.predict(X_scaled)[0]

    predicted = "Churn" if prediction == 1 else "Not Churn"
    st.write(f"Predicted: {predicted}")