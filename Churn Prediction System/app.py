import streamlit as st
import numpy as np
import joblib

# Load trained model
model = joblib.load("churn_model.pkl")
scaler = joblib.load("scaler.pkl")

st.set_page_config(page_title="Bank Customer Churn Prediction", layout="centered")
st.title("🏦 Bank Customer Churn Prediction System")

# User Inputs
CreditScore = st.number_input("Credit Score", 300, 900, 650)
Geography = st.selectbox("Geography", ["France", "Spain", "Germany"])
Gender = st.selectbox("Gender", ["Male", "Female"])
Age = st.number_input("Age", 18, 100, 35)
Tenure = st.number_input("Tenure (Years)", 0, 10, 3)
Balance = st.number_input("Account Balance", 0.0, 300000.0, 50000.0)
NumOfProducts = st.selectbox("Number of Products", [1, 2, 3, 4])
HasCrCard = st.selectbox("Has Credit Card?", ["Yes", "No"])
IsActiveMember = st.selectbox("Is Active Member?", ["Yes", "No"])
EstimatedSalary = st.number_input("Estimated Salary", 0.0, 200000.0, 50000.0)

# Encode inputs
geo_map = {"France": 0, "Spain": 1, "Germany": 2}
gender_map = {"Male": 1, "Female": 0}

geo = geo_map[Geography]
gender = gender_map[Gender]
card = 1 if HasCrCard == "Yes" else 0
active = 1 if IsActiveMember == "Yes" else 0

# Predict
if st.button("Predict Churn"):
    input_data = np.array([[CreditScore, geo, gender, Age, Tenure, Balance,
                            NumOfProducts, card, active, EstimatedSalary]])

    input_data = scaler.transform(input_data)
    prob = model.predict_proba(input_data)[0][1]

    st.subheader("Churn Probability")
    st.write(round(prob, 2))

    if prob > 0.5:
        st.error("⚠ Customer likely to leave the bank")
    else:
        st.success("✅ Customer likely to stay")

