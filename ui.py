import streamlit as st
import joblib
import pandas as pd

# Load model
artifact = joblib.load("credit_model.pkl")
model = artifact["model"]
features = artifact["features"]

st.title("💳 Credit Card Default Prediction System")
st.write("Enter customer details below:")

# Input fields
LIMIT_BAL = st.number_input("Credit Limit", 10000, 1000000, 50000)
SEX = st.selectbox("Gender (1=Male, 2=Female)", [1, 2])
EDUCATION = st.selectbox("Education (1=Grad, 2=University, 3=High School, 4=Others)", [1, 2, 3, 4])
MARRIAGE = st.selectbox("Marriage (1=Married, 2=Single, 3=Others)", [1, 2, 3])
AGE = st.number_input("Age", 18, 100, 30)

PAY_0 = st.slider("PAY_0", -2, 8, 0)
PAY_2 = st.slider("PAY_2", -2, 8, 0)
PAY_3 = st.slider("PAY_3", -2, 8, 0)
PAY_4 = st.slider("PAY_4", -2, 8, 0)
PAY_5 = st.slider("PAY_5", -2, 8, 0)
PAY_6 = st.slider("PAY_6", -2, 8, 0)

BILL_AMT1 = st.number_input("Bill Amount 1", 0, 1000000, 50000)
BILL_AMT2 = st.number_input("Bill Amount 2", 0, 1000000, 48000)
BILL_AMT3 = st.number_input("Bill Amount 3", 0, 1000000, 45000)
BILL_AMT4 = st.number_input("Bill Amount 4", 0, 1000000, 43000)
BILL_AMT5 = st.number_input("Bill Amount 5", 0, 1000000, 40000)
BILL_AMT6 = st.number_input("Bill Amount 6", 0, 1000000, 38000)

PAY_AMT1 = st.number_input("Payment 1", 0, 1000000, 5000)
PAY_AMT2 = st.number_input("Payment 2", 0, 1000000, 5000)
PAY_AMT3 = st.number_input("Payment 3", 0, 1000000, 4000)
PAY_AMT4 = st.number_input("Payment 4", 0, 1000000, 4000)
PAY_AMT5 = st.number_input("Payment 5", 0, 1000000, 3000)
PAY_AMT6 = st.number_input("Payment 6", 0, 1000000, 3000)

# Predict button
if st.button("Predict Risk"):
    data = [[
        LIMIT_BAL, SEX, EDUCATION, MARRIAGE, AGE,
        PAY_0, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6,
        BILL_AMT1, BILL_AMT2, BILL_AMT3, BILL_AMT4, BILL_AMT5, BILL_AMT6,
        PAY_AMT1, PAY_AMT2, PAY_AMT3, PAY_AMT4, PAY_AMT5, PAY_AMT6
    ]]

    df = pd.DataFrame(data, columns=features)

    prediction = model.predict(df)[0]
    prob = model.predict_proba(df)[0][1]

    if prediction == 1:
        st.error(f"⚠ High Risk of Default (Probability: {prob:.2f})")
    else:
        st.success(f"✅ Low Risk (Probability: {prob:.2f})")