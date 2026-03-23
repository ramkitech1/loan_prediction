import streamlit as st
from utils import predict_loan

st.set_page_config(page_title="Loan Predictor")

st.title("Loan Approval Prediction")

income = st.number_input("Applicant Income", min_value=0)
loan = st.number_input("Loan Amount", min_value=0)
credit = st.selectbox("Credit History", [0, 1])
emp = st.selectbox("Employment Status", ["Salaried", "Self-employed"])

if st.button("Predict"):
    result = predict_loan(income, loan, credit, emp)
    st.success(result)