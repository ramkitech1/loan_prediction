import pickle
import pandas as pd


with open("model/model.pkl", "rb") as f:
    data = pickle.load(f)

model = data["model"]
scaler = data["scaler"]
le_emp = data["le_emp"]

def predict_loan(income, loan_amt, credit, employment):

    
    employment = le_emp.transform([employment])[0]

  
    df = pd.DataFrame([{
        "ApplicantIncome": income,
        "LoanAmount": loan_amt,
        "CreditHistory": credit,
        "Employment": employment
    }])

   
    df[['ApplicantIncome', 'LoanAmount']] = scaler.transform(
        df[['ApplicantIncome', 'LoanAmount']]
    )

  
    prediction = model.predict(df)

    return "Approved" if prediction[0] == 1 else "Rejected"