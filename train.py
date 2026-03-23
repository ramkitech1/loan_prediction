import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


df = pd.read_csv("data/loan.csv")


df['CreditHistory'] = df['CreditHistory'].fillna(df['CreditHistory'].mode()[0])
df['LoanAmount'] = df['LoanAmount'].fillna(df['LoanAmount'].median())


le_emp = LabelEncoder()
df['Employment'] = le_emp.fit_transform(df['Employment'])


df['Loan_Status'] = df['Loan_Status'].map({
    "Rejected": 0,
    "Approved": 1
})


X = df.drop('Loan_Status', axis=1)
y = df['Loan_Status']


scaler = StandardScaler()
X[['ApplicantIncome', 'LoanAmount']] = scaler.fit_transform(
    X[['ApplicantIncome', 'LoanAmount']]
)


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


model = RandomForestClassifier(
    n_estimators=100,
    max_depth=5,
    random_state=42
)
model.fit(X_train, y_train)


y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))


with open("model/model.pkl", "wb") as f:
    pickle.dump({
        "model": model,
        "scaler": scaler,
        "le_emp": le_emp
    }, f)

print("Model saved successfully!")