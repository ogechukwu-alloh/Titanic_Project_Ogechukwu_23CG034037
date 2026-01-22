import streamlit as st
import joblib
import numpy as np

# Load saved model and scaler
model = joblib.load("model/titanic_survival_model.pkl")
scaler = joblib.load("model/scaler.pkl")

st.set_page_config(page_title="Titanic Survival Prediction")

st.title("🚢 Titanic Survival Prediction System")

st.write("Enter passenger details to predict survival.")

pclass = st.selectbox("Passenger Class", [1, 2, 3])
sex = st.selectbox("Sex", ["Male", "Female"])
age = st.number_input("Age", min_value=0, max_value=100, value=25)
sibsp = st.number_input("Siblings/Spouses Aboard", min_value=0, max_value=10)
fare = st.number_input("Fare Paid", min_value=0.0, value=7.25)

sex = 0 if sex == "Male" else 1

if st.button("Predict Survival"):
    data = np.array([[pclass, sex, age, sibsp, fare]])
    data_scaled = scaler.transform(data)
    prediction = model.predict(data_scaled)[0]

    if prediction == 1:
        st.success("🎉 Passenger Survived")
    else:
        st.error("❌ Passenger Did Not Survive")
