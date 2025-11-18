import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Adult Census Income Prediction", page_icon="📊", layout="centered")
st.title("Adult Census Income Prediction")
st.caption("Predict whether income is <=50K or >50K using the Adult Census dataset.")

# Load trained pipeline (preprocessor + classifier)
@st.cache_resource
def load_model():
    return joblib.load("best_model.pkl")

model = load_model()

st.subheader("Enter your details")

# Numerical inputs
age = st.number_input("Age", min_value=17, max_value=90, value=35)
fnlwgt = st.number_input("Final Weight (fnlwgt)", min_value=1, max_value=2000000, value=200000)
education_num = st.number_input("Education Number (Years)", min_value=1, max_value=16, value=10)
capital_gain = st.number_input("Capital Gain", min_value=0, max_value=100000, value=0)
capital_loss = st.number_input("Capital Loss", min_value=0, max_value=5000, value=0)
hours_per_week = st.number_input("Hours per Week", min_value=1, max_value=100, value=40)

# Categorical inputs
workclass = st.selectbox("Workclass", [
    "Private","Self-emp-not-inc","Self-emp-inc","Federal-gov","Local-gov",
    "State-gov","Without-pay","Never-worked"
])
education = st.selectbox("Education", [
    "Bachelors","Some-college","11th","HS-grad","Prof-school","Assoc-acdm",
    "Assoc-voc","9th","7th-8th","12th","Masters","1st-4th","10th",
    "Doctorate","5th-6th","Preschool"
])
marital_status = st.selectbox("Marital Status", [
    "Married-civ-spouse","Divorced","Never-married","Separated","Widowed","Married-spouse-absent"
])
occupation = st.selectbox("Occupation", [
    "Tech-support","Craft-repair","Other-service","Sales","Exec-managerial","Prof-specialty",
    "Handlers-cleaners","Machine-op-inspct","Adm-clerical","Farming-fishing","Transport-moving",
    "Priv-house-serv","Protective-serv","Armed-Forces"
])
relationship = st.selectbox("Relationship", [
    "Wife","Own-child","Husband","Not-in-family","Other-relative","Unmarried"
])
race = st.selectbox("Race", [
    "White","Black","Asian-Pac-Islander","Amer-Indian-Eskimo","Other"
])
sex = st.selectbox("Sex", ["Male","Female"])
native_country = st.selectbox("Native Country", [
    "United-States","Mexico","Philippines","Germany","Canada","India","England","Other"
])

# Build input DataFrame
input_df = pd.DataFrame({
    "age": [age],
    "fnlwgt": [fnlwgt],
    "education.num": [education_num],
    "capital.gain": [capital_gain],
    "capital.loss": [capital_loss],
    "hours.per.week": [hours_per_week],
    "workclass": [workclass],
    "education": [education],
    "marital.status": [marital_status],
    "occupation": [occupation],
    "relationship": [relationship],
    "race": [race],
    "sex": [sex],
    "native.country": [native_country]
})

st.divider()
if st.button("Predict"):
    pred = model.predict(input_df)[0]
    label = "<=50K" if pred == 0 else ">50K"
    st.success(f"Predicted Income: {label}")
    st.info("This prediction is based on your inputs processed through the trained pipeline.")