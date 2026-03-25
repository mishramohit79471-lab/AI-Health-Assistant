import pandas as pd
from sklearn.tree import DecisionTreeClassifier
import streamlit as st

# Load dataset
data = pd.read_csv("dataset.csv")

# Features and target
X = data.drop("disease", axis=1)
y = data["disease"]

# Train model
model = DecisionTreeClassifier()
model.fit(X, y)

# UI
st.title("🩺 AI Health Assistant")
st.write("Select your symptoms:")

fever = st.selectbox("Fever", [0, 1])
cough = st.selectbox("Cough", [0, 1])
headache = st.selectbox("Headache", [0, 1])
fatigue = st.selectbox("Fatigue", [0, 1])

if st.button("Check Disease"):
    prediction = model.predict([[fever, cough, headache, fatigue]])
    
    st.success(f"Possible Disease: {prediction[0]}")
    
    if prediction[0] == "Flu":
        st.info("Rest, drink fluids, take paracetamol")
    elif prediction[0] == "Cold":
        st.info("Steam, warm fluids, rest")
    elif prediction[0] == "Dengue":
        st.warning("Consult doctor immediately!")
    elif prediction[0] == "Migraine":
        st.info("Avoid stress, proper sleep")
    else:
        st.info("Take proper care and consult doctor if needed")