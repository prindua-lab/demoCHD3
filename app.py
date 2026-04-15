import streamlit as st
import joblib
import numpy as np

# 1. Load your specific model
model = joblib.load('random_forest_model.joblib')

# 2. Design the Interface
st.title("🌲 10-year CHD Prediction App")
st.info("This app uses your uploaded model to make real-time predictions.")

# 3. Handle Inputs
# We need to know how many features the model expects
n_features = model.n_features_in_
feature_names = ['age', 'education', 'sex', 'is_smoking', 'cigsPerDay', 'BPMeds', 'prevalentStroke', 'prevalentHyp', 'diabetes', 'totChol', 'sysBP', 'diaBP', 'BMI', 'heartRate', 'glucose'] # Add feature names here
st.write(f"This model expects **{n_features}** input features.")

inputs = []
cols = st.columns(2) # Organize inputs into two columns
for i in range(n_features):
    with cols[i % 2]:
        val = st.number_input(f"{feature_names[i]}", value=0.0)
        inputs.append(val)

# 4. Predict
if st.button("Generate Prediction"):
    # Reshape input for the model
    data = np.array(inputs).reshape(1, -1)
    prediction = model.predict(data)
    
    st.success(f"The Result is: {prediction[0]}")
