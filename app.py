import streamlit as st
import numpy as np
import joblib
from sklearn.datasets import load_iris

# Load trained model
model = joblib.load("iris_model.pkl")

# Load iris dataset to get class names
iris = load_iris()

st.title("🌸 Iris Flower Classifier")
st.write("Enter flower measurements to predict the species.")

# Input sliders
sepal_length = st.slider("Sepal length (cm)", 4.0, 8.0, 5.0)
sepal_width  = st.slider("Sepal width (cm)",  2.0, 4.5, 3.0)
petal_length = st.slider("Petal length (cm)", 1.0, 7.0, 4.0)
petal_width  = st.slider("Petal width (cm)",  0.1, 2.5, 1.0)

# Predict button
if st.button("Predict Species"):
    sample = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    prediction = model.predict(sample)
    species = iris.target_names[prediction][0]
    st.success(f"🌼 Predicted Species: **{species.capitalize()}**")
