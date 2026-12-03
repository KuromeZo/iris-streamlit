import streamlit as st

from predict import predict

st.set_page_config(page_title="Iris Species Predictor", page_icon="", layout="centered")

st.title("Iris Species Predictor")
st.write(
    "Enter the four measurements of an iris flower in centimeters. "
    "The trained machine learning model will predict its species."
)

st.subheader("Flower measurements")

col1, col2 = st.columns(2)

with col1:
    sepal_length = st.number_input(
        "Sepal length (cm)", min_value=0.0, value=5.1, step=0.1, format="%.1f"
    )
    petal_length = st.number_input(
        "Petal length (cm)", min_value=0.0, value=1.4, step=0.1, format="%.1f"
    )

with col2:
    sepal_width = st.number_input(
        "Sepal width (cm)", min_value=0.0, value=3.5, step=0.1, format="%.1f"
    )
    petal_width = st.number_input(
        "Petal width (cm)", min_value=0.0, value=0.2, step=0.1, format="%.1f"
    )

if st.button("Predict species", type="primary"):
    features = [sepal_length, sepal_width, petal_length, petal_width]

    try:
        species = predict(features)
        st.success(f"Predicted species: **{species.capitalize()}**")
    except (ValueError, OSError) as exc:
        st.error(f"Could not make a prediction: {exc}")
