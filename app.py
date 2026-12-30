import streamlit as st
import joblib
import pandas as pd
from pathlib import Path

st.set_page_config(page_title="Dry Bean Type Classification", page_icon="🌱", layout="centered")
APP_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_artifacts():
    names = ["SVM_Model.pkl", "PowerTransformer_Scaler.pkl", "Model_Columns.pkl", "Label_Encoder.pkl"]
    missing = [name for name in names if not (APP_DIR / name).is_file()]
    if missing:
        raise FileNotFoundError("Missing model artifact(s): " + ", ".join(missing))
    return (
        joblib.load(APP_DIR / names[0]),
        joblib.load(APP_DIR / names[1]),
        list(joblib.load(APP_DIR / names[2])),
        joblib.load(APP_DIR / names[3]),
    )

try:
    model, scaler, model_columns, le = load_artifacts()
except Exception as exc:
    st.error("The dry-bean model artifacts could not be loaded.")
    st.exception(exc)
    st.stop()
st.title("🌱 Dry Bean Type Classification")

st.write("Please Input the following Features to Classify the type of Dry Bean:")

# User input fields. 
Area = st.number_input("Area", min_value = 0.0, step = 0.01)
Perimeter = st.number_input("Perimeter", min_value = 0.0, step = 0.01)
MajorAxisLength = st.number_input("Major Axis Length", min_value = 0.0, step = 0.01)
MinorAxisLength = st.number_input("Minor Axis Length", min_value = 0.0, step = 0.01)
AspectRatio = st.number_input("Aspect Ratio", min_value = 0.0, step = 0.01)
Eccentricity = st.number_input("Eccentricity", min_value = 0.0, step = 0.01)
ConvexArea = st.number_input("Convex Area", min_value = 0.0, step = 0.01)
EquivDiameter = st.number_input("Equivalent Diameter", min_value = 0.0, step = 0.01)
Extent = st.number_input("Extent", min_value = 0.0, step = 0.01)
Solidity = st.number_input("Solidity", min_value = 0.0, step = 0.01)
Roundness = st.number_input("Roundness", min_value = 0.0, step = 0.01)
Compactness = st.number_input("Compactness", min_value = 0.0, step = 0.01)
ShapeFactor1 = st.number_input("Shape Factor 1", min_value = 0.0, step = 0.01)
ShapeFactor2 = st.number_input("Shape Factor 2", min_value = 0.0, step = 0.01)
ShapeFactor3 = st.number_input("Shape Factor 3", min_value = 0.0, step = 0.01)
ShapeFactor4 = st.number_input("Shape Factor 4", min_value = 0.0, step = 0.01)

# Preparing the input data for prediction.  
if st.button("Predict Bean Type"):
    
    # Creating the input values as a list of lists (2D list) in the same order as saved in the model_columns.
    input_values = {
        "Area": Area, "Perimeter": Perimeter,
        "MajorAxisLength": MajorAxisLength, "MinorAxisLength": MinorAxisLength,
        "AspectRatio": AspectRatio, "Eccentricity": Eccentricity,
        "ConvexArea": ConvexArea, "EquivDiameter": EquivDiameter,
        "Extent": Extent, "Solidity": Solidity, "Roundness": Roundness,
        "Compactness": Compactness, "ShapeFactor1": ShapeFactor1,
        "ShapeFactor2": ShapeFactor2, "ShapeFactor3": ShapeFactor3,
        "ShapeFactor4": ShapeFactor4,
    }
    input_data = pd.DataFrame([input_values]).reindex(columns=model_columns, fill_value=0)
    
    # Scaling the input data.
    input_data_scaled = scaler.transform(input_data)

    # Predicting the class label for the input data.
    prediction_encoded = model.predict(input_data_scaled)

    # Decoding the predicted class label back to the original class name.
    prediction_decoded = le.inverse_transform(prediction_encoded)  

    # Displaying the predicted class label to the user.
    st.success(f"The Predicted type of Dry Bean is: {prediction_decoded[0]}")