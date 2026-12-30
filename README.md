# Dry Bean Classification

A machine-learning classification project that predicts the type of dry bean from numerical measurements describing its shape, size, and geometric characteristics. The project deploys a pre-trained Support Vector Machine (SVM) model through an interactive Streamlit application.

## Project Overview

The application accepts 16 numerical features describing a dry bean and predicts its class.

### Input Features

| Feature | Description |
|---|---|
| Area | Bean area |
| Perimeter | Bean perimeter |
| Major Axis Length | Length of the major axis |
| Minor Axis Length | Length of the minor axis |
| Aspect Ratio | Ratio of major axis length to minor axis length |
| Eccentricity | Measure of deviation from a circular shape |
| Convex Area | Area of the bean's convex hull |
| Equivalent Diameter | Diameter of a circle with the same area |
| Extent | Ratio of bean area to its bounding-box area |
| Solidity | Ratio of bean area to convex area |
| Roundness | Measure of how close the bean shape is to a circle |
| Compactness | Shape compactness measure |
| Shape Factor 1–4 | Additional geometric shape descriptors |

The predicted encoded class is converted back to its original label using the saved label encoder.

## Model and Prediction Workflow

The deployed application follows this workflow:

1. Collects the 16 numerical measurements through Streamlit input fields.
2. Arranges the values in the same feature-column order used during training.
3. Applies the saved PowerTransformer/scaler preprocessing object.
4. Passes the transformed values to the trained SVM classifier.
5. Converts the predicted class encoding into the original class label.
6. Displays the predicted dry bean type.

## Repository Structure

```text
ML-Project-5_Dry-Beans-Classification/
├── .devcontainer/
│   └── devcontainer.json
├── SVM_Model.pkl
├── PowerTransformer_Scaler.pkl
├── Model_Columns.pkl
├── Label_Encoder.pkl
├── app.py
├── requirements.txt
└── README.md
```

| File | Purpose |
|---|---|
| `SVM_Model.pkl` | Trained Support Vector Machine classifier |
| `PowerTransformer_Scaler.pkl` | Saved preprocessing/scaling object |
| `Model_Columns.pkl` | Feature names and expected input order |
| `Label_Encoder.pkl` | Converts encoded predictions into class labels |
| `app.py` | Streamlit application |
| `requirements.txt` | Python dependencies |
| `.devcontainer/` | Development-container configuration |

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/anikettiwari670-alt/ML-Project-5_Dry-Beans-Classification.git
cd ML-Project-5_Dry-Beans-Classification
```

### 2. Create and activate a virtual environment

Windows:

```bash
python -m venv .venv
.venv\\Scripts\\activate
```

macOS / Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch the application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal (typically `http://localhost:8501`) to use the classifier.

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Joblib
- Streamlit

## Current Scope and Limitations

- The repository contains the trained model and preprocessing artifacts, but does not currently include the source dataset or training notebook/script. The complete training process, dataset provenance, model selection, and evaluation cannot therefore be independently reproduced from this repository alone.
- No accuracy, precision, recall, F1-score, or confusion-matrix results are reported because verified evaluation results are not included.
- Predictions depend on entering measurements in the same units and feature definitions used during model training. The app currently does not display or enforce measurement units.
- The application accepts non-negative values, but this basic input constraint does not guarantee that entered measurements are realistic or within the training-data range.
- The saved model, scaler, feature columns, and label encoder must be used together. Replacing or modifying one artifact without updating the others can lead to incorrect predictions.

## Recommended Improvements

- Add the original dataset (subject to its licence) and a reproducible training notebook or script.
- Document the dataset source, measurement units, target classes, and preprocessing steps.
- Include a held-out test-set classification report, confusion matrix, and per-class precision, recall, and F1-score.
- Add realistic input validation and explain the measurement units for each feature.
- Add automated tests for feature ordering, preprocessing, and prediction.
- Pin dependency versions in `requirements.txt` for reproducible installations.

## Model File Safety

The model and preprocessing artifacts are serialized files loaded with Joblib. Only load serialized model files from trusted sources; loading untrusted files can execute malicious code.

---

*An educational machine-learning project demonstrating multiclass classification and deployment using Streamlit.*
