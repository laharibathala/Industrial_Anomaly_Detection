
import pandas as pd
import joblib
from pathlib import Path

# Get project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load trained model and scaler
scaler = joblib.load(BASE_DIR / "models" / "scaler.pkl")
model = joblib.load(BASE_DIR / "models" / "one_class_svm.pkl")

# Sensor feature names
FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

def predict_anomaly(sensor_data):

    # Convert input into DataFrame
    input_df = pd.DataFrame(
        [[sensor_data[feature] for feature in FEATURES]],
        columns=FEATURES
    )

    # Scale input
    scaled_data = scaler.transform(input_df)

    # Predict anomaly
    prediction = model.predict(scaled_data)[0]

    if prediction == -1:
        result = "Anomaly Detected"
    else:
        result = "Normal Machine"

    return {
        "prediction": result,
        "status": "Anomaly" if prediction == -1 else "Normal"
    }
