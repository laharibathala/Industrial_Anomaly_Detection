
from fastapi import FastAPI
from backend.predict import predict_anomaly

app = FastAPI(
    title="Industrial Anomaly Detection API",
    description="Machine Anomaly Detection using Machine Learning",
    version="1.0"
)

@app.get("/")
def home():
    return {
        "message": "Industrial Anomaly Detection API is running successfully!"
    }

@app.post("/predict")
def predict(sensor_data: dict):
    try:
        required_features = [
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]"
        ]

        for feature in required_features:
            if feature not in sensor_data:
                return {"error": f"Missing feature: {feature}"}

        result = predict_anomaly(sensor_data)

        return result

    except (ValueError, TypeError) as error:
        return {"error": str(error)}
