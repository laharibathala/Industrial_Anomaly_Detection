from fastapi import FastAPI, HTTPException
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
                raise HTTPException(
                    status_code=422,
                    detail=f"Missing feature: {feature}"
                )

        result = predict_anomaly(sensor_data)

        return result

    except HTTPException:
        raise

    except (ValueError, TypeError) as error:
        raise HTTPException(status_code=400, detail=str(error))
