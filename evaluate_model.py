
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Load test data
test_data = pd.read_csv("outputs/test_data.csv")

features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

X_test = test_data[features]
y_test = test_data["Actual"]

# Load saved models
scaler = joblib.load("models/scaler.pkl")
isolation_model = joblib.load("models/isolation_forest.pkl")
svm_model = joblib.load("models/one_class_svm.pkl")

# Scale test data
X_test_scaled = scaler.transform(X_test)

# Predict (-1 = anomaly, 1 = normal)
isolation_predictions = isolation_model.predict(X_test_scaled)
svm_predictions = svm_model.predict(X_test_scaled)

# Convert predictions to (0 = normal, 1 = anomaly)
isolation_predictions = (isolation_predictions == -1).astype(int)
svm_predictions = (svm_predictions == -1).astype(int)

# Evaluation function
def evaluate_model(name, y_true, y_pred):

    print("\n==========", name, "==========")

    print("Accuracy:", accuracy_score(y_true, y_pred))
    print("Precision:", precision_score(y_true, y_pred, zero_division=0))
    print("Recall:", recall_score(y_true, y_pred, zero_division=0))
    print("F1 Score:", f1_score(y_true, y_pred, zero_division=0))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, zero_division=0))


# Evaluate both models
evaluate_model(
    "Isolation Forest Results",
    y_test,
    isolation_predictions
)

evaluate_model(
    "One-Class SVM Results",
    y_test,
    svm_predictions
)

print("\nMODEL EVALUATION COMPLETED SUCCESSFULLY!")
