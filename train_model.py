
import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM

# Load dataset
df = pd.read_csv("dataset/ai4i2020.csv")

# Select sensor features
features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

X = df[features]
y = df["Machine failure"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train only on normal training records
X_train_normal = X_train[y_train == 0]

# Scale data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_normal)
X_test_scaled = scaler.transform(X_test)

# Create models
isolation_model = IsolationForest(
    contamination=0.034,
    random_state=42
)

svm_model = OneClassSVM(
    kernel="rbf",
    gamma="scale",
    nu=0.034
)

# Train models
isolation_model.fit(X_train_scaled)
svm_model.fit(X_train_scaled)

# Create models folder
os.makedirs("models", exist_ok=True)

# Save models and scaler
joblib.dump(isolation_model, "models/isolation_forest.pkl")
joblib.dump(svm_model, "models/one_class_svm.pkl")
joblib.dump(scaler, "models/scaler.pkl")

# Save test data for evaluation
test_data = X_test.copy()
test_data["Actual"] = y_test
test_data.to_csv("outputs/test_data.csv", index=False)

print("========== MODEL TRAINING COMPLETED ==========")
print("Training normal records:", len(X_train_normal))
print("Testing records:", len(X_test))
print("Isolation Forest saved successfully!")
print("One-Class SVM saved successfully!")
print("Scaler saved successfully!")
print("==============================================")
