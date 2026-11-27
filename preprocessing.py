import pandas as pd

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

# Select input features and target
X = df[features]
y = df["Machine failure"]

# Display information
print("========== DATA PREPROCESSING ==========")

print("\nSelected Features:")
print(X.head())

print("\nTarget Values:")
print(y.head())

print("\nFeature Shape:", X.shape)
print("Target Shape:", y.shape)

print("\nMissing Values:")
print(X.isnull().sum())

print("\nNormal Records:", (y == 0).sum())
print("Failure Records:", (y == 1).sum())

print("\n========== PREPROCESSING COMPLETED ==========")