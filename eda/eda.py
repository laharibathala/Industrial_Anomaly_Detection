
import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("dataset/ai4i2020.csv")

print("========== DATASET LOADED SUCCESSFULLY ==========")

# Display first 5 records
print("\nFirst 5 Records:")
print(df.head())

# Dataset shape
print("\nDataset Shape:")
print(df.shape)

# Column names
print("\nColumn Names:")
print(df.columns.tolist())

# Dataset information
print("\nDataset Information:")
df.info()

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Statistical summary
print("\nStatistical Summary:")
print(df.describe())

# Machine failure distribution
print("\nMachine Failure Distribution:")
print(df["Machine failure"].value_counts())

print("\n========== DATASET CHECK COMPLETED ==========")
