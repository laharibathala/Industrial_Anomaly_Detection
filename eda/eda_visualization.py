
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create output folder
os.makedirs("outputs", exist_ok=True)

# Load dataset
df = pd.read_csv("dataset/ai4i2020.csv")

# Set visualization style
sns.set_style("whitegrid")

# Select numerical sensor columns
sensor_columns = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

# 1. Machine Failure Distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Machine failure")
plt.title("Machine Failure Distribution")
plt.xlabel("Machine Failure (0 = Normal, 1 = Failure)")
plt.ylabel("Number of Records")
plt.savefig("outputs/failure_distribution.png")
plt.show()

# 2. Product Type Distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Type")
plt.title("Product Type Distribution")
plt.xlabel("Product Type")
plt.ylabel("Count")
plt.savefig("outputs/product_type_distribution.png")
plt.show()

# 3. Sensor Histograms
df[sensor_columns].hist(
    figsize=(14, 10),
    bins=30,
    edgecolor="black"
)

plt.suptitle("Industrial Sensor Data Distribution")
plt.tight_layout()
plt.savefig("outputs/sensor_distributions.png")
plt.show()

# 4. Correlation Heatmap
plt.figure(figsize=(10, 7))

correlation = df[sensor_columns + ["Machine failure"]].corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Sensor Correlation Heatmap")
plt.tight_layout()
plt.savefig("outputs/correlation_heatmap.png")
plt.show()

# 5. Boxplots for Sensor Data
for column in sensor_columns:

    plt.figure(figsize=(7, 5))

    sns.boxplot(
        data=df,
        x="Machine failure",
        y=column
    )

    plt.title(f"{column} vs Machine Failure")
    plt.xlabel("Machine Failure (0 = Normal, 1 = Failure)")
    plt.tight_layout()

    filename = column.replace(" ", "_").replace("[", "").replace("]", "")
    plt.savefig(f"outputs/{filename}_boxplot.png")

    plt.show()  
print("\nEDA VISUALIZATION COMPLETED SUCCESSFULLY!")

print("\nAll graphs saved inside outputs folder.")
