
import pandas as pd
from pathlib import Path

input_path = Path("data/processed/backblaze_sample.csv")

df = pd.read_csv(input_path)

selected_features = [
    "smart_5_raw",
    "smart_9_raw",
    "smart_12_raw",
    "smart_194_raw",
    "smart_197_raw",
    "smart_198_raw",
    "smart_199_raw",
    "smart_193_raw"
]

# Model input
X = df[selected_features].copy()

# Evaluation label
y = df["failure"].copy()

# Metadata
metadata = df[["date", "serial_number", "model"]].copy()

print("--- FEATURE MATRIX ---")
print("X shape:", X.shape)
print("y shape:", y.shape)
print("Metadata shape:", metadata.shape)

print("\nMissing values in X:")
print(X.isnull().sum())

print("\nFailure distribution:")
print(y.value_counts())
