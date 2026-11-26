
import pandas as pd
from pathlib import Path

file_path = Path("data/raw/data_Q1_2023/2023-01-01.csv")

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

df = pd.read_csv(file_path, usecols=selected_features)

print("--- FEATURE SKEWNESS ANALYSIS ---")

for feature in selected_features:
    values = df[feature].dropna()

    print(f"\n{feature}")
    print("Skewness:", round(values.skew(), 2))
    print("Zero percentage:", round((values == 0).mean() * 100, 2), "%")
    print("95th percentile:", values.quantile(0.95))
    print("99th percentile:", values.quantile(0.99))
