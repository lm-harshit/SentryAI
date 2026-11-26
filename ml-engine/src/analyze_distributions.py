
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

print("--- FEATURE DISTRIBUTIONS ---")

print(
    df.describe(
        percentiles=[0.25, 0.50, 0.75, 0.95, 0.99]
    ).T.to_string()
)
