
import pandas as pd
from pathlib import Path

input_path = Path("data/raw/data_Q1_2023/2023-01-01.csv")
output_path = Path("data/processed/backblaze_sample.csv")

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

columns = [
    "date",
    "serial_number",
    "model",
    "failure"
] + selected_features

print("Loading January 1 dataset...")

df = pd.read_csv(input_path, usecols=columns)

print("Original observations:", len(df))

# Keep rows with at least one non-missing SMART value.
df = df.dropna(subset=selected_features, how="all")

print("After removing completely empty feature rows:", len(df))

output_path.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(output_path, index=False)

print("\nSample dataset saved:", output_path)
print("Final observations:", len(df))
print("Features:", len(selected_features))
print("Failure observations:", df["failure"].sum())
print("Unique drives:", df["serial_number"].nunique())
