
import pandas as pd
from pathlib import Path

file_path = Path("data/raw/data_Q1_2023/2023-01-01.csv")

df = pd.read_csv(
    file_path,
    usecols=["model", "failure"]
)

print("--- TOP 15 DRIVE MODELS ---")

model_counts = df["model"].value_counts().head(15)

print(model_counts.to_string())

print("\n--- FAILURE COUNTS BY MODEL ---")

failure_counts = (
    df.groupby("model")["failure"]
    .agg(["count", "sum"])
    .sort_values("count", ascending=False)
    .head(15)
)

print(failure_counts.to_string())
