
import pandas as pd
from pathlib import Path

file_path = Path("data/raw/data_Q1_2023/2023-01-01.csv")

df = pd.read_csv(file_path, usecols=["model"])

model_counts = df["model"].value_counts()

print("--- DRIVE MODEL DISTRIBUTION ---")

print("Total distinct models:", len(model_counts))

print("\nModels with at least 1000 observations:",
      (model_counts >= 1000).sum())

print("Models with at least 500 observations:",
      (model_counts >= 500).sum())

print("Models with fewer than 100 observations:",
      (model_counts < 100).sum())

print("\n--- SMALLEST MODEL GROUPS ---")

print(model_counts.tail(10).to_string())

print("\n--- MODEL POPULATION SUMMARY ---")

print(model_counts.describe().to_string())
