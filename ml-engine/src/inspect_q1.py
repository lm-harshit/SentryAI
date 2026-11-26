
import pandas as pd

file_path = "data/processed/backblaze_q1_2023.csv.gz"

total_rows = 0
total_failures = 0
dates = set()
models = set()

for chunk in pd.read_csv(
    file_path,
    compression="gzip",
    chunksize=100_000,
    usecols=["date", "model", "failure"]
):
    total_rows += len(chunk)
    total_failures += chunk["failure"].sum()

    dates.update(chunk["date"].dropna().unique())
    models.update(chunk["model"].dropna().unique())

print("--- Q1 DATASET INSPECTION ---")
print("Total observations:", total_rows)
print("Total failure observations:", total_failures)
print("Unique dates:", len(dates))
print("Unique drive models:", len(models))
print("First date:", min(dates))
print("Last date:", max(dates))
