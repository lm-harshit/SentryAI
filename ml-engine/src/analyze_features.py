
import pandas as pd
from pathlib import Path

file_path = Path("data/raw/data_Q1_2023/2023-01-01.csv")

df = pd.read_csv(file_path)

# Select SMART columns
smart_cols = [col for col in df.columns if col.startswith("smart_")]

# Calculate percentage of available values
availability = (df[smart_cols].notna().mean() * 100).sort_values(
    ascending=False
)

print("--- SMART FEATURE AVAILABILITY ---")
print(availability.head(30).round(2))

print("\nTotal SMART columns:", len(smart_cols))
print("Columns with some available values:", (availability > 0).sum())
print("Columns with at least 50% availability:", (availability >= 50).sum())

# Inspect SMART readings for failure-labelled records
print("\n--- FAILURE RECORD SMART VALUES ---")

failure_rows = df[df["failure"] == 1]

print("Failure records:", len(failure_rows))

available_cols = availability[availability > 0].head(10).index

print(failure_rows[["serial_number", "model"] + list(available_cols)].to_string(index=False))
