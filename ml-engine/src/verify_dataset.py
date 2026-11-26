
import pandas as pd
from pathlib import Path

file_path = Path("data/processed/backblaze_q1_2023.csv.gz")

total_rows = 0
total_failures = 0
unique_drives = set()
dates = set()

print("Verifying consolidated dataset...\n")

for chunk in pd.read_csv(file_path, chunksize=100000):

    total_rows += len(chunk)
    total_failures += int(chunk["failure"].sum())

    unique_drives.update(chunk["serial_number"].unique())
    dates.update(chunk["date"].unique())

print("\n--- VERIFICATION RESULTS ---")
print("Total observations:", total_rows)
print("Total failure records:", total_failures)
print("Unique drives:", len(unique_drives))
print("Number of dates:", len(dates))
print("First date:", min(dates))
print("Last date:", max(dates))
