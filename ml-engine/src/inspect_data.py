
import pandas as pd
from pathlib import Path

data_folder = Path("data/raw/data_Q1_2023")
csv_files = sorted(data_folder.glob("*.csv"))

print("CSV files found:", len(csv_files))

# Load and combine all extracted daily files
dataframes = []

for file in csv_files:
    daily_df = pd.read_csv(file)
    dataframes.append(daily_df)
    print("Loaded:", file.name, daily_df.shape)

df = pd.concat(dataframes, ignore_index=True)

print("\n--- COMBINED DATASET ---")
print("Shape:", df.shape)

print("\n--- DATE DISTRIBUTION ---")
print(df["date"].value_counts().sort_index())

print("\n--- FAILURE DISTRIBUTION ---")
print(df["failure"].value_counts())

print("\n--- UNIQUE DRIVES ---")
print(df["serial_number"].nunique())

print("\n--- MISSING VALUE PERCENTAGES ---")
missing_percent = (df.isnull().mean() * 100).sort_values(ascending=False)
print(missing_percent.head(20))


# Check repeated drive observations
print("\n--- REPEATED DRIVE ANALYSIS ---")

dates_per_drive = df.groupby("serial_number")["date"].nunique()

print("Drives appearing on multiple dates:",
      (dates_per_drive > 1).sum())

print("Maximum observations for one drive:",
      dates_per_drive.max())

# Inspect one drive across dates
sample_drive = dates_per_drive[dates_per_drive > 1].index[0]

print("\nSample drive:", sample_drive)

drive_history = df[df["serial_number"] == sample_drive]

print(drive_history[["date", "serial_number", "model", "failure"]])

# Inspect failure records
print("\n--- FAILURE RECORDS ---")

failure_rows = df[df["failure"] == 1]

print(failure_rows[["date", "serial_number", "model", "failure"]])
