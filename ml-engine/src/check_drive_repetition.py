
import pandas as pd

file_path = "ml-engine/data/processed/backblaze_q1_2023.csv.gz"

drive_counts = {}

for chunk in pd.read_csv(
    file_path,
    compression="gzip",
    chunksize=100_000,
    usecols=["date", "serial_number"]
):
    chunk["date"] = pd.to_datetime(chunk["date"])

    chunk = chunk[
        chunk["date"] < "2023-03-01"
    ]

    counts = chunk["serial_number"].value_counts()

    for serial, count in counts.items():
        drive_counts[serial] = (
            drive_counts.get(serial, 0) + int(count)
        )

counts = pd.Series(drive_counts)

print("--- DRIVE REPETITION ANALYSIS ---")
print("Unique drives:", len(counts))
print("Total observations:", counts.sum())
print("Drives appearing once:", (counts == 1).sum())
print("Drives appearing more than once:", (counts > 1).sum())

print("\nObservation counts per drive:")
print(counts.describe())
