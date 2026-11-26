
import pandas as pd
from pathlib import Path

data_folder = Path("data/raw/data_Q1_2023")
output_folder = Path("data/processed")

output_folder.mkdir(parents=True, exist_ok=True)

output_path = output_folder / "backblaze_q1_2023.csv.gz"

csv_files = sorted(data_folder.glob("*.csv"))

print("Total files found:", len(csv_files))

total_rows = 0
total_failures = 0

# Remove previous incomplete output, if any
if output_path.exists():
    output_path.unlink()

for index, file in enumerate(csv_files):

    print(f"Processing {index + 1}/{len(csv_files)}: {file.name}")

    first_chunk = True

    for chunk in pd.read_csv(file, chunksize=25000):

        total_rows += len(chunk)
        total_failures += int(chunk["failure"].sum())

        chunk.to_csv(
            output_path,
            mode="wt" if first_chunk and index == 0 else "at",
            header=(first_chunk and index == 0),
            index=False,
            compression="gzip"
        )

        first_chunk = False

print("\n--- DATASET CREATED ---")
print("Total observations:", total_rows)
print("Total failure records:", total_failures)
print("Saved to:", output_path)
