
import pandas as pd
from pathlib import Path

input_path = Path("ml-engine/data/processed/backblaze_q1_2023.csv.gz")
output_path = Path("ml-engine/data/processed/backblaze_february_sample.csv.gz")

columns = [
    "date",
    "serial_number",
    "failure",
    "smart_5_raw",
    "smart_9_raw",
    "smart_12_raw",
    "smart_194_raw",
    "smart_197_raw",
    "smart_198_raw",
    "smart_199_raw",
    "smart_193_raw"
]

samples = []

for chunk_number, chunk in enumerate(
    pd.read_csv(
        input_path,
        compression="gzip",
        usecols=columns,
        chunksize=100_000
    )
):
    chunk["date"] = pd.to_datetime(chunk["date"])

    chunk = chunk[
        (chunk["date"] >= "2023-02-01") &
        (chunk["date"] < "2023-03-01")
    ]

    if not chunk.empty:
        samples.append(chunk.sample(
            frac=0.05,
            random_state=100 + chunk_number
        ))

    if chunk_number % 50 == 0:
        print("Processed chunks:", chunk_number)

df = pd.concat(samples, ignore_index=True)

df = df.sample(
    n=min(300_000, len(df)),
    random_state=42
).reset_index(drop=True)

df.to_csv(output_path, index=False, compression="gzip")

print("\n--- FEBRUARY VALIDATION SAMPLE CREATED ---")
print("Rows:", len(df))
print("Unique drives:", df["serial_number"].nunique())
print("Unique dates:", df["date"].nunique())
print("Failure observations:", df["failure"].sum())
print("Saved to:", output_path)

