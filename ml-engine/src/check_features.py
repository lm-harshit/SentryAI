
import pandas as pd

file_path = "data/raw/data_Q1_2023/2023-01-01.csv"

df = pd.read_csv(file_path)

candidate_features = [
    "smart_5_raw",
    "smart_9_raw",
    "smart_12_raw",
    "smart_187_raw",
    "smart_188_raw",
    "smart_194_raw",
    "smart_197_raw",
    "smart_198_raw",
    "smart_199_raw",
    "smart_193_raw"
]

print("--- CANDIDATE FEATURE ANALYSIS ---")

for col in candidate_features:

    if col in df.columns:
        available = df[col].notna().mean() * 100

        print(f"\n{col}")
        print("Availability:", round(available, 2), "%")
        print("Unique values:", df[col].nunique())
        print("Minimum:", df[col].min())
        print("Maximum:", df[col].max())
