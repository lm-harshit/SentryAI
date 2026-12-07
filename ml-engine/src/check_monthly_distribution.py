
import pandas as pd

file_path = "ml-engine/data/processed/backblaze_q1_2023.csv.gz"

monthly_stats = {}

for chunk in pd.read_csv(
    file_path,
    compression="gzip",
    chunksize=100_000,
    usecols=["date", "failure"]
):
    chunk["date"] = pd.to_datetime(chunk["date"])

    chunk["month"] = chunk["date"].dt.month

    stats = chunk.groupby("month").agg(
        observations=("failure", "size"),
        failures=("failure", "sum")
    )

    for month, row in stats.iterrows():
        if month not in monthly_stats:
            monthly_stats[month] = {
                "observations": 0,
                "failures": 0
            }

        monthly_stats[month]["observations"] += int(row["observations"])
        monthly_stats[month]["failures"] += int(row["failures"])


print("\n--- MONTHLY DATASET DISTRIBUTION ---")

for month in sorted(monthly_stats):
    stats = monthly_stats[month]

    print(f"\nMonth: {month}")
    print("Observations:", stats["observations"])
    print("Failure records:", stats["failures"])
