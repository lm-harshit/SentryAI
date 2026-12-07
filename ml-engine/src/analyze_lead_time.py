
import pandas as pd
import joblib
from pathlib import Path

data_path = Path("ml-engine/data/processed/backblaze_q1_2023.csv.gz")
model_path = Path("ml-engine/models/isolation_forest_q1_2023.joblib")

features = [
    "smart_5_raw",
    "smart_9_raw",
    "smart_12_raw",
    "smart_194_raw",
    "smart_197_raw",
    "smart_198_raw",
    "smart_199_raw",
    "smart_193_raw"
]

threshold = -0.10

pipeline = joblib.load(model_path)

first_alert = {}
failure_dates = {}

print("Analyzing lead time...")

for chunk in pd.read_csv(
    data_path,
    compression="gzip",
    chunksize=100_000,
    usecols=["date", "serial_number", "failure"] + features
):

    chunk["date"] = pd.to_datetime(chunk["date"])

    chunk = chunk[chunk["date"] >= "2023-03-01"]

    if chunk.empty:
        continue

    failed = chunk[chunk["failure"] == 1]

    for row in failed.itertuples():
        failure_dates[row.serial_number] = row.date

    scores = pipeline.decision_function(chunk[features])

    alerts = chunk.loc[
        scores < threshold,
        ["date", "serial_number"]
    ]

    for row in alerts.itertuples(index=False):
        serial = row.serial_number
        date = row.date

        if serial not in first_alert or date < first_alert[serial]:
            first_alert[serial] = date

print("\n--- LEAD TIME ANALYSIS ---")

lead_times = []

for serial, failure_date in failure_dates.items():

    if serial in first_alert:

        alert_date = first_alert[serial]

        lead_time = (failure_date - alert_date).days

        if lead_time >= 0:
            lead_times.append(lead_time)

lead_times = pd.Series(lead_times)

print("Failed drives:", len(failure_dates))
print("Failed drives with alerts:", len(lead_times))

if len(lead_times) > 0:

    print("\nLead time distribution (days):")
    print(lead_times.describe())

    print("\nLead time categories:")

    print("Same day:", (lead_times == 0).sum())
    print("1-7 days:", lead_times.between(1, 7).sum())
    print("8-14 days:", lead_times.between(8, 14).sum())
    print("15+ days:", (lead_times >= 15).sum())

    print("\nUnique drives detected before failure:",
          (lead_times > 0).sum())
