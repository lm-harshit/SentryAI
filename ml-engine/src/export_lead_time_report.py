
import pandas as pd
import joblib
from pathlib import Path

data_path = Path("ml-engine/data/processed/backblaze_q1_2023.csv.gz")
model_path = Path("ml-engine/models/isolation_forest_q1_2023.joblib")
output_path = Path("ml-engine/data/processed/lead_time_report.csv")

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
alert_counts = {}
failure_dates = {}

print("Generating detailed lead-time report...")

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

        alert_counts[serial] = alert_counts.get(serial, 0) + 1

        if serial not in first_alert or date < first_alert[serial]:
            first_alert[serial] = date

records = []

for serial, failure_date in failure_dates.items():

    alert_date = first_alert.get(serial)

    if alert_date is None:
        continue

    lead_time = (failure_date - alert_date).days

    if lead_time < 0:
        continue

    records.append({
        "serial_number": serial,
        "failure_date": failure_date,
        "first_anomaly_date": alert_date,
        "lead_time_days": lead_time,
        "anomaly_observations": alert_counts[serial]
    })

report = pd.DataFrame(records)

report = report.sort_values(
    "lead_time_days",
    ascending=False
)

output_path.parent.mkdir(parents=True, exist_ok=True)
report.to_csv(output_path, index=False)

print("\n--- REPORT CREATED ---")
print("Failed drives with alerts:", len(report))
print("Drives alerted before failure:",
      (report["lead_time_days"] > 0).sum())
print("Saved to:", output_path)

print("\nTop 10 longest lead times:")
print(report.head(10).to_string(index=False))
