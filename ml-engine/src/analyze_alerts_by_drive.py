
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

drive_alert_counts = {}
failure_drives = set()

total_alerts = 0
total_failures = 0

print("Analyzing March alerts by drive...")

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

    scores = pipeline.decision_function(chunk[features])

    alerts = chunk.loc[scores < threshold, "serial_number"]

    counts = alerts.value_counts()

    for serial, count in counts.items():
        drive_alert_counts[serial] = (
            drive_alert_counts.get(serial, 0) + int(count)
        )

    failed = chunk.loc[
        chunk["failure"] == 1, "serial_number"
    ]

    failure_drives.update(failed.tolist())

    total_alerts += len(alerts)
    total_failures += len(failed)

alert_drives = set(drive_alert_counts)

detected_failure_drives = alert_drives & failure_drives

print("\n--- DRIVE LEVEL ALERT ANALYSIS ---")
print("Total anomaly observations:", total_alerts)
print("Unique drives with alerts:", len(alert_drives))
print("Unique drives with recorded failures:", len(failure_drives))
print("Failed drives flagged at least once:", len(detected_failure_drives))
print("Unique alert drives without recorded failure:", 
      len(alert_drives - failure_drives))

print("\nAlerts per flagged drive:")
print(pd.Series(drive_alert_counts).describe())
