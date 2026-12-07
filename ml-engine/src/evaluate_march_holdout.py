
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

data_dir = Path("ml-engine/data/raw/data_Q1_2023")
model_path = Path("ml-engine/models/isolation_forest_january.joblib")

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

threshold = -0.05

pipeline = joblib.load(model_path)

files = sorted(data_dir.glob("2023-03-*.csv"))

tp = fp = fn = tn = 0

first_alert = {}
failure_dates = {}

total_rows = 0
total_alerts = 0

print("Running March holdout evaluation...")
print("Model: January-trained Isolation Forest")
print("Frozen threshold:", threshold)

for file in files:

    df = pd.read_csv(
        file,
        usecols=["date", "serial_number", "failure"] + features
    )

    df["date"] = pd.to_datetime(df["date"])

    scores = pipeline.decision_function(df[features])
    predicted = scores < threshold
    actual = df["failure"].fillna(0).to_numpy() == 1

    tp += int(np.sum(predicted & actual))
    fp += int(np.sum(predicted & ~actual))
    fn += int(np.sum(~predicted & actual))
    tn += int(np.sum(~predicted & ~actual))

    total_rows += len(df)
    total_alerts += int(np.sum(predicted))

    failed = df.loc[
        df["failure"] == 1,
        ["date", "serial_number"]
    ]

    for row in failed.itertuples(index=False):
        failure_dates[row.serial_number] = row.date

    alerts = df.loc[
        predicted,
        ["date", "serial_number"]
    ]

    for row in alerts.itertuples(index=False):

        serial = row.serial_number
        date = row.date

        previous = first_alert.get(serial)

        if previous is None or date < previous:
            first_alert[serial] = date

    print("Processed:", file.name)

unique_failed = len(failure_dates)
unique_alerted = len(first_alert)

before = same_day = after = missed = 0

for serial, failure_date in failure_dates.items():

    alert_date = first_alert.get(serial)

    if alert_date is None:
        missed += 1
    elif alert_date < failure_date:
        before += 1
    elif alert_date == failure_date:
        same_day += 1
    else:
        after += 1

precision = tp / (tp + fp) if tp + fp else 0
recall = tp / (tp + fn) if tp + fn else 0
f1 = (
    2 * precision * recall / (precision + recall)
    if precision + recall else 0
)

print("\n--- MARCH HOLDOUT RESULTS ---")

print("Total observations:", total_rows)
print("Total anomaly observations:", total_alerts)

print("\nObservation-level metrics:")
print("TP:", tp)
print("FP:", fp)
print("FN:", fn)
print("TN:", tn)
print("Precision:", round(precision * 100, 4), "%")
print("Recall:", round(recall * 100, 2), "%")
print("F1:", round(f1 * 100, 4), "%")
print("Anomaly rate:", round(total_alerts / total_rows * 100, 2), "%")

print("\nDrive-level timing results:")
print("Unique failed drives:", unique_failed)
print("Unique drives alerted:", unique_alerted)
print("Detected before failure:", before)
print("Detected on failure day:", same_day)
print("First alert after failure:", after)
print("No alerts:", missed)

print(
    "Pre-failure recall:",
    round(before / unique_failed * 100, 2),
    "%"
)
