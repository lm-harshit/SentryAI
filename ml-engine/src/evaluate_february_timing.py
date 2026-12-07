
import pandas as pd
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

thresholds = [-0.15, -0.10, -0.05, 0.00, 0.02, 0.05]

pipeline = joblib.load(model_path)

first_alert = {t: {} for t in thresholds}
failure_dates = {}

files = sorted(data_dir.glob("2023-02-*.csv"))

print("Running timing-aware February evaluation...")

for file in files:

    df = pd.read_csv(
        file,
        usecols=["date", "serial_number", "failure"] + features
    )

    df["date"] = pd.to_datetime(df["date"])

    failed = df[df["failure"] == 1]

    for row in failed.itertuples(index=False):
        failure_dates[row.serial_number] = row.date

    scores = pipeline.decision_function(df[features])

    for threshold in thresholds:

        alerts = df.loc[
            scores < threshold,
            ["date", "serial_number"]
        ]

        for row in alerts.itertuples(index=False):

            serial = row.serial_number
            date = row.date

            previous = first_alert[threshold].get(serial)

            if previous is None or date < previous:
                first_alert[threshold][serial] = date

    print("Processed:", file.name)

print("\n--- TIMING-AWARE RESULTS ---")
print("Unique failed drives:", len(failure_dates))

for threshold in thresholds:

    detected_before = 0
    detected_same_day = 0
    detected_after = 0

    for serial, failure_date in failure_dates.items():

        alert_date = first_alert[threshold].get(serial)

        if alert_date is None:
            continue

        if alert_date < failure_date:
            detected_before += 1

        elif alert_date == failure_date:
            detected_same_day += 1

        else:
            detected_after += 1

    missed = (
        len(failure_dates)
        - detected_before
        - detected_same_day
        - detected_after
    )

    print(f"\nThreshold: {threshold}")
    print("Detected before failure:", detected_before)
    print("Detected on failure day:", detected_same_day)
    print("First alert after failure:", detected_after)
    print("No alerts:", missed)

    print(
        "Pre-failure recall:",
        round(detected_before / len(failure_dates) * 100, 2),
        "%"
    )
