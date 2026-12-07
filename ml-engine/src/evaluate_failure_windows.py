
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

threshold = -0.05
windows = [7, 14, 30, 60]

pipeline = joblib.load(model_path)

# Store all anomaly dates for each drive
alert_dates = {}

# Store March failure dates
failure_dates = {}

files = sorted(
    list(data_dir.glob("2023-01-*.csv"))
    + list(data_dir.glob("2023-02-*.csv"))
    + list(data_dir.glob("2023-03-*.csv"))
)

print("Evaluating failure warning windows...")

for file in files:

    df = pd.read_csv(
        file,
        usecols=["date", "serial_number", "failure"] + features
    )

    df["date"] = pd.to_datetime(df["date"])

    # Record March failures only
    if file.name.startswith("2023-03-"):

        failed = df.loc[
            df["failure"] == 1,
            ["date", "serial_number"]
        ]

        for row in failed.itertuples(index=False):
            failure_dates[row.serial_number] = row.date

    # Detect anomalies using the frozen model and threshold
    scores = pipeline.decision_function(df[features])

    alerts = df.loc[
        scores < threshold,
        ["date", "serial_number"]
    ]

    for row in alerts.itertuples(index=False):

        serial = row.serial_number

        if serial not in alert_dates:
            alert_dates[serial] = set()

        alert_dates[serial].add(row.date)

    print("Processed:", file.name)

print("\n--- FAILURE WARNING WINDOW RESULTS ---")
print("March failed drives:", len(failure_dates))

for window in windows:

    detected = 0

    for serial, failure_date in failure_dates.items():

        dates = alert_dates.get(serial, set())

        for alert_date in dates:

            lead_days = (failure_date - alert_date).days

            if 1 <= lead_days <= window:
                detected += 1
                break

    recall = detected / len(failure_dates) * 100

    print(f"\nWithin {window} days before failure:")
    print("Failed drives alerted:", detected)
    print("Failed drives not alerted in window:",
          len(failure_dates) - detected)
    print("Window recall:", round(recall, 2), "%")
