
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
pipeline = joblib.load(model_path)

first_alert = {}
failure_dates = {}

files = sorted(
    list(data_dir.glob("2023-02-*.csv"))
    + list(data_dir.glob("2023-03-*.csv"))
)

print("Analyzing February-March warning history...")

for file in files:

    df = pd.read_csv(
        file,
        usecols=["date", "serial_number", "failure"] + features
    )

    df["date"] = pd.to_datetime(df["date"])

    # Record only March failures
    if file.name.startswith("2023-03-"):

        failed = df.loc[
            df["failure"] == 1,
            ["date", "serial_number"]
        ]

        for row in failed.itertuples(index=False):
            failure_dates[row.serial_number] = row.date

    # Find alerts throughout February and March
    scores = pipeline.decision_function(df[features])

    alerts = df.loc[
        scores < threshold,
        ["date", "serial_number"]
    ]

    for row in alerts.itertuples(index=False):

        serial = row.serial_number
        date = row.date

        previous = first_alert.get(serial)

        if previous is None or date < previous:
            first_alert[serial] = date

    print("Processed:", file.name)

records = []

for serial, failure_date in failure_dates.items():

    alert_date = first_alert.get(serial)

    lead_time = (
        (failure_date - alert_date).days
        if alert_date is not None
        else None
    )

    records.append({
        "serial_number": serial,
        "failure_date": failure_date,
        "first_alert_date": alert_date,
        "lead_time_days": lead_time
    })

report = pd.DataFrame(records)

output_path = Path(
    "ml-engine/data/processed/march_full_history_lead_time.csv"
)

output_path.parent.mkdir(parents=True, exist_ok=True)
report.to_csv(output_path, index=False)

early = report[report["lead_time_days"] > 0]
same_day = report[report["lead_time_days"] == 0]

print("\n--- FULL HISTORY LEAD-TIME RESULTS ---")
print("March failed drives:", len(report))
print("Detected before failure:", len(early))
print("Detected same day:", len(same_day))
print("No alerts:", report["first_alert_date"].isna().sum())

if not early.empty:

    print("\nLead time:")
    print("Mean:", round(early["lead_time_days"].mean(), 2))
    print("Median:", round(early["lead_time_days"].median(), 2))
    print("Minimum:", early["lead_time_days"].min())
    print("Maximum:", early["lead_time_days"].max())

    print("\nDistribution:")
    print("1-7 days:",
          ((early["lead_time_days"] >= 1) &
           (early["lead_time_days"] <= 7)).sum())

    print("8-14 days:",
          ((early["lead_time_days"] >= 8) &
           (early["lead_time_days"] <= 14)).sum())

    print("15+ days:",
          (early["lead_time_days"] >= 15).sum())

print("\nReport saved to:", output_path)
