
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

drive_alerts = {
    threshold: set() for threshold in thresholds
}

failed_drives = set()

print("Evaluating February drive-level performance...")

files = sorted(data_dir.glob("2023-02-*.csv"))

for file in files:

    df = pd.read_csv(
        file,
        usecols=["serial_number", "failure"] + features
    )

    failed_drives.update(
        df.loc[df["failure"] == 1, "serial_number"].dropna()
    )

    scores = pipeline.decision_function(df[features])

    for threshold in thresholds:

        alerted = df.loc[
            scores < threshold,
            "serial_number"
        ].dropna()

        drive_alerts[threshold].update(alerted)

    print("Processed:", file.name)

print("\n--- FEBRUARY DRIVE-LEVEL RESULTS ---")
print("Unique failed drives:", len(failed_drives))

for threshold in thresholds:

    alerted = drive_alerts[threshold]

    detected = alerted & failed_drives
    missed = failed_drives - alerted

    precision = (
        len(detected) / len(alerted) * 100
        if alerted else 0
    )

    recall = (
        len(detected) / len(failed_drives) * 100
        if failed_drives else 0
    )

    print(f"\nThreshold: {threshold}")
    print("Unique drives alerted:", len(alerted))
    print("Failed drives detected:", len(detected))
    print("Failed drives missed:", len(missed))
    print("Drive-level precision:", round(precision, 2), "%")
    print("Drive-level recall:", round(recall, 2), "%")
