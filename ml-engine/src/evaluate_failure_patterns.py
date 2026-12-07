
import joblib
import pandas as pd
import numpy as np

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_FOLDER = ROOT / "ml-engine/data/raw/data_Q1_2023"

MODEL_PATH = (
    ROOT / "ml-engine/models/isolation_forest_q1_2023.joblib"
)

FEATURES = [
    "smart_5_raw",
    "smart_9_raw",
    "smart_12_raw",
    "smart_194_raw",
    "smart_197_raw",
    "smart_198_raw",
    "smart_199_raw",
    "smart_193_raw"
]

THRESHOLD = -0.05
CRITICAL_THRESHOLD = -0.15

COLUMNS = [
    "date",
    "serial_number",
    "model",
    "failure"
] + FEATURES


def severity(score):

    if score < CRITICAL_THRESHOLD:
        return "Critical"

    if score < THRESHOLD:
        return "Warning"

    return "Normal"


def main():

    print("Loading Q1 Isolation Forest...")
    model = joblib.load(MODEL_PATH)

    daily = {}

    print("\nLoading March telemetry...")

    for day in range(1, 32):

        path = DATA_FOLDER / f"2023-03-{day:02d}.csv"

        if not path.exists():
            continue

        df = pd.read_csv(path, usecols=COLUMNS)

        df = df.dropna(subset=FEATURES).copy()

        df["date"] = pd.to_datetime(df["date"])

        daily[day] = df.set_index("serial_number")

        print(f"Loaded March {day}: {len(df)} records")

    # Identify first recorded failure observation per drive.

    failure_records = []

    for day, df in daily.items():

        failed = df[df["failure"] == 1]

        for serial, row in failed.iterrows():

            failure_records.append({
                "serial": serial,
                "failure_day": day,
                "model_name": row["model"],
                "failure_features": row[FEATURES].to_dict()
            })

    failures = pd.DataFrame(failure_records)

    failures = (
        failures.sort_values("failure_day")
        .drop_duplicates("serial", keep="first")
    )

    print("\nUnique failed drives:", len(failures))

    results = []

    for _, failure in failures.iterrows():

        serial = failure["serial"]
        day = int(failure["failure_day"])

        current = daily[day]

        if serial not in current.index:
            continue

        current_row = current.loc[serial]

        if isinstance(current_row, pd.DataFrame):
            current_row = current_row.iloc[0]

        current_x = pd.DataFrame(
            [current_row[FEATURES].to_dict()],
            columns=FEATURES
        )

        current_score = float(
            model.decision_function(current_x)[0]
        )

        previous_score = np.nan
        previous_features = None

        if day > 1 and (day - 1) in daily:

            previous = daily[day - 1]

            if serial in previous.index:

                previous_row = previous.loc[serial]

                if isinstance(previous_row, pd.DataFrame):
                    previous_row = previous_row.iloc[0]

                previous_x = pd.DataFrame(
                    [previous_row[FEATURES].to_dict()],
                    columns=FEATURES
                )

                previous_score = float(
                    model.decision_function(previous_x)[0]
                )

                previous_features = previous_row[FEATURES]

        results.append({
            "serial": serial,
            "model": failure["model_name"],
            "failure_day": day,
            "previous_score": previous_score,
            "failure_score": current_score,
            "previous_severity": (
                severity(previous_score)
                if not np.isnan(previous_score)
                else "Unavailable"
            ),
            "failure_severity": severity(current_score),
            "previous_features": previous_features,
            "failure_features": current_row[FEATURES]
        })

    result_df = pd.DataFrame(results)

    # Observation-level detection summaries.

    print("\n====================================")
    print("     FAILURE-DAY MODEL RESULTS")
    print("====================================")

    print("Evaluated failed drives:", len(result_df))

    print("\nFailure-day severity:")
    print(result_df["failure_severity"].value_counts())

    print("\nPrevious-day severity:")
    print(result_df["previous_severity"].value_counts())

    comparable = result_df[
        result_df["previous_score"].notna()
    ].copy()

    print("\n====================================")
    print("      PRE-FAILURE DETECTION")
    print("====================================")

    detected_before = comparable[
        comparable["previous_score"] < THRESHOLD
    ]

    print("Drives with previous-day data:", len(comparable))
    print("Detected before failure:", len(detected_before))
    print(
        "Pre-failure detection rate:",
        round(
            len(detected_before) / len(comparable) * 100, 2
        ) if len(comparable) else 0,
        "%"
    )

    print("\n====================================")
    print("       SMART ATTRIBUTE CHANGES")
    print("====================================")

    changes = {feature: [] for feature in FEATURES}

    for _, row in result_df.iterrows():

        previous = row["previous_features"]
        current = row["failure_features"]

        if previous is None:
            continue

        for feature in FEATURES:

            old = previous[feature]
            new = current[feature]

            if pd.notna(old) and pd.notna(new):
                changes[feature].append(new - old)

    for feature, values in changes.items():

        if not values:
            continue

        values = np.array(values, dtype=float)

        print(f"\n{feature}")
        print("Changed drives:", int(np.count_nonzero(values)))
        print("Mean absolute change:", round(np.mean(np.abs(values)), 3))
        print("Median absolute change:", round(np.median(np.abs(values)), 3))

    # Save the complete comparison for further analysis.

    output = ROOT / "ml-engine/data/processed/failure_pattern_results.csv"

    output.parent.mkdir(parents=True, exist_ok=True)

    export = result_df.drop(
        columns=["previous_features", "failure_features"]
    )

    export.to_csv(output, index=False)

    print("\nResults saved to:", output)


if __name__ == "__main__":
    main()
