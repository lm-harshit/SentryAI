
import joblib
import pandas as pd

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FOLDER = (
    PROJECT_ROOT
    / "ml-engine"
    / "data"
    / "raw"
    / "data_Q1_2023"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "ml-engine"
    / "models"
    / "isolation_forest_q1_2023.joblib"
)

SERIAL = "ZDEB34HP"

ANOMALY_THRESHOLD = -0.05
CRITICAL_THRESHOLD = -0.15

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

IMPORTANT_FEATURES = [
    "smart_5_raw",
    "smart_197_raw",
    "smart_198_raw"
]


def get_record(day):

    file_path = (
        DATA_FOLDER / f"2023-03-{day:02d}.csv"
    )

    df = pd.read_csv(
        file_path,
        usecols=["serial_number", "failure"] + FEATURES
    )

    row = df[
        df["serial_number"] == SERIAL
    ]

    if row.empty:
        raise ValueError(
            f"Drive {SERIAL} not found on March {day}"
        )

    if row[FEATURES].isna().any().any():
        raise ValueError(
            f"Missing SMART values on March {day}"
        )

    return row.iloc[0]


def get_severity(score):

    if score < CRITICAL_THRESHOLD:
        return "Critical"

    if score < ANOMALY_THRESHOLD:
        return "Warning"

    return "Normal"


def evaluate(pipeline, name, telemetry):

    score = float(
        pipeline.decision_function(telemetry)[0]
    )

    print(f"\n{name}")
    print("-" * 55)

    print(f"Anomaly score : {score:.6f}")
    print(f"Severity      : {get_severity(score)}")

    return score


def main():

    print("Loading Q1 Isolation Forest...")

    pipeline = joblib.load(MODEL_PATH)

    march14 = get_record(14)
    march15 = get_record(15)

    original = pd.DataFrame(
        [march15[FEATURES].to_dict()],
        columns=FEATURES
    )

    previous = march14[FEATURES].to_dict()

    print("\n======================================")
    print(" NODE-05 SMART SENSITIVITY EXPERIMENT")
    print("======================================")

    print("Drive:", SERIAL)
    print("March 14 failure label:", int(march14["failure"]))
    print("March 15 failure label:", int(march15["failure"]))

    print("\n--- ORIGINAL SMART VALUES ---")

    print(
        pd.DataFrame({
            "March 14": march14[FEATURES],
            "March 15": march15[FEATURES]
        })
    )

    print("\n======================================")
    print("       BASELINE PREDICTION")
    print("======================================")

    baseline = evaluate(
        pipeline,
        "Original March 15 telemetry",
        original
    )

    results = {}

    print("\n======================================")
    print("     INDIVIDUAL FEATURE TESTS")
    print("======================================")

    for feature in IMPORTANT_FEATURES:

        modified = original.copy()

        # Replace one March 15 feature
        # with its actual March 14 value.

        modified.loc[0, feature] = previous[feature]

        results[feature] = evaluate(
            pipeline,
            f"Reverted {feature} to March 14 value",
            modified
        )

    print("\n======================================")
    print("       COMBINED FEATURE TEST")
    print("======================================")

    modified_all = original.copy()

    for feature in IMPORTANT_FEATURES:

        modified_all.loc[0, feature] = previous[feature]

    combined_score = evaluate(
        pipeline,
        "All three SMART values reverted to March 14",
        modified_all
    )

    print("\n======================================")
    print("          RESULT COMPARISON")
    print("======================================")

    print(f"\nOriginal March 15 score: {baseline:.6f}")

    for feature, score in results.items():

        print(
            f"{feature}: {score:.6f} "
            f"(change: {score - baseline:+.6f})"
        )

    print(
        f"All three reverted: {combined_score:.6f} "
        f"(change: {combined_score - baseline:+.6f})"
    )

    print("\n======================================")
    print("          EXPERIMENT COMPLETE")
    print("======================================")

    print(
        "\nNote: These are controlled sensitivity tests, "
        "not actual historical predictions."
    )

    print(
        "Failure labels were not passed to the model."
    )


if __name__ == "__main__":
    main()
