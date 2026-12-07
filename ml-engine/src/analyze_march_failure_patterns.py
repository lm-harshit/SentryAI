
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

COLUMNS = [
    "date",
    "serial_number",
    "model",
    "failure"
] + FEATURES


def main():

    print("Scanning March 2023 failure records...")

    daily_frames = []

    for day in range(1, 32):

        file_path = (
            DATA_FOLDER / f"2023-03-{day:02d}.csv"
        )

        if not file_path.exists():
            continue

        df = pd.read_csv(
            file_path,
            usecols=COLUMNS
        )

        failed = df[df["failure"] == 1].copy()

        if not failed.empty:

            failed["date"] = pd.to_datetime(
                failed["date"]
            )

            daily_frames.append(failed)

        print(
            f"March {day:02d}: "
            f"{len(failed)} recorded failures"
        )

    if not daily_frames:
        print("No failure records found.")
        return

    all_failures = pd.concat(
        daily_frames,
        ignore_index=True
    )

    # Find the first recorded failure observation
    # for each drive during March.

    first_failures = (
        all_failures
        .sort_values("date")
        .drop_duplicates(
            subset="serial_number",
            keep="first"
        )
    )

    print("\n======================================")
    print("       MARCH FAILURE SUMMARY")
    print("======================================")

    print(
        "Unique drives with recorded failure:",
        len(first_failures)
    )

    print("\nFailure dates:")

    print(
        first_failures["date"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    # Keep only drives with complete SMART data
    # on the recorded failure observation.

    complete = first_failures.dropna(
        subset=FEATURES
    )

    print("\nDrives with complete failure-day SMART data:")
    print(len(complete))

    print("\n======================================")
    print("     SAMPLE FAILED DRIVES")
    print("======================================")

    sample = complete.head(20)

    print(
        sample[
            [
                "date",
                "serial_number",
                "model",
                "failure"
            ] + FEATURES
        ].to_string(index=False)
    )

    print("\n======================================")
    print("        ANALYSIS COMPLETE")
    print("======================================")


if __name__ == "__main__":
    main()
