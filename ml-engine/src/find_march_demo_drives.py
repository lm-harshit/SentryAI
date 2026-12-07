
import joblib
import pandas as pd

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FOLDER = (
    PROJECT_ROOT / "ml-engine" / "data" /
    "raw" / "data_Q1_2023"
)

MODEL_PATH = (
    PROJECT_ROOT / "ml-engine" / "models" /
    "isolation_forest_q1_2023.joblib"
)

START_DAY = 8
END_DAY = 15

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

COLUMNS = [
    "date",
    "serial_number",
    "model",
    "failure"
] + FEATURES


def get_severity(score):

    if score < CRITICAL_THRESHOLD:
        return "Critical"

    if score < ANOMALY_THRESHOLD:
        return "Warning"

    return "Normal"


def main():

    print("Loading Q1 Isolation Forest...")
    pipeline = joblib.load(MODEL_PATH)

    daily_results = []

    common_drives = None

    print("\nScanning March 8-15...")

    # Evaluate every day's actual SMART telemetry.

    for day in range(START_DAY, END_DAY + 1):

        path = DATA_FOLDER / f"2023-03-{day:02d}.csv"

        print(f"\nProcessing March {day}...")

        df = pd.read_csv(path, usecols=COLUMNS)

        df = df.dropna(subset=FEATURES).copy()

        drives = set(df["serial_number"].unique())

        if common_drives is None:
            common_drives = drives
        else:
            common_drives &= drives

        scores = pipeline.decision_function(df[FEATURES])

        result = pd.DataFrame({
            "serial_number": df["serial_number"].values,
            "model": df["model"].values,
            f"failure_{day}": df["failure"].astype(int).values,
            f"score_{day}": scores
        })

        daily_results.append(result)

        print("Complete SMART records:", len(df))

    print("\nDrives available on all eight days:", len(common_drives))

    # Combine daily results using only common drives.

    history = None

    for result in daily_results:

        result = result[
            result["serial_number"].isin(common_drives)
        ]

        if history is None:
            history = result
        else:
            history = history.merge(
                result,
                on="serial_number",
                how="inner",
                suffixes=("", "_duplicate")
            )

            duplicate_columns = [
                col for col in history.columns
                if col.endswith("_duplicate")
            ]

            history.drop(
                columns=duplicate_columns,
                inplace=True
            )

    score_columns = [
        f"score_{day}"
        for day in range(START_DAY, END_DAY + 1)
    ]

    failure_columns = [
        f"failure_{day}"
        for day in range(START_DAY, END_DAY + 1)
    ]

    # Calculate actual severity for every day.

    severity_columns = []

    for day in range(START_DAY, END_DAY + 1):

        column = f"severity_{day}"

        history[column] = history[
            f"score_{day}"
        ].apply(get_severity)

        severity_columns.append(column)

    history["mean_score"] = history[score_columns].mean(axis=1)

    history["score_range"] = (
        history[score_columns].max(axis=1)
        - history[score_columns].min(axis=1)
    )

    history["severity_changes"] = history.apply(
        lambda row: sum(
            row[severity_columns[i]] != row[severity_columns[i - 1]]
            for i in range(1, len(severity_columns))
        ),
        axis=1
    )

    history["normal_days"] = (
        history[severity_columns] == "Normal"
    ).sum(axis=1)

    history["warning_days"] = (
        history[severity_columns] == "Warning"
    ).sum(axis=1)

    history["critical_days"] = (
        history[severity_columns] == "Critical"
    ).sum(axis=1)

    # Select representative patterns.
    # These are preferences, NOT fixed severity quotas.

    selected = []
    selection_reasons = []

    def add_candidate(candidates, reason):

        if candidates.empty or len(selected) >= 6:
            return

        for index in candidates.index:

            serial = candidates.loc[index, "serial_number"]

            already_selected = any(
                history.loc[selected_index, "serial_number"] == serial
                for selected_index in selected
            )

            if not already_selected:

                selected.append(index)
                selection_reasons.append(reason)

                print(
                    f"Selected {serial}: {reason}"
                )

                return

    print("\nSelecting drives from actual score histories...")

    # Persistent critical behaviour.

    persistent_critical = history[
        (history["critical_days"] == 8)
    ].sort_values(
        ["mean_score", "score_range"],
        ascending=[True, False]
    )

    add_candidate(
        persistent_critical,
        "Persistent Critical behaviour"
    )

    # Drives whose severity changes during the period.

    changing = history[
        history["severity_changes"] > 0
    ].sort_values(
        ["severity_changes", "score_range"],
        ascending=[False, False]
    )

    add_candidate(
        changing,
        "Severity transition during March 8-15"
    )

    # Persistent warning behaviour.

    persistent_warning = history[
        history["warning_days"] == 8
    ].sort_values(
        ["mean_score", "score_range"],
        ascending=[True, False]
    )

    add_candidate(
        persistent_warning,
        "Persistent Warning behaviour"
    )

    # Persistent normal behaviour.

    persistent_normal = history[
        history["normal_days"] == 8
    ].sort_values(
        ["mean_score", "score_range"],
        ascending=[False, False]
    )

    add_candidate(
        persistent_normal,
        "Persistent Normal behaviour"
    )

    # Highly variable anomaly scores.

    variable = history.sort_values(
        ["score_range", "severity_changes"],
        ascending=[False, False]
    )

    add_candidate(
        variable,
        "Largest score variation"
    )

    # Strongest average anomaly scores.

    strongest = history.sort_values(
        "mean_score",
        ascending=True
    )

    add_candidate(
        strongest,
        "Strongest average anomaly score"
    )

    # Fill any remaining slots with distinct drives
    # showing interesting score histories.

    fallback = history.sort_values(
        ["severity_changes", "score_range"],
        ascending=[False, False]
    )

    for index in fallback.index:

        if len(selected) >= 6:
            break

        serial = history.loc[index, "serial_number"]

        if not any(
            history.loc[i, "serial_number"] == serial
            for i in selected
        ):

            selected.append(index)
            selection_reasons.append(
                "Additional representative score history"
            )

    if not selected:
        print("No suitable drives found.")
        return

    chosen = history.loc[selected].copy()

    print("\n====================================")
    print("     FINAL REPRESENTATIVE DRIVES")
    print("====================================")

    for node_number, (index, row) in enumerate(
        chosen.iterrows(), start=1
    ):

        reason = selection_reasons[node_number - 1]

        print(f"\nNODE-0{node_number}")
        print("Serial:", row["serial_number"])
        print("Model:", row["model"])
        print("Selection reason:", reason)
        print("Mean score:", round(row["mean_score"], 6))
        print("Score range:", round(row["score_range"], 6))
        print("Severity changes:", row["severity_changes"])

        print("\nDaily history:")

        for day in range(START_DAY, END_DAY + 1):

            print(
                f"March {day} | "
                f"Score: {row[f'score_{day}']:.6f} | "
                f"Status: {row[f'severity_{day}']} | "
                f"Actual failure: {int(row[f'failure_{day}'])}"
            )

    print("\n====================================")
    print("       FINAL SEVERITY DISTRIBUTION")
    print("====================================")

    final_day = END_DAY

    final_counts = chosen[
        f"severity_{final_day}"
    ].value_counts()

    print(final_counts)

    print("\nDiscovery completed successfully.")


if __name__ == "__main__":
    main()
