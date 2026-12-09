
import argparse
import time
import json
from pathlib import Path
from uuid import uuid4

import pandas as pd
import requests

if __package__:
    from .config import API_BASE_URL, verify_simulator_target
else:
    from config import API_BASE_URL, verify_simulator_target

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FOLDER = (
    PROJECT_ROOT
    / "ml-engine"
    / "data"
    / "raw"
    / "data_Q1_2023"
)

CACHE_FILE = (
    PROJECT_ROOT
    / "backend"
    / "data"
    / "simulator_cache_alerts.json"
)

API_URL = f"{API_BASE_URL}/predict"
INTERVAL = 2

START_DAY = 8
END_DAY = 15

# Six drives selected from actual March score histories.

NODES = {
    "NODE-01": "ZA16T0LJ",
    "NODE-02": "ZA180QNZ",
    "NODE-03": "ZA180Q9F",
    "NODE-04": "ZLW1SY7L",
    "NODE-05": "ZDEB34HP",
    "NODE-06": "ZA11X9Z9"
}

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


def load_telemetry():

    if CACHE_FILE.exists():

        print("Loading cached March alert telemetry...")

        with open(CACHE_FILE, "r") as file:
            records = json.load(file)

        print("Alert cache loaded successfully.")

        return records

    print("\nPreparing March 8-15 telemetry...")

    records_by_day = []

    for day in range(START_DAY, END_DAY + 1):

        file_path = DATA_FOLDER / f"2023-03-{day:02d}.csv"

        if not file_path.exists():
            raise FileNotFoundError(
                f"Missing data file: {file_path}"
            )

        df = pd.read_csv(
            file_path,
            usecols=COLUMNS
        )

        df = df[
            df["serial_number"].isin(NODES.values())
        ]

        day_records = {}

        for node_id, serial in NODES.items():

            row = df[
                df["serial_number"] == serial
            ]

            if row.empty:
                raise ValueError(
                    f"Missing drive {serial} on March {day}"
                )

            record = row.iloc[0]

            if record[FEATURES].isna().any():
                raise ValueError(
                    f"Missing SMART features for "
                    f"{serial} on March {day}"
                )

            day_records[node_id] = {
                "node_id": node_id,
                "serial_number": serial,
                "model": str(record["model"]),
                "date": str(record["date"]),
                "failure": int(record["failure"]),
                **{
                    feature: float(record[feature])
                    for feature in FEATURES
                }
            }

        records_by_day.append(day_records)

        print(f"Prepared March {day}: 6 nodes")

    CACHE_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(CACHE_FILE, "w") as file:
        json.dump(records_by_day, file)

    print("\nAlert telemetry cache created successfully.")

    return records_by_day


def run_simulator(once=False, interval=INTERVAL):

    verify_simulator_target(requests)
    records_by_day = load_telemetry()

    print("\n====================================")
    print("       SENTRYAI ALERT SIMULATOR")
    print("====================================")

    print("Dataset: Backblaze Q1 2023")
    print("Period: March 8-15")
    print("Nodes:", len(NODES))
    print("API:", API_URL)
    print("Interval:", interval, "seconds")

    print("\nClassification thresholds:")
    print("Warning boundary:", ANOMALY_THRESHOLD)
    print("Critical boundary:", CRITICAL_THRESHOLD)

    print("\nPress CTRL+C to stop.\n")

    cycle = 0

    while True:

        simulation_session = uuid4().hex
        for day_index, day_records in enumerate(records_by_day):

            cycle += 1
            historical_day = START_DAY + day_index

            print(
                f"\n========== REPLAY CYCLE {cycle} =========="
            )

            print(
                f"Historical date: March {historical_day}, 2023"
            )

            counts = {
                "Normal": 0,
                "Warning": 0,
                "Critical": 0
            }

            for node_id, telemetry in day_records.items():

                try:

                    response = requests.post(
                        API_URL,
                        json={**telemetry, "simulation_session": simulation_session},
                        timeout=10,
                        allow_redirects=False,
                    )

                    response.raise_for_status()

                    result = response.json()

                    score = float(result["anomaly_score"])

                    severity = get_severity(score)

                    counts[severity] += 1

                    print(
                        f"{node_id} | "
                        f"{telemetry['serial_number']} | "
                        f"Score: {score:.6f} | "
                        f"Severity: {severity} | "
                        f"Historical Failure Label: {result['actual_failure']}"
                    )
                    if result["deterioration"]["severe"]:
                        print("  Severe Deterioration Detected")
                    if result["actual_failure"] == 1:
                        print("  Recorded Historical Failure")

                except requests.RequestException as error:

                    print(f"{node_id} | API ERROR: {error}")
                    raise

                except (KeyError, TypeError, ValueError) as error:

                    print(f"{node_id} | INVALID RESPONSE: {error}")
                    raise

            print("\nDaily severity distribution:")

            for severity, count in counts.items():
                print(f"{severity}: {count}")

            print(
                f"\nSix nodes processed. "
                f"Waiting {interval} seconds..."
            )

            if once and day_index == len(records_by_day) - 1:
                return
            time.sleep(interval)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true", help="Replay the cache once and exit.")
    parser.add_argument("--interval", type=float, default=INTERVAL, help="Seconds between days.")
    args = parser.parse_args()
    if args.interval < 0:
        parser.error("--interval must be nonnegative")

    try:
        run_simulator(once=args.once, interval=args.interval)

    except KeyboardInterrupt:
        print("\nSentryAI alert simulator stopped.")
