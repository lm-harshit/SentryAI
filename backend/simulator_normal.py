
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
    / "simulator_cache_normal.json"
)

API_URL = f"{API_BASE_URL}/predict"
INTERVAL = 2

# Six selected drives available throughout March 1-7, 2023
NODES = {
    "NODE-01": "10A0A0G5F97G",
    "NODE-02": "2AGNEK0Y",
    "NODE-03": "2CHUSWWP",
    "NODE-04": "51T0A47LFVGG",
    "NODE-05": "X0GDYMVC",
    "NODE-06": "ZL2MD6LT"
}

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


def load_telemetry():

    if CACHE_FILE.exists():
        print("Loading cached March telemetry...")

        with open(CACHE_FILE, "r") as file:
            records = json.load(file)

        print("Cached telemetry loaded successfully.")
        return records

    print("Preparing six-node March telemetry...")
    print("Reading historical Backblaze data. This may take a moment.")

    records_by_day = []

    for day in range(1, 8):

        file_path = DATA_FOLDER / f"2023-03-{day:02d}.csv"

        if not file_path.exists():
            raise FileNotFoundError(
                f"March data file not found: {file_path}"
            )

        df = pd.read_csv(file_path, usecols=COLUMNS)

        df = df[
            df["serial_number"].isin(NODES.values())
        ]

        day_records = {}

        for node_id, serial in NODES.items():

            row = df[df["serial_number"] == serial]

            if row.empty:
                raise ValueError(
                    f"Missing drive {serial} on March {day}"
                )

            record = row.iloc[0]

            if record[FEATURES].isna().any():
                raise ValueError(
                    f"Missing SMART features for {serial} on March {day}"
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

    print("\nMarch telemetry cache created successfully.")

    return records_by_day


def run_simulator(once=False, interval=INTERVAL):

    verify_simulator_target(requests)
    records_by_day = load_telemetry()

    print("\n====================================")
    print("       SENTRYAI SIX-NODE SIMULATOR")
    print("====================================")

    print("Dataset: Backblaze March 2023")
    print("Nodes:", len(NODES))
    print("Historical days:", len(records_by_day))
    print("API:", API_URL)
    print("Interval:", interval, "seconds")
    print("Press CTRL+C to stop.\n")

    cycle = 0

    while True:

        simulation_session = uuid4().hex
        for day_index, day_records in enumerate(records_by_day):

            cycle += 1

            print(f"\n========== REPLAY CYCLE {cycle} ==========")
            print(
                f"Historical date: March {day_index + 1}, 2023"
            )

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

                    status = result["status"]
                    score = result["anomaly_score"]

                    print(
                        f"{node_id} | "
                        f"{telemetry['serial_number']} | "
                        f"Score: {score:.6f} | "
                        f"Status: {status}"
                    )

                except requests.RequestException as error:

                    print(
                        f"{node_id} | API ERROR: {error}"
                    )

                    raise

            print(
                f"Six nodes processed. "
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
        print("\nSentryAI simulator stopped.")
