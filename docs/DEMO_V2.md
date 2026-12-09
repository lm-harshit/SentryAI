# SentryAI V2 demo

Run these commands from `C:\Projects\SentryAI-V2`. V2 uses frontend port 5174, API port 8001, and the `sentryai_v2` database on the existing MongoDB server at port 27017. The backend fixes the database name independently of the connection URI.

## Install

```powershell
Set-Location C:\Projects\SentryAI-V2
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install fastapi==0.165.1 uvicorn==0.55.0 pymongo==4.20.2 pandas==3.1.1 scikit-learn==1.9.1 joblib==1.6.0 requests==2.34.2 pydantic==2.14.4 numpy==2.4.6
npm.cmd --prefix frontend ci
```

Use Python 3.11, as in verification. If Python is available only through the existing V1 virtual environment, use `& 'C:\Projects\SentryAI\ml-engine\venv\Scripts\python.exe' -B` in place of `.\.venv\Scripts\python.exe` for the runtime commands below. This reuses installed packages without installing into the V1 environment.

## Run V1 on ports 5173 and 8000

Use the existing V1 installation and MongoDB service. If V1 is already running, leave it running. Use one PowerShell window per command block.

```powershell
Set-Location C:\Projects\SentryAI
.\ml-engine\venv\Scripts\python.exe -B -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

```powershell
Set-Location C:\Projects\SentryAI
npm.cmd --prefix frontend run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

Open `http://127.0.0.1:5173`. V1 uses the `sentryai` database. If you want to record a replay in V1, run one of these commands from the V1 root. Both write to V1 through port 8000.

```powershell
.\ml-engine\venv\Scripts\python.exe -B -m backend.simulator_normal
.\ml-engine\venv\Scripts\python.exe -B -m backend.simulator_alerts
```

## Run V2 on ports 5174 and 8001

From the V2 root, run each command in its own PowerShell window. Start MongoDB if its service is stopped. Start one simulator at a time so the six node cards reflect the intended replay.

```powershell
Set-Location C:\Projects\SentryAI-V2
.\.venv\Scripts\python.exe -B -m uvicorn backend.main:app --host 127.0.0.1 --port 8001
```

```powershell
Set-Location C:\Projects\SentryAI-V2
npm.cmd --prefix frontend run dev -- --host 127.0.0.1
```

```powershell
Set-Location C:\Projects\SentryAI-V2
.\.venv\Scripts\python.exe -B -m backend.simulator_normal --once
.\.venv\Scripts\python.exe -B -m backend.simulator_alerts --once
```

Open `http://localhost:5174`. Select **View details** on a node card or open a row in Anomaly Analysis. Append `--once` to a simulator command for a single pass, or `--once --interval 0` for a quick verification. The included caches cover March 1–7 and March 8–15 and require no raw data.

The optional settings are `SENTRYAI_V2_MONGO_URI` for the backend MongoDB connection, `SENTRYAI_V2_FRONTEND_ORIGINS` for comma-separated browser origins, `VITE_SENTRYAI_V2_API_URL` for the frontend API base URL and `SENTRYAI_V2_API_URL` for the simulator API origin. Set them before starting the relevant process.

## Demonstration sequence

1. Open V2, start the normal simulator, and use the six node cards to show incoming telemetry. Wait for that replay to finish.
2. Start the alert simulator. Show the Normal, Warning and Critical model classifications as telemetry arrives. The dashboard summarizes up to the latest 100 records across replays, so older observations can remain visible while the new replay fills in.
3. After March 15 arrives, open **View details** on NODE-05. Show its two separate indicators, the March 14 to March 15 SMART and score comparison, the maintenance recommendation, and the history charts.
4. Explain that NODE-05 demonstrates **same-day failure detection**. The severe deterioration indicator appears on the day Backblaze recorded the failure. This case provides no evidence of advance failure prediction.

## Interpreting the evidence

| Signal | Meaning |
| --- | --- |
| Anomaly severity | Classifies one Isolation Forest score. Normal is at least −0.05, Warning is at least −0.15 and below −0.05, and Critical is below −0.15. |
| Severe Deterioration Detected | Flags a measured SMART increase and a score drop between observations for the same drive and replay. |
| Recorded Historical Failure | Shows the Backblaze ground-truth label on that observation. The label is excluded from the model and deterioration rule. |

The experimental rule requires an increase in at least one observed raw SMART value (5, 197 or 198) together with an Isolation Forest anomaly score drop of at least 0.05. The analysis compares the closest earlier historical date for the same serial and replay session. Missing SMART values contribute no change evidence. A new replay starts a new session. Duplicate observations keep the first saved values for a serial, session and date. If an earlier observation arrives late, subsequent reads use the updated chronological predecessor.

The experimental rule requires further scientific validation, including measuring false alerts and lead time on more drives. Irregular observation gaps, transient SMART changes and differences among drive models can affect comparisons. Maintenance recommendations reflect the observed evidence and current severity. The demo caches cover selected historical drives and dates.

## Optional cleanup after approval

Five synthetic edge-case observations from the first verification are stored in two V2 replay sessions. The filter below selects only those sessions and records without a node ID. Keep `$applyCleanup` set to `$false` to preview the records. Set it to `$true` only after reviewing the preview and approving deletion.

```powershell
$applyCleanup = $false
$demoPython = 'C:\Projects\SentryAI\ml-engine\venv\Scripts\python.exe'
$cleanupMode = if ($applyCleanup) { '--apply' } else { '--preview' }
@'
import sys
from pymongo import MongoClient

predictions = MongoClient("mongodb://127.0.0.1:27017", serverSelectionTimeoutMS=5000)["sentryai_v2"]["predictions"]
criteria = {
    "node_id": None,
    "simulation_session": {"$in": [
        "84bad3b0012342649ffa70822a06f533",
        "520e7f9a77b54075932e67bbd3ad85cf",
    ]},
}
rows = list(predictions.find(criteria, {"serial_number": 1, "telemetry_date": 1}))
for row in rows:
    print(row)
print(f"{len(rows)} matching synthetic records")
if sys.argv[1] == "--apply":
    if len(rows) != 5:
        raise SystemExit("Expected exactly five records. No deletion performed.")
    criteria["_id"] = {"$in": [row["_id"] for row in rows]}
    print(f"Deleted {predictions.delete_many(criteria).deleted_count} records from sentryai_v2")
'@ | & $demoPython -B - $cleanupMode
```
