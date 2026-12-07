
import sys
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.database import predictions_collection

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ML_SRC = PROJECT_ROOT / "ml-engine" / "src"

sys.path.insert(0, str(ML_SRC))

from inference import SentryAIModel


app = FastAPI(
    title="SentryAI API",
    description="Predictive data-center hardware monitoring",
    version="1.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = SentryAIModel()


class DriveTelemetry(BaseModel):
    node_id: str | None = None
    serial_number: str | None = None
    model: str | None = None
    date: str | None = None
    failure: int | None = None

    smart_5_raw: float | None = None
    smart_9_raw: float | None = None
    smart_12_raw: float | None = None
    smart_194_raw: float | None = None
    smart_197_raw: float | None = None
    smart_198_raw: float | None = None
    smart_199_raw: float | None = None
    smart_193_raw: float | None = None


@app.get("/")
def home():
    return {
        "message": "Welcome to SentryAI API",
        "status": "running",
        "nodes_supported": 6
    }


@app.post("/predict")
def predict_drive(data: DriveTelemetry):

    # Only SMART features enter the ML model.
    input_data = pd.DataFrame([{
        feature: getattr(data, feature)
        for feature in SentryAIModel.FEATURES
    }])

    result = model.predict(input_data)

    anomaly_score = float(result.iloc[0]["anomaly_score"])
    is_anomaly = bool(result.iloc[0]["is_anomaly"])

    status = "Anomaly" if is_anomaly else "Normal"

    # Preserve node and drive metadata separately.
    prediction_record = {
        "node_id": data.node_id,
        "serial_number": data.serial_number,
        "drive_model": data.model,
        "telemetry_date": data.date,
        "actual_failure": data.failure,

        "telemetry": {
            feature: getattr(data, feature)
            for feature in SentryAIModel.FEATURES
        },

        "anomaly_score": anomaly_score,
        "is_anomaly": is_anomaly,
        "status": status,
        "created_at": datetime.now(timezone.utc)
    }

    saved_record = predictions_collection.insert_one(
        prediction_record
    )

    return {
        "prediction_id": str(saved_record.inserted_id),
        "node_id": data.node_id,
        "serial_number": data.serial_number,
        "anomaly_score": anomaly_score,
        "is_anomaly": is_anomaly,
        "status": status,
        "message": "Prediction saved successfully"
    }


@app.get("/predictions")
def get_predictions(
    limit: int = Query(default=50, ge=1, le=500),
    node_id: str | None = None
):

    query = {}

    if node_id:
        query["node_id"] = node_id

    records = predictions_collection.find(query).sort(
        "created_at", -1
    ).limit(limit)

    predictions = []

    for record in records:
        predictions.append({
            "prediction_id": str(record["_id"]),
            "node_id": record.get("node_id"),
            "serial_number": record.get("serial_number"),
            "drive_model": record.get("drive_model"),
            "telemetry_date": record.get("telemetry_date"),
            "actual_failure": record.get("actual_failure"),
            "telemetry": record["telemetry"],
            "anomaly_score": record["anomaly_score"],
            "is_anomaly": record["is_anomaly"],
            "status": record["status"],
            "created_at": record["created_at"].isoformat()
        })

    return {
        "total": len(predictions),
        "predictions": predictions
    }
