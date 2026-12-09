
import sys
import json
from hashlib import sha256
from pathlib import Path
from datetime import date as Date
from datetime import datetime, timezone

import pandas as pd
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, FiniteFloat
from pymongo import ReturnDocument

from backend.database import predictions_collection
from backend.config import APP_ID, FRONTEND_ORIGINS
from backend.deterioration import analyze, severity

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
    allow_origins=FRONTEND_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = SentryAIModel()


class DriveTelemetry(BaseModel):
    node_id: str | None = None
    serial_number: str | None = None
    model: str | None = None
    date: Date | None = None
    failure: int | None = None
    simulation_session: str | None = None

    smart_5_raw: FiniteFloat | None = None
    smart_9_raw: FiniteFloat | None = None
    smart_12_raw: FiniteFloat | None = None
    smart_194_raw: FiniteFloat | None = None
    smart_197_raw: FiniteFloat | None = None
    smart_198_raw: FiniteFloat | None = None
    smart_199_raw: FiniteFloat | None = None
    smart_193_raw: FiniteFloat | None = None


def observation_scope(record):
    return {
        "simulation_session": record.get("simulation_session"),
        "serial_number": record.get("serial_number"),
    }


def serialize_prediction(record):
    scope = observation_scope(record)
    telemetry_date = record.get("telemetry_date")
    previous = None
    if all(scope.values()) and telemetry_date:
        previous = predictions_collection.find_one(
            {**scope, "telemetry_date": {"$lt": telemetry_date}},
            sort=[("telemetry_date", -1)],
        )
    return {
        **{key: value for key, value in record.items() if key != "_id"},
        "prediction_id": str(record["_id"]),
        "created_at": record["created_at"].replace(tzinfo=timezone.utc).isoformat(),
        "severity": severity(record["anomaly_score"]),
        "deterioration": analyze(record, previous),
    }


@app.get("/")
def home():
    return {
        "message": "Welcome to SentryAI API",
        "app_id": APP_ID,
        "status": "running",
        "nodes_supported": 6
    }


@app.post("/predict")
def predict_drive(data: DriveTelemetry):

    # Only SMART features enter the ML model.
    telemetry = {
        feature: getattr(data, feature)
        for feature in SentryAIModel.FEATURES
    }
    input_data = pd.DataFrame([telemetry], dtype=float)

    result = model.predict(input_data)

    anomaly_score = float(result.iloc[0]["anomaly_score"])
    is_anomaly = bool(result.iloc[0]["is_anomaly"])

    status = "Anomaly" if is_anomaly else "Normal"

    # Preserve node and drive metadata separately.
    prediction_record = {
        "node_id": data.node_id,
        "serial_number": data.serial_number,
        "drive_model": data.model,
        "telemetry_date": data.date.isoformat() if data.date else None,
        "actual_failure": data.failure,
        "simulation_session": data.simulation_session,
        "telemetry": telemetry,

        "anomaly_score": anomaly_score,
        "is_anomaly": is_anomaly,
        "status": status,
        "created_at": datetime.now(timezone.utc)
    }

    identity = [data.simulation_session, data.serial_number, prediction_record["telemetry_date"]]
    if all(identity):
        # Keep the first observation for each drive, date and replay, including on retries.
        observation_id = sha256(json.dumps(identity).encode()).hexdigest()
        prediction_record = predictions_collection.find_one_and_update(
            {"_id": observation_id},
            {"$setOnInsert": prediction_record},
            upsert=True,
            return_document=ReturnDocument.AFTER,
        )
    else:
        predictions_collection.insert_one(prediction_record)

    return {**serialize_prediction(prediction_record), "message": "Prediction saved successfully"}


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

    predictions = [serialize_prediction(record) for record in records]

    return {
        "total": len(predictions),
        "predictions": predictions
    }


@app.get("/drive-history")
def get_drive_history(
    simulation_session: str, serial_number: str, through: Date,
    limit: int = Query(default=100, ge=1, le=500),
):
    records = predictions_collection.find({
        "simulation_session": simulation_session,
        "serial_number": serial_number,
        "telemetry_date": {"$lte": through.isoformat()},
    }).sort("telemetry_date", -1).limit(limit)
    return {"predictions": [serialize_prediction(record) for record in reversed(list(records))]}
