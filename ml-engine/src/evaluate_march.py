
import pandas as pd
import joblib
import numpy as np

from pathlib import Path
from sklearn.metrics import (
    confusion_matrix,
    classification_report
)

data_path = Path("ml-engine/data/processed/backblaze_q1_2023.csv.gz")
model_path = Path("ml-engine/models/isolation_forest_q1_2023.joblib")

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

print("Loading trained model...")
pipeline = joblib.load(model_path)

y_true_all = []
y_pred_all = []

total_rows = 0

print("\nEvaluating March data...")
anomaly_scores = []
for i, chunk in enumerate(pd.read_csv(
    data_path,
    compression="gzip",
    chunksize=100_000,
    usecols=["date", "failure"] + features
)):

    chunk["date"] = pd.to_datetime(chunk["date"])

    chunk = chunk[
        chunk["date"] >= "2023-03-01"
    ]

    if chunk.empty:
        continue

    X = chunk[features]
    y_true = chunk["failure"].astype(int)

    predictions = pipeline.predict(X)
    scores = pipeline.decision_function(X)
    anomaly_scores.extend(scores.tolist())
    # Isolation Forest: -1 = anomaly, 1 = normal
    y_pred = (predictions == -1).astype(int)

    y_true_all.extend(y_true.tolist())
    y_pred_all.extend(y_pred.tolist())

    total_rows += len(chunk)

    if i % 50 == 0:
        print("Rows evaluated:", total_rows)

print("\n--- MARCH EVALUATION RESULTS ---")

cm = confusion_matrix(
    y_true_all,
    y_pred_all,
    labels=[0, 1]
)

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(
    y_true_all,
    y_pred_all,
    labels=[0, 1],
    target_names=["Normal", "Failure"],
    zero_division=0
))

print("Total rows evaluated:", total_rows)
print("Actual failures:", sum(y_true_all))
print("Detected anomalies:", sum(y_pred_all))

scores = np.array(anomaly_scores)
y_true_array = np.array(y_true_all)

print("\n--- ANOMALY SCORE ANALYSIS ---")

print("Normal observations:")
print(pd.Series(scores[y_true_array == 0]).describe())

print("\nFailure observations:")
print(pd.Series(scores[y_true_array == 1]).describe())

print("\n--- THRESHOLD ANALYSIS ---")

thresholds = [-0.10, -0.05, 0.00, 0.02, 0.05, 0.08, 0.10]

for threshold in thresholds:

    predictions = (scores < threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true_array,
        predictions,
        labels=[0, 1]
    ).ravel()

    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0

    print(f"\nThreshold: {threshold:.2f}")
    print("True Positives:", tp)
    print("False Positives:", fp)
    print("False Negatives:", fn)
    print("Precision:", round(precision * 100, 4), "%")
    print("Recall:", round(recall * 100, 2), "%")
    print("Anomaly rate:", round((tp + fp) / len(scores) * 100, 2), "%")
