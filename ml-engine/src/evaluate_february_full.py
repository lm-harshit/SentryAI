
import pandas as pd
import joblib

from pathlib import Path
from sklearn.metrics import confusion_matrix

data_dir = Path("ml-engine/data/raw/data_Q1_2023")
model_path = Path("ml-engine/models/isolation_forest_january.joblib")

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

pipeline = joblib.load(model_path)

thresholds = [-0.15, -0.10, -0.05, 0.00, 0.02, 0.05]

total_rows = 0
total_failures = 0
results = {t: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for t in thresholds}

files = sorted(data_dir.glob("2023-02-*.csv"))

print("February files:", len(files))
print("Evaluating complete February dataset...")

for file in files:

    chunk = pd.read_csv(file)

    y_true = chunk["failure"].astype(int)
    scores = pipeline.decision_function(chunk[features])

    for threshold in thresholds:

        y_pred = (scores < threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1]
        ).ravel()

        results[threshold]["tp"] += tp
        results[threshold]["fp"] += fp
        results[threshold]["fn"] += fn
        results[threshold]["tn"] += tn

    total_rows += len(chunk)
    total_failures += y_true.sum()

    print("Processed:", file.name)

print("\n--- COMPLETE FEBRUARY EVALUATION ---")
print("Total observations:", total_rows)
print("Total failure observations:", total_failures)

for threshold, r in results.items():

    tp, fp = r["tp"], r["fp"]
    fn, tn = r["fn"], r["tn"]

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    print(f"\nThreshold: {threshold}")
    print("TP:", tp, "FP:", fp)
    print("FN:", fn, "TN:", tn)
    print("Precision:", round(precision * 100, 4), "%")
    print("Recall:", round(recall * 100, 2), "%")
    print("F1:", round(f1 * 100, 4), "%")
    print("Anomaly rate:", round((tp + fp) / total_rows * 100, 2), "%")
