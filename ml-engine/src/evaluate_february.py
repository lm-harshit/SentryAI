
import pandas as pd
import joblib

from pathlib import Path
from sklearn.metrics import confusion_matrix

data_path = Path("ml-engine/data/processed/backblaze_february_sample.csv.gz")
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

print("Loading February validation data...")

df = pd.read_csv(data_path)

pipeline = joblib.load(model_path)

X = df[features]
y_true = df["failure"].astype(int)

print("Validation observations:", len(df))
print("Actual failure observations:", y_true.sum())

scores = pipeline.decision_function(X)

print("\n--- SCORE DISTRIBUTION ---")
print("Failure observations:")
print(pd.Series(scores[y_true == 1]).describe())

print("\nNormal observations:")
print(pd.Series(scores[y_true == 0]).describe())

print("\n--- THRESHOLD ANALYSIS ---")

thresholds = [-0.15, -0.10, -0.05, 0.00, 0.02, 0.05]

for threshold in thresholds:

    y_pred = (scores < threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    anomaly_rate = y_pred.mean() * 100

    print(f"\nThreshold: {threshold}")
    print("TP:", tp, "FP:", fp)
    print("FN:", fn, "TN:", tn)
    print("Precision:", round(precision * 100, 4), "%")
    print("Recall:", round(recall * 100, 2), "%")
    print("Anomaly rate:", round(anomaly_rate, 2), "%")

