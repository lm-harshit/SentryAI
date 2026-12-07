
import pandas as pd
import joblib
import time

from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline

data_path = Path("ml-engine/data/processed/backblaze_january_sample.csv.gz")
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

print("Loading January training sample...")

df = pd.read_csv(data_path)

X = df[features]

print("Training observations:", len(X))
print("Features:", len(features))

pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", IsolationForest(
        n_estimators=100,
        contamination="auto",
        random_state=42,
        n_jobs=2
    ))
])

print("\nTraining January Isolation Forest...")

start = time.time()
pipeline.fit(X)
elapsed = time.time() - start

model_path.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(pipeline, model_path)

print("\n--- JANUARY MODEL TRAINED ---")
print("Training rows:", len(X))
print("Trees:", 100)
print("Time taken:", round(elapsed, 2), "seconds")
print("Model saved to:", model_path)
