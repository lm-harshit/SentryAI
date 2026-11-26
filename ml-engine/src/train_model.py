
import pandas as pd
from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.ensemble import IsolationForest

# Load dataset
df = pd.read_csv("data/processed/backblaze_sample.csv")

selected_features = [
    "smart_5_raw",
    "smart_9_raw",
    "smart_12_raw",
    "smart_194_raw",
    "smart_197_raw",
    "smart_198_raw",
    "smart_199_raw",
    "smart_193_raw"
]

X = df[selected_features].copy()

# Split data
split_index = int(len(X) * 0.8)

X_train = X.iloc[:split_index].copy()
X_test = X.iloc[split_index:].copy()

# Handle missing values
imputer = SimpleImputer(strategy="median")

X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)

# Train Isolation Forest
model = IsolationForest(
    n_estimators=100,
    contamination="auto",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train)

# Predict anomalies
predictions = model.predict(X_test)

print("--- ISOLATION FOREST RESULTS ---")
print("Total test observations:", len(predictions))

print("\nPrediction distribution:")
print(pd.Series(predictions).value_counts())

print("\nAnomalies detected:", (predictions == -1).sum())
print("Normal observations:", (predictions == 1).sum())
