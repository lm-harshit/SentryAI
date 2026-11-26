
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix, precision_score, recall_score

df = pd.read_csv("data/processed/backblaze_sample.csv")
split = pd.read_csv("data/processed/split_indices.csv")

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

train_idx = split[split["dataset"] == "train"]["index"]
test_idx = split[split["dataset"] == "test"]["index"]

X_train = df.loc[train_idx, features].copy()
X_test = df.loc[test_idx, features].copy()
y_test = df.loc[test_idx, "failure"]

# Transform selected highly skewed features
transform_features = [
    "smart_5_raw",
    "smart_12_raw",
    "smart_193_raw",
    "smart_197_raw",
    "smart_198_raw",
    "smart_199_raw"
]

for feature in transform_features:
    X_train[feature] = np.log1p(X_train[feature])
    X_test[feature] = np.log1p(X_test[feature])

# Imputation
imputer = SimpleImputer(strategy="median")

X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)

# Train
model = IsolationForest(
    n_estimators=100,
    contamination="auto",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train)

predictions = model.predict(X_test)
anomalies = (predictions == -1).astype(int)

print("--- TRANSFORMED MODEL RESULTS ---")
print("Anomalies:", anomalies.sum())

print("\nConfusion matrix:")
print(confusion_matrix(y_test, anomalies, labels=[0, 1]))

print("\nPrecision:", precision_score(y_test, anomalies, zero_division=0))
print("Recall:", recall_score(y_test, anomalies, zero_division=0))
