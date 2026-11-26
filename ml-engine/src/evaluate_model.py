
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.ensemble import IsolationForest

# Load data
df = pd.read_csv("data/processed/backblaze_sample.csv")
split = pd.read_csv("data/processed/split_indices.csv")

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

# Retrieve the exact same split
train_indices = split[split["dataset"] == "train"]["index"]
test_indices = split[split["dataset"] == "test"]["index"]

X_train = df.loc[train_indices, selected_features]
X_test = df.loc[test_indices, selected_features]

y_test = df.loc[test_indices, "failure"]

# Handle missing values
imputer = SimpleImputer(strategy="median")

X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)

# Train model
model = IsolationForest(
    n_estimators=100,
    contamination="auto",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train)

# Predict anomalies
predictions = model.predict(X_test)
anomalies = (predictions == -1).astype(int)

# Evaluation
results = pd.DataFrame({
    "actual_failure": y_test.values,
    "predicted_anomaly": anomalies
})

print("--- MODEL EVALUATION ---")
print("\nActual failure distribution:")
print(results["actual_failure"].value_counts())

print("\nAnomaly distribution:")
print(results["predicted_anomaly"].value_counts())

print("\nConfusion matrix:")
print(pd.crosstab(
    results["actual_failure"],
    results["predicted_anomaly"],
    rownames=["Actual"],
    colnames=["Predicted"]
))
