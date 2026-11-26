
import pandas as pd
from sklearn.model_selection import train_test_split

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

X = df[selected_features]
y = df["failure"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("--- TRAINING DATA ---")
print("X_train:", X_train.shape)
print("Failures:", y_train.sum())

print("\n--- TESTING DATA ---")
print("X_test:", X_test.shape)
print("Failures:", y_test.sum())

# Save the row indices so other scripts can reuse this exact split
split = pd.DataFrame({
    "index": X_train.index.tolist() + X_test.index.tolist(),
    "dataset": ["train"] * len(X_train) + ["test"] * len(X_test)
})

split.to_csv("data/processed/split_indices.csv", index=False)
