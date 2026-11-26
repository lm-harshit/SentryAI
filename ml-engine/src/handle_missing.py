
import pandas as pd
from sklearn.impute import SimpleImputer
from pathlib import Path

input_path = Path("data/processed/backblaze_sample.csv")

df = pd.read_csv(input_path)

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

# 80:20 split
split_index = int(len(X) * 0.8)

X_train = X.iloc[:split_index].copy()
X_test = X.iloc[split_index:].copy()

# Calculate medians using training data only
imputer = SimpleImputer(strategy="median")

X_train_imputed = imputer.fit_transform(X_train)
X_test_imputed = imputer.transform(X_test)

print("--- MISSING VALUE HANDLING ---")
print("Training shape:", X_train_imputed.shape)
print("Testing shape:", X_test_imputed.shape)

print("\nMissing values after imputation:")
print("Training:", pd.isna(X_train_imputed).sum())
print("Testing:", pd.isna(X_test_imputed).sum())
