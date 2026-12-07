
import pandas as pd

from inference import SentryAIModel


model = SentryAIModel()

sample_data = pd.DataFrame([
    {
        "smart_5_raw": 0,
        "smart_9_raw": 1200,
        "smart_12_raw": 50,
        "smart_194_raw": 35,
        "smart_197_raw": 0,
        "smart_198_raw": 0,
        "smart_199_raw": 0,
        "smart_193_raw": 100
    },
    {
        "smart_5_raw": 150,
        "smart_9_raw": 50000,
        "smart_12_raw": 200,
        "smart_194_raw": 60,
        "smart_197_raw": 120,
        "smart_198_raw": 80,
        "smart_199_raw": 50,
        "smart_193_raw": 500
    }
])

results = model.predict(sample_data)

print("\n--- SENTRYAI PREDICTIONS ---")
print(results[
    ["anomaly_score", "is_anomaly"]
])
