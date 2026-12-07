
# SentryAI — ML Evaluation Report

## 1. Project Overview

SentryAI is a data-center hardware monitoring project that uses machine learning to identify unusual patterns in hard-drive SMART telemetry.

The current baseline uses the Isolation Forest algorithm for unsupervised anomaly detection.

The objective is to identify drives exhibiting unusual telemetry behaviour and investigate whether those anomalies occur before recorded drive failures.

Important: This baseline detects anomalies. It is not yet a supervised model that directly predicts drive failure.

## 2. Dataset

Source: Backblaze Drive Stats

Dataset period: January–March 2023

| Month | Observations | Failure records |
|---|---:|---:|
| January | 7,346,169 | 301 |
| February | 6,708,061 | 251 |
| March | 7,400,762 | 377 |
| Total | 21,454,992 | 929 |

The failure field represents the last operational day before a recorded drive failure. It does not provide the exact physical failure time.

## 3. Selected Features

Eight SMART attributes were selected:

- smart_5_raw
- smart_9_raw
- smart_12_raw
- smart_194_raw
- smart_197_raw
- smart_198_raw
- smart_199_raw
- smart_193_raw

Features with insufficient data availability were excluded.

Missing values were handled using median imputation.

The failure column was excluded from model training.

## 4. Model Architecture

Algorithm: Isolation Forest

Configuration:

- Number of estimators: 100
- Contamination: auto
- Random state: 42
- Maximum samples: auto
- Parallel jobs: 2
- Input features: 8

The model was trained using 300,000 sampled January observations.

Model file:

ml-engine/models/isolation_forest_january.joblib

## 5. Chronological Evaluation Strategy

To reduce temporal leakage, the experiment followed a chronological structure:

| Period | Purpose |
|---|---|
| January | Model training |
| February | Threshold evaluation and selection |
| March | Final holdout evaluation |

The selected threshold was -0.05.

Lower decision scores represent more anomalous observations.

The model and threshold were kept unchanged during March evaluation.

## 6. March Holdout Results

Total observations: 7,400,762

Anomaly observations: 174,284

Anomaly rate: 2.35%

Observation-level metrics:

| Metric | Result |
|---|---:|
| True positives | 228 |
| False positives | 174,056 |
| False negatives | 149 |
| True negatives | 7,226,329 |
| Precision | 0.1308% |
| Recall | 60.48% |
| F1 score | 0.2611% |

These metrics use the same-day failure label. An earlier anomaly on a drive that later fails is counted as a false positive under this definition. Therefore, observation-level precision is not a measure of early-warning precision.

## 7. Drive-Level Early-Warning Results

March contained 377 unique failed drives.

| Metric | Result |
|---|---:|
| Unique drives alerted | 6,563 |
| Detected before failure | 218 |
| Detected on failure day | 14 |
| No alerts | 145 |

After including February alert history:

| Metric | Result |
|---|---:|
| Detected before failure | 227 |
| Detected on failure day | 10 |
| No alerts | 140 |
| Pre-failure recall | 60.21% |

## 8. Lead-Time Analysis

The first anomaly date was calculated using February and March observations.

Among 227 drives alerted before their recorded March failure:

| Metric | Result |
|---|---:|
| Mean lead time | 36.34 days |
| Median lead time | 41 days |
| Minimum | 1 day |
| Maximum | 57 days |

Distribution:

| Lead-time range | Drives |
|---|---:|
| 1–7 days | 25 |
| 8–14 days | 12 |
| 15+ days | 190 |

These values are retrospective lead times, not guaranteed prediction horizons.

## 9. Failure Warning Windows

The percentage of March-failing drives with at least one anomaly within each preceding window:

| Warning window | Drives alerted | Recall |
|---|---:|---:|
| 7 days | 221 | 58.62% |
| 14 days | 222 | 58.89% |
| 30 days | 225 | 59.68% |
| 60 days | 227 | 60.21% |

These are cumulative drive-level recall measurements, not precision.

## 10. Limitations

1. Isolation Forest identifies unusual patterns; an anomaly is not necessarily a hardware failure.
2. The failure labels indicate the last operational day before recorded failure, not exact failure timestamps.
3. The dataset covers only three months of historical observations.
4. A drive without a recorded failure during the observation period cannot automatically be classified as healthy.
5. The observation-level precision is very low because the same-day failure definition does not credit earlier warnings.
6. The current model does not estimate an explicit probability or time-to-failure.
7. The threshold was selected using February data and evaluated on March, but broader datasets and additional validation are required before real-world deployment.

## 11. Future Development

- Build a reusable prediction and anomaly-scoring module.
- Expose model inference through FastAPI.
- Store drive telemetry and anomaly events in a database.
- Build a React dashboard with drive-level status and alert history.
- Add monitoring, logging, and alert management.
- Evaluate on additional chronological datasets.
- Investigate alert aggregation and persistence to reduce repeated alerts.
- Explore supervised failure prediction if reliable labels and sufficient data become available.

## 12. Conclusion

The January-trained Isolation Forest baseline detected anomalous SMART telemetry associated with 227 of 377 March-failing drives before their recorded failure date, giving a retrospective pre-failure recall of 60.21%.

For those detected drives, the median observed lead time was 41 days.

These findings demonstrate the potential of SMART-based anomaly detection for hardware monitoring. Further validation, improved alert precision, and operational testing are required before treating the system as a production failure-prediction solution.
