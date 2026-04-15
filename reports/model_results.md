# Model Results

## Dataset Checks

- Rows: 1000
- Target distribution: {'0': 962, '1': 18, '2': 20}
- `TreatmentResponse == 2 - DiseaseStatus`: True
- `SmokingStatus == DiseaseStatus`: True

These checks show that `TreatmentResponse` and `SmokingStatus` leak target information for disease-status prediction. The primary model therefore excludes both columns.

## Model Choice

The selected approach is gradient boosting for tabular data. CatBoost is preferred when installed because it handles small tabular datasets, class imbalance, nonlinear feature interactions, and categorical variables well. The training script falls back to scikit-learn's `HistGradientBoostingClassifier` when CatBoost is unavailable.

Requested backend: `catboost`.

## Results

### primary_no_leakage

Primary disease-status model. It excludes PatientID, TreatmentResponse, and SmokingStatus to avoid target leakage.

- Features: Age, Gene_X_Expression, Gene_Y_Expression, Gender
- Selected model: CatBoostClassifier
- CV macro F1: 0.979 +/- 0.027
- CV balanced accuracy: 0.977 +/- 0.044
- Holdout macro F1: 1.000
- Holdout balanced accuracy: 1.000
- Holdout accuracy: 1.000

Top permutation-importance features:

- `Gene_X_Expression`: balanced-accuracy drop 0.611
- `Age`: balanced-accuracy drop 0.141
- `Gene_Y_Expression`: balanced-accuracy drop 0.008
- `Gender`: balanced-accuracy drop 0.000

### leakage_demo_with_smoking

Diagnostic experiment. It includes SmokingStatus to demonstrate why leakage checks are necessary.

- Features: Age, Gene_X_Expression, Gene_Y_Expression, Gender, SmokingStatus
- Selected model: CatBoostClassifier
- CV macro F1: 1.000 +/- 0.000
- CV balanced accuracy: 1.000 +/- 0.000
- Holdout macro F1: 1.000
- Holdout balanced accuracy: 1.000
- Holdout accuracy: 1.000

Top permutation-importance features:

- `SmokingStatus`: balanced-accuracy drop 0.672
- `Age`: balanced-accuracy drop 0.000
- `Gene_X_Expression`: balanced-accuracy drop 0.000
- `Gene_Y_Expression`: balanced-accuracy drop 0.000
- `Gender`: balanced-accuracy drop 0.000

## Interpretation Guidance

- Prefer macro F1 and balanced accuracy over raw accuracy because class 0 dominates the dataset.
- In the leakage-free experiment, importance values indicate which clinical/gene-expression variables help separate disease classes without direct target copies.
- In the leakage-demo experiment, high performance should not be interpreted as biological signal; it demonstrates that `SmokingStatus` is identical to the target in this file.
- With only 38 minority-class patients, treat per-class metrics as unstable and validate on an external dataset before making scientific or clinical claims.
