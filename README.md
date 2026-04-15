# Gene Expression and Disease Relationship

This project analyzes a small tabular gene-expression dataset and trains a model to predict `DiseaseStatus`.

The main goal is not only to maximize a metric, but to avoid misleading results caused by target leakage and class imbalance.

## Dataset

Source file:

```text
Gene Expression Analysis and Disease Relationship.csv
```

The dataset file is intentionally not tracked by git. To reproduce the analysis, place the CSV file in the project root with the exact name above.

Columns:

```text
PatientID
Age
Gender
Gene_X_Expression
Gene_Y_Expression
SmokingStatus
DiseaseStatus
TreatmentResponse
```

Target:

```text
DiseaseStatus
```

## Important Data Quality Finding

The dataset contains deterministic relationships:

```text
SmokingStatus == DiseaseStatus
TreatmentResponse == 2 - DiseaseStatus
```

Because of that, `SmokingStatus` and `TreatmentResponse` leak target information for disease prediction. The primary model excludes them.

The project still runs a second diagnostic experiment with `SmokingStatus` included. That experiment is intentionally used to show how leakage can create overconfident results.

## Results Summary

Final CatBoost run:

```text
Primary no-leakage model:
CV macro F1:           0.979 +/- 0.027
CV balanced accuracy:  0.977 +/- 0.044
Holdout macro F1:      1.000
Holdout accuracy:      1.000
```

Most important features in the primary no-leakage experiment:

```text
Gene_X_Expression
Age
```

The perfect holdout score should be treated cautiously. The holdout split contains only a few minority-class examples, and the dataset has deterministic relationships between several columns. This project is a modeling and data-quality analysis, not a validated medical model.

## Why Gradient Boosting

The selected model family is gradient boosting for tabular data.

CatBoost is the preferred production choice because it is strong on small tabular datasets, handles categorical variables naturally, supports class balancing, and works well with nonlinear feature interactions.

When CatBoost is not installed, the script falls back to scikit-learn's `HistGradientBoostingClassifier` so the analysis remains reproducible in a minimal Python environment.

Deep neural networks, CNNs, LSTMs, and Transformers are not a good first choice here because the dataset is small and tabular. There are no raw DNA/RNA sequences, FASTA records, k-mer tokens, or high-dimensional expression matrices.

## Project Structure

```text
.
├── Gene Expression Analysis and Disease Relationship.csv
├── README.md
├── ANALYSIS_RU.md
├── Makefile
├── requirements.txt
├── src/
│   └── train_and_analyze.py
├── reports/
│   ├── data_quality_report.json
│   ├── metrics.json
│   ├── model_results.md
│   └── figures/
└── models/
```

Generated reports and figures can be committed to GitHub. The source CSV and trained `.joblib` models are ignored by git by default.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python3 src/train_and_analyze.py
```

Force CatBoost:

```bash
python3 src/train_and_analyze.py --model catboost
```

Use only scikit-learn:

```bash
python3 src/train_and_analyze.py --model sklearn
```

Or use Make:

```bash
make train
```

Run a syntax check:

```bash
make check
```

## Outputs

The script creates:

```text
reports/data_quality_report.json
reports/metrics.json
reports/model_results.md
reports/figures/target_distribution.png
reports/figures/primary_no_leakage_confusion_matrix.png
reports/figures/primary_no_leakage_permutation_importance.png
reports/figures/leakage_demo_with_smoking_confusion_matrix.png
reports/figures/leakage_demo_with_smoking_permutation_importance.png
models/primary_no_leakage_model.joblib
models/leakage_demo_with_smoking_model.joblib
```

## How To Interpret Results

Use macro F1 and balanced accuracy as the main metrics. Raw accuracy is misleading because the target classes are highly imbalanced.

The primary no-leakage experiment estimates how much signal exists in:

```text
Age
Gender
Gene_X_Expression
Gene_Y_Expression
```

Permutation importance answers a practical question: how much worse the trained model becomes when one feature is randomly shuffled. Larger drops suggest the model relies more on that feature.

The leakage-demo experiment should not be treated as a valid biological result. If it performs almost perfectly, that confirms that `SmokingStatus` is acting as a direct copy of the target.

Detailed Russian analysis:

```text
ANALYSIS_RU.md
```

## GitHub Publishing

From this folder:

```bash
git init
git add .
git commit -m "Add gene expression disease modeling project"
git branch -M main
git remote add origin <your-github-repo-url>
git push -u origin main
```

Before publishing, decide whether the CSV is allowed to be public. If it contains real patient data or restricted data, do not upload it to GitHub.

In this repository setup, the CSV is ignored by git even if the current dataset is synthetic.
