"""Train and analyze disease-status models for the gene expression dataset."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.base import clone
from sklearn.utils.class_weight import compute_sample_weight


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = ROOT / "Gene Expression Analysis and Disease Relationship.csv"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = ROOT / "models"

TARGET = "DiseaseStatus"
LEAKAGE_COLUMNS = ["PatientID", "DiseaseStatus", "TreatmentResponse"]
CLINICAL_LEAKAGE_FEATURE = "SmokingStatus"
NUMERIC_FEATURES = ["Age", "Gene_X_Expression", "Gene_Y_Expression"]
CATEGORICAL_FEATURES = ["Gender"]


@dataclass(frozen=True)
class Experiment:
    name: str
    features: list[str]
    description: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train baseline and boosted classifiers for disease-status prediction."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to the source CSV file.",
    )
    parser.add_argument(
        "--model",
        choices=["auto", "catboost", "sklearn"],
        default="auto",
        help="Boosted model backend. auto uses CatBoost when installed, otherwise sklearn.",
    )
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def ensure_dirs() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)


def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset was not found: {path}")
    return pd.read_csv(path)


def leakage_report(df: pd.DataFrame) -> dict[str, Any]:
    treatment_relation = (
        bool((df["TreatmentResponse"] == 2 - df[TARGET]).all())
        if {"TreatmentResponse", TARGET}.issubset(df.columns)
        else None
    )
    smoking_relation = (
        bool((df[CLINICAL_LEAKAGE_FEATURE] == df[TARGET]).all())
        if {CLINICAL_LEAKAGE_FEATURE, TARGET}.issubset(df.columns)
        else None
    )
    return {
        "rows": int(df.shape[0]),
        "columns": list(df.columns),
        "missing_values": {col: int(val) for col, val in df.isna().sum().items()},
        "target_distribution": {
            str(k): int(v) for k, v in df[TARGET].value_counts().sort_index().items()
        },
        "treatment_response_equals_2_minus_disease_status": treatment_relation,
        "smoking_status_equals_disease_status": smoking_relation,
        "notes": [
            "PatientID is an identifier and must not be used as a predictive feature.",
            "TreatmentResponse is deterministically derived from DiseaseStatus in this dataset.",
            "SmokingStatus is identical to DiseaseStatus in this dataset, so it behaves as leakage for disease prediction.",
        ],
    }


def make_preprocessor(features: list[str]) -> ColumnTransformer:
    numeric = [feature for feature in NUMERIC_FEATURES if feature in features]
    categorical = [
        feature
        for feature in CATEGORICAL_FEATURES + [CLINICAL_LEAKAGE_FEATURE]
        if feature in features
    ]
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipe, numeric),
            ("categorical", categorical_pipe, categorical),
        ],
        remainder="drop",
    )


def make_logistic_pipeline(features: list[str], random_state: int) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocess", make_preprocessor(features)),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=random_state,
                ),
            ),
        ]
    )


def catboost_available() -> bool:
    try:
        import catboost  # noqa: F401
    except Exception:
        return False
    return True


def make_boosted_model(
    features: list[str], requested_model: str, random_state: int
) -> tuple[Any, str]:
    use_catboost = requested_model == "catboost" or (
        requested_model == "auto" and catboost_available()
    )
    if use_catboost:
        try:
            from catboost import CatBoostClassifier
        except Exception as exc:
            if requested_model == "catboost":
                raise RuntimeError(
                    "CatBoost was requested but is not installed. Run: pip install -r requirements.txt"
                ) from exc
        else:
            model = CatBoostClassifier(
                loss_function="MultiClass",
                eval_metric="TotalF1",
                auto_class_weights="Balanced",
                iterations=500,
                depth=3,
                learning_rate=0.03,
                random_seed=random_state,
                verbose=False,
                allow_writing_files=False,
            )
            return model, "CatBoostClassifier"

    sklearn_model = Pipeline(
        steps=[
            ("preprocess", make_preprocessor(features)),
            (
                "model",
                HistGradientBoostingClassifier(
                    class_weight="balanced",
                    learning_rate=0.03,
                    max_iter=300,
                    max_leaf_nodes=15,
                    l2_regularization=0.05,
                    random_state=random_state,
                ),
            ),
        ]
    )
    return sklearn_model, "HistGradientBoostingClassifier"


def cross_val_scores(model: Any, x: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = {
        "accuracy": [],
        "balanced_accuracy": [],
        "macro_f1": [],
        "weighted_f1": [],
    }
    for train_idx, test_idx in cv.split(x, y):
        fold_model = clone(model)
        x_train = x.iloc[train_idx].copy()
        x_test = x.iloc[test_idx].copy()
        y_train = y.iloc[train_idx].copy()
        y_test = y.iloc[test_idx].copy()

        fit_model(fold_model, x_train, y_train)
        predictions = fold_model.predict(x_test)
        if isinstance(predictions, np.ndarray) and predictions.ndim > 1:
            predictions = predictions.reshape(-1)

        scores["accuracy"].append(accuracy_score(y_test, predictions))
        scores["balanced_accuracy"].append(balanced_accuracy_score(y_test, predictions))
        scores["macro_f1"].append(f1_score(y_test, predictions, average="macro"))
        scores["weighted_f1"].append(f1_score(y_test, predictions, average="weighted"))

    return {
        metric: float(np.mean(values))
        for metric, values in scores.items()
    } | {
        f"{metric}_std": float(np.std(values))
        for metric, values in scores.items()
    }


def fit_model(model: Any, x_train: pd.DataFrame, y_train: pd.Series) -> Any:
    if model.__class__.__name__ == "CatBoostClassifier":
        sample_weight = compute_sample_weight(class_weight="balanced", y=y_train)
        categorical_indices = [
            idx
            for idx, column in enumerate(x_train.columns)
            if column in CATEGORICAL_FEATURES + [CLINICAL_LEAKAGE_FEATURE]
        ]
        model.fit(x_train, y_train, cat_features=categorical_indices, sample_weight=sample_weight)
    else:
        model.fit(x_train, y_train)
    return model


def evaluate_holdout(
    model: Any,
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> dict[str, Any]:
    fit_model(model, x_train, y_train)
    predictions = model.predict(x_test)
    if isinstance(predictions, np.ndarray) and predictions.ndim > 1:
        predictions = predictions.reshape(-1)
    labels = sorted(y_test.unique())
    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, predictions)),
        "macro_f1": float(f1_score(y_test, predictions, average="macro")),
        "weighted_f1": float(f1_score(y_test, predictions, average="weighted")),
        "classification_report": classification_report(
            y_test, predictions, labels=labels, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=labels).tolist(),
        "labels": [int(label) for label in labels],
    }


def permutation_importance(
    model: Any,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    random_state: int,
    repeats: int = 20,
) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    baseline = balanced_accuracy_score(y_test, model.predict(x_test))
    rows = []
    for feature in x_test.columns:
        drops = []
        for _ in range(repeats):
            shuffled = x_test.copy()
            shuffled[feature] = rng.permutation(shuffled[feature].to_numpy())
            score = balanced_accuracy_score(y_test, model.predict(shuffled))
            drops.append(baseline - score)
        rows.append(
            {
                "feature": feature,
                "mean_balanced_accuracy_drop": float(np.mean(drops)),
                "std": float(np.std(drops)),
            }
        )
    return pd.DataFrame(rows).sort_values("mean_balanced_accuracy_drop", ascending=False)


def plot_target_distribution(df: pd.DataFrame) -> None:
    counts = df[TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([str(index) for index in counts.index], counts.values, color="#267A7F")
    ax.set_title("DiseaseStatus class distribution")
    ax.set_xlabel("DiseaseStatus")
    ax.set_ylabel("Patients")
    for idx, value in enumerate(counts.values):
        ax.text(idx, value, str(value), ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "target_distribution.png", dpi=160)
    plt.close(fig)


def plot_confusion_matrix(metrics: dict[str, Any], experiment_name: str) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(
        confusion_matrix=np.array(metrics["confusion_matrix"]),
        display_labels=metrics["labels"],
    ).plot(ax=ax, colorbar=False, cmap="Blues", values_format="d")
    ax.set_title(f"{experiment_name}: holdout confusion matrix")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"{experiment_name}_confusion_matrix.png", dpi=160)
    plt.close(fig)


def save_feature_importance(importance: pd.DataFrame, experiment_name: str) -> None:
    importance.to_csv(REPORTS_DIR / f"{experiment_name}_permutation_importance.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    ordered = importance.sort_values("mean_balanced_accuracy_drop")
    ax.barh(
        ordered["feature"],
        ordered["mean_balanced_accuracy_drop"],
        xerr=ordered["std"],
        color="#267A7F",
    )
    ax.set_title(f"{experiment_name}: permutation importance")
    ax.set_xlabel("Balanced accuracy drop after shuffling")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"{experiment_name}_permutation_importance.png", dpi=160)
    plt.close(fig)


def run_experiment(
    df: pd.DataFrame,
    experiment: Experiment,
    requested_model: str,
    random_state: int,
) -> dict[str, Any]:
    x = df[experiment.features].copy()
    y = df[TARGET].copy()
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        stratify=y,
        random_state=random_state,
    )

    baseline = make_logistic_pipeline(experiment.features, random_state)
    boosted, boosted_name = make_boosted_model(experiment.features, requested_model, random_state)

    baseline_cv = cross_val_scores(baseline, x, y)
    boosted_cv = cross_val_scores(boosted, x, y)
    boosted_holdout = evaluate_holdout(boosted, x_train, x_test, y_train, y_test)

    plot_confusion_matrix(boosted_holdout, experiment.name)
    importance = permutation_importance(boosted, x_test, y_test, random_state)
    save_feature_importance(importance, experiment.name)
    joblib.dump(boosted, MODELS_DIR / f"{experiment.name}_model.joblib")

    return {
        "description": experiment.description,
        "features": experiment.features,
        "baseline": {
            "model": "LogisticRegression",
            "cv": baseline_cv,
        },
        "selected_model": {
            "model": boosted_name,
            "cv": boosted_cv,
            "holdout": boosted_holdout,
            "permutation_importance": importance.to_dict(orient="records"),
            "saved_model": str(MODELS_DIR / f"{experiment.name}_model.joblib"),
        },
    }


def write_markdown_report(
    leakage: dict[str, Any],
    results: dict[str, Any],
    requested_model: str,
) -> None:
    lines = [
        "# Model Results",
        "",
        "## Dataset Checks",
        "",
        f"- Rows: {leakage['rows']}",
        f"- Target distribution: {leakage['target_distribution']}",
        f"- `TreatmentResponse == 2 - DiseaseStatus`: {leakage['treatment_response_equals_2_minus_disease_status']}",
        f"- `SmokingStatus == DiseaseStatus`: {leakage['smoking_status_equals_disease_status']}",
        "",
        "These checks show that `TreatmentResponse` and `SmokingStatus` leak target information for disease-status prediction. The primary model therefore excludes both columns.",
        "",
        "## Model Choice",
        "",
        "The selected approach is gradient boosting for tabular data. CatBoost is preferred when installed because it handles small tabular datasets, class imbalance, nonlinear feature interactions, and categorical variables well. The training script falls back to scikit-learn's `HistGradientBoostingClassifier` when CatBoost is unavailable.",
        "",
        f"Requested backend: `{requested_model}`.",
        "",
        "## Results",
        "",
    ]
    for name, result in results.items():
        selected = result["selected_model"]
        cv = selected["cv"]
        holdout = selected["holdout"]
        lines.extend(
            [
                f"### {name}",
                "",
                result["description"],
                "",
                f"- Features: {', '.join(result['features'])}",
                f"- Selected model: {selected['model']}",
                f"- CV macro F1: {cv['macro_f1']:.3f} +/- {cv['macro_f1_std']:.3f}",
                f"- CV balanced accuracy: {cv['balanced_accuracy']:.3f} +/- {cv['balanced_accuracy_std']:.3f}",
                f"- Holdout macro F1: {holdout['macro_f1']:.3f}",
                f"- Holdout balanced accuracy: {holdout['balanced_accuracy']:.3f}",
                f"- Holdout accuracy: {holdout['accuracy']:.3f}",
                "",
                "Top permutation-importance features:",
                "",
            ]
        )
        for row in selected["permutation_importance"][:5]:
            lines.append(
                f"- `{row['feature']}`: balanced-accuracy drop {row['mean_balanced_accuracy_drop']:.3f}"
            )
        lines.append("")
    lines.extend(
        [
            "## Interpretation Guidance",
            "",
            "- Prefer macro F1 and balanced accuracy over raw accuracy because class 0 dominates the dataset.",
            "- In the leakage-free experiment, importance values indicate which clinical/gene-expression variables help separate disease classes without direct target copies.",
            "- In the leakage-demo experiment, high performance should not be interpreted as biological signal; it demonstrates that `SmokingStatus` is identical to the target in this file.",
            "- With only 38 minority-class patients, treat per-class metrics as unstable and validate on an external dataset before making scientific or clinical claims.",
            "",
        ]
    )
    (REPORTS_DIR / "model_results.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    ensure_dirs()

    df = load_data(args.data)
    leakage = leakage_report(df)
    (REPORTS_DIR / "data_quality_report.json").write_text(
        json.dumps(leakage, indent=2), encoding="utf-8"
    )
    plot_target_distribution(df)

    experiments = [
        Experiment(
            name="primary_no_leakage",
            features=NUMERIC_FEATURES + CATEGORICAL_FEATURES,
            description="Primary disease-status model. It excludes PatientID, TreatmentResponse, and SmokingStatus to avoid target leakage.",
        ),
        Experiment(
            name="leakage_demo_with_smoking",
            features=NUMERIC_FEATURES + CATEGORICAL_FEATURES + [CLINICAL_LEAKAGE_FEATURE],
            description="Diagnostic experiment. It includes SmokingStatus to demonstrate why leakage checks are necessary.",
        ),
    ]

    results = {
        experiment.name: run_experiment(df, experiment, args.model, args.random_state)
        for experiment in experiments
    }
    (REPORTS_DIR / "metrics.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    write_markdown_report(leakage, results, args.model)

    print(f"Saved reports to: {REPORTS_DIR}")
    print(f"Saved models to: {MODELS_DIR}")
    for name, result in results.items():
        selected = result["selected_model"]
        print(
            f"{name}: {selected['model']} "
            f"CV macro F1={selected['cv']['macro_f1']:.3f}, "
            f"holdout macro F1={selected['holdout']['macro_f1']:.3f}"
        )


if __name__ == "__main__":
    main()
