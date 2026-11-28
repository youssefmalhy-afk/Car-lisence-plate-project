"""Baseline models.

Owner: Person 2 (Tech Lead + Baseline and Analysis Engineer) - Youssef Nabil

Agreed functions (see PROJECT_SETUP_GUIDE.md, Section 5):
    compute_metrics(y_true, y_pred) -> dict
        accuracy, precision, recall, f1  (positive class = 1 = "yes")
    run_baselines(X_train_p, y_train, X_val_p, y_val) -> pandas.DataFrame
        Majority-class DummyClassifier + LogisticRegression, scored on the
        VALIDATION set. Saves results/baseline_results.csv.

The CSV uses the column names that src/evaluate.py (compare_with_baselines)
reads: model, split, accuracy, precision, recall, f1.
X must already be preprocessed (output of preprocessor.transform).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

RANDOM_STATE = 42
DEFAULT_SAVE_PATH = (
    Path(__file__).resolve().parents[1] / "results" / "baseline_results.csv"
)


def compute_metrics(y_true, y_pred):
    """Accuracy, precision, recall and F1 of the positive class (yes = 1)."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "recall": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
    }


def run_baselines(X_train_p, y_train, X_val_p, y_val,
                  save_path=DEFAULT_SAVE_PATH, plot=True):
    """Fit both baselines on TRAIN, score them on VALIDATION.

    Args:
        X_train_p, X_val_p: preprocessed features (dense or sparse).
        y_train, y_val: labels (0 = no, 1 = yes).
        save_path: where to write the results CSV (None = do not save).
        plot: show the Logistic Regression confusion matrix and report.

    Returns:
        DataFrame with one row per baseline:
        model, split, accuracy, precision, recall, f1
    """
    # 1) Trivial baseline: always predict the majority class
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train_p, y_train)
    dummy_pred = dummy.predict(X_val_p)

    # 2) Simple learned baseline: Logistic Regression
    logistic = LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
    )
    logistic.fit(X_train_p, y_train)
    logistic_pred = logistic.predict(X_val_p)

    results = pd.DataFrame([
        {"model": "Majority Class Baseline", "split": "validation",
         **compute_metrics(y_val, dummy_pred)},
        {"model": "Logistic Regression", "split": "validation",
         **compute_metrics(y_val, logistic_pred)},
    ])

    print("Baseline results (validation set):")
    print(results.round(4).to_string(index=False))

    if plot:
        print("\nLogistic Regression - classification report:")
        print(classification_report(
            y_val, logistic_pred, target_names=["No", "Yes"], zero_division=0
        ))
        plt.figure(figsize=(6, 5))
        sns.heatmap(
            confusion_matrix(y_val, logistic_pred), annot=True, fmt="d",
            cmap="Blues", xticklabels=["No", "Yes"], yticklabels=["No", "Yes"],
        )
        plt.title("Logistic Regression Confusion Matrix")
        plt.xlabel("Predicted Label")
        plt.ylabel("Actual Label")
        plt.show()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(save_path, index=False)
        print(f"\nBaseline results saved to: {save_path}")

    return results
