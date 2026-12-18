"""Model training, held-out evaluation, and artifact persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from .config import METHOD_VERSION
from .features import FEATURE_COLUMNS


def train_model(
    batches: list[dict[str, Any]],
    artifact_dir: Path,
    test_size: float = 0.25,
    random_state: int = 42,
) -> dict[str, Any]:
    labeled = [row for row in batches if row.get("outcome_label")]
    if len(labeled) < 30:
        raise ValueError("at least 30 labeled batches are required")
    labels = [str(row["outcome_label"]) for row in labeled]
    counts = {label: labels.count(label) for label in set(labels)}
    if len(counts) < 2 or min(counts.values()) < 2:
        raise ValueError("training data must contain at least two classes with two batches each")

    x = np.asarray([[float(row[name]) for name in FEATURE_COLUMNS] for row in labeled])
    y = np.asarray(labels)
    x_train, x_test, y_train, y_test, rows_train, rows_test = train_test_split(
        x,
        y,
        labeled,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=random_state,
    )
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    class_order = [str(label) for label in model.classes_]
    report = classification_report(
        y_test,
        predicted,
        labels=class_order,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_test, predicted, labels=class_order).tolist()
    permutation = permutation_importance(
        model,
        x_test,
        y_test,
        n_repeats=5,
        random_state=random_state,
        scoring="f1_macro",
    )
    importance = sorted(
        [
            {
                "feature": name,
                "mean_macro_f1_drop": float(value),
                "std": float(spread),
            }
            for name, value, spread in zip(
                FEATURE_COLUMNS,
                permutation.importances_mean,
                permutation.importances_std,
            )
        ],
        key=lambda item: item["mean_macro_f1_drop"],
        reverse=True,
    )
    metrics: dict[str, Any] = {
        "method_version": METHOD_VERSION,
        "model": "RandomForestClassifier",
        "training_batches": len(rows_train),
        "held_out_batches": len(rows_test),
        "class_order": class_order,
        "class_counts": counts,
        "accuracy": float(np.mean(predicted == y_test)),
        "macro_f1": float(f1_score(y_test, predicted, average="macro")),
        "classification_report": report,
        "confusion_matrix": matrix,
        "permutation_importance": importance,
        "split": {
            "strategy": "stratified random split by batch",
            "test_fraction": test_size,
            "random_state": random_state,
        },
        "note": "Metrics reflect the supplied labels and sample; synthetic labels are not real-world validation.",
    }
    artifact_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "feature_columns": FEATURE_COLUMNS,
            "method_version": METHOD_VERSION,
            "class_order": class_order,
        },
        artifact_dir / "frostsignal.joblib",
    )
    (artifact_dir / "training-metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    return metrics
