"""Model loading and batch-level prediction helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np

from .features import FEATURE_COLUMNS


def load_bundle(path: Path) -> dict[str, Any]:
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ValueError("model artifact does not contain a FrostSignal model bundle")
    if bundle.get("feature_columns") != FEATURE_COLUMNS:
        raise ValueError("model feature schema does not match this FrostSignal version")
    return bundle


def predict_batches(
    batches: list[dict[str, Any]],
    bundle: dict[str, Any],
) -> list[dict[str, Any]]:
    model = bundle["model"]
    x = np.asarray([[float(row[name]) for name in FEATURE_COLUMNS] for row in batches])
    probabilities = model.predict_proba(x)
    classes = [str(label) for label in model.classes_]
    predictions = model.predict(x)
    result: list[dict[str, Any]] = []
    for row, prediction, class_probs in zip(batches, predictions, probabilities):
        item: dict[str, Any] = {
            "batch_id": row["batch_id"],
            "product_class": row["product_class"],
            "observed_hours": row["observed_hours"],
            "estimated_missing_fraction": round(row["estimated_missing_fraction"], 4),
            "predicted_category": str(prediction),
        }
        for label, probability in zip(classes, class_probs):
            item[f"probability_{label}"] = round(float(probability), 4)
        item["confidence"] = round(float(max(class_probs)), 4)
        result.append(item)
    return result
