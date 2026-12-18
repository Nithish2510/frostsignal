"""Batch-level temperature and coverage feature engineering."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from statistics import mean, pstdev
from typing import Any

from .config import PRODUCT_BANDS
from .data import Observation

FEATURE_COLUMNS = [
    "product_chilled",
    "product_frozen",
    "product_produce",
    "mean_temperature_c",
    "temperature_std_c",
    "minimum_temperature_c",
    "maximum_temperature_c",
    "degree_hours_outside_band",
    "warm_degree_hours",
    "cold_degree_hours",
    "violation_fraction",
    "longest_violation_hours",
    "mean_absolute_temperature_change_c",
    "mean_humidity_pct",
    "maximum_humidity_pct",
    "humidity_missing_fraction",
    "observed_hours",
    "covered_hours",
    "estimated_missing_fraction",
]


def build_batch_features(observations: list[Observation]) -> list[dict[str, Any]]:
    by_batch: dict[str, list[Observation]] = defaultdict(list)
    for item in observations:
        by_batch[item.batch_id].append(item)

    result: list[dict[str, Any]] = []
    for batch_id, records in sorted(by_batch.items()):
        records.sort(key=lambda item: item.timestamp)
        products = {item.product_class for item in records}
        if len(products) != 1:
            raise ValueError(f"batch {batch_id!r} has more than one product class")
        product = next(iter(products))
        lower, upper = PRODUCT_BANDS[product]
        temperatures = [item.temperature_c for item in records]
        humidities = [item.humidity_pct for item in records if item.humidity_pct is not None]
        outside = [item.temperature_c < lower or item.temperature_c > upper for item in records]
        warm_degrees = [max(item.temperature_c - upper, 0.0) for item in records]
        cold_degrees = [max(lower - item.temperature_c, 0.0) for item in records]

        longest_run = current_run = 0
        previous_time: datetime | None = None
        for item, violation in zip(records, outside):
            gap_hours = (
                (item.timestamp - previous_time).total_seconds() / 3600
                if previous_time is not None
                else 1.0
            )
            if violation and gap_hours <= 1.5:
                current_run += 1
            elif violation:
                current_run = 1
            else:
                current_run = 0
            longest_run = max(longest_run, current_run)
            previous_time = item.timestamp

        changes = [
            abs(right.temperature_c - left.temperature_c)
            for left, right in zip(records, records[1:])
        ]
        first_time, last_time = records[0].timestamp, records[-1].timestamp
        covered_hours = max(
            round((last_time - first_time).total_seconds() / 3600) + 1,
            1,
        )
        labels = {item.outcome_label for item in records if item.outcome_label}
        if len(labels) > 1:
            raise ValueError(f"batch {batch_id!r} has inconsistent outcome labels")
        label = next(iter(labels)) if labels else None
        humidity_mean = mean(humidities) if humidities else 0.0
        row: dict[str, Any] = {
            "batch_id": batch_id,
            "product_class": product,
            "outcome_label": label,
            "observed_hours": len(records),
            "covered_hours": covered_hours,
            "product_chilled": int(product == "chilled"),
            "product_frozen": int(product == "frozen"),
            "product_produce": int(product == "produce"),
            "mean_temperature_c": mean(temperatures),
            "temperature_std_c": pstdev(temperatures) if len(temperatures) > 1 else 0.0,
            "minimum_temperature_c": min(temperatures),
            "maximum_temperature_c": max(temperatures),
            "degree_hours_outside_band": sum(warm_degrees) + sum(cold_degrees),
            "warm_degree_hours": sum(warm_degrees),
            "cold_degree_hours": sum(cold_degrees),
            "violation_fraction": sum(outside) / len(outside),
            "longest_violation_hours": longest_run,
            "mean_absolute_temperature_change_c": mean(changes) if changes else 0.0,
            "mean_humidity_pct": humidity_mean,
            "maximum_humidity_pct": max(humidities) if humidities else 0.0,
            "humidity_missing_fraction": 1.0 - len(humidities) / len(records),
            "estimated_missing_fraction": max(covered_hours - len(records), 0) / covered_hours,
        }
        result.append(row)
    return result
