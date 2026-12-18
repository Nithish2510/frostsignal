"""Telemetry CSV parsing, validation, and audit counts."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path

from .config import LABELS, PRODUCT_BANDS


@dataclass(frozen=True, slots=True)
class Observation:
    batch_id: str
    timestamp: datetime
    product_class: str
    temperature_c: float
    humidity_pct: float | None
    outcome_label: str | None


def _parse_timestamp(raw: str) -> datetime:
    value = raw.strip()
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def load_observations(
    path: Path,
    batch_col: str = "batch_id",
    timestamp_col: str = "timestamp",
    product_col: str = "product_class",
    temperature_col: str = "temperature_c",
    humidity_col: str | None = "relative_humidity_pct",
    label_col: str | None = "outcome_label",
) -> tuple[list[Observation], dict[str, int]]:
    audit = {
        "source_rows": 0,
        "accepted_rows": 0,
        "invalid_batch_id": 0,
        "invalid_timestamp": 0,
        "invalid_product_class": 0,
        "invalid_temperature": 0,
        "invalid_humidity": 0,
        "invalid_label": 0,
        "duplicate_batch_timestamp": 0,
    }
    observations: list[Observation] = []
    seen: set[tuple[str, datetime]] = set()
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        headers = set(reader.fieldnames or [])
        required = {batch_col, timestamp_col, product_col, temperature_col}
        if label_col:
            required.add(label_col)
        missing = required - headers
        if missing:
            raise ValueError(f"CSV is missing required columns: {', '.join(sorted(missing))}")
        if humidity_col not in headers:
            humidity_col = None
        for row in reader:
            audit["source_rows"] += 1
            batch_id = (row.get(batch_col) or "").strip()
            if not batch_id:
                audit["invalid_batch_id"] += 1
                continue
            try:
                timestamp = _parse_timestamp(row.get(timestamp_col) or "")
            except (ValueError, OverflowError):
                audit["invalid_timestamp"] += 1
                continue
            product = (row.get(product_col) or "").strip().lower()
            if product not in PRODUCT_BANDS:
                audit["invalid_product_class"] += 1
                continue
            try:
                temperature = float((row.get(temperature_col) or "").strip())
                if not isfinite(temperature):
                    raise ValueError
            except (ValueError, AttributeError):
                audit["invalid_temperature"] += 1
                continue
            humidity: float | None = None
            if humidity_col:
                raw_humidity = (row.get(humidity_col) or "").strip()
                if raw_humidity:
                    try:
                        humidity = float(raw_humidity)
                        if not isfinite(humidity) or not 0 <= humidity <= 100:
                            raise ValueError
                    except ValueError:
                        audit["invalid_humidity"] += 1
                        continue
            label: str | None = None
            if label_col:
                raw_label = (row.get(label_col) or "").strip().lower()
                if raw_label:
                    if raw_label not in LABELS:
                        audit["invalid_label"] += 1
                        continue
                    label = raw_label
            key = (batch_id, timestamp)
            if key in seen:
                audit["duplicate_batch_timestamp"] += 1
                continue
            seen.add(key)
            observations.append(
                Observation(batch_id, timestamp, product, temperature, humidity, label)
            )
            audit["accepted_rows"] += 1
    if not observations:
        raise ValueError("No valid telemetry observations were found.")
    observations.sort(key=lambda item: (item.batch_id, item.timestamp))
    return observations, audit
