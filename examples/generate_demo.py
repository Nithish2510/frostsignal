#!/usr/bin/env python3
"""Generate deterministic, labeled synthetic temperature logger traces."""

from __future__ import annotations

import argparse
import csv
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

from frostsignal.config import PRODUCT_BANDS


def generate(output: Path, batches: int = 360, seed: int = 41) -> int:
    rng = random.Random(seed)
    start = datetime(2025, 2, 1, tzinfo=timezone.utc)
    products = tuple(PRODUCT_BANDS)
    written = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "batch_id",
                "timestamp",
                "product_class",
                "temperature_c",
                "relative_humidity_pct",
                "outcome_label",
            ]
        )
        for batch_number in range(batches):
            product = products[batch_number % len(products)]
            lower, upper = PRODUCT_BANDS[product]
            center = (lower + upper) / 2
            scenario = batch_number % 10
            label = "normal" if scenario < 5 else ("review" if scenario < 8 else "urgent")
            direction = 1 if rng.random() >= 0.5 else -1
            if label == "normal":
                excursion_start, excursion_length, excursion_size = -1, 0, 0.0
            elif label == "review":
                excursion_start = rng.randint(20, 120)
                excursion_length = rng.randint(3, 6)
                excursion_size = 2.2
            else:
                excursion_start = rng.randint(12, 90)
                excursion_length = rng.randint(18, 32)
                excursion_size = 6.5
            batch_start = start + timedelta(hours=batch_number * 2)
            for hour in range(168):
                if rng.random() < 0.008:
                    continue
                temperature = center + rng.gauss(0, 0.28)
                if excursion_start <= hour < excursion_start + excursion_length:
                    boundary = upper if direction > 0 else lower
                    temperature = boundary + direction * excursion_size + rng.gauss(0, 0.35)
                humidity = min(100.0, max(0.0, 62.0 + rng.gauss(0, 7.0)))
                if excursion_start <= hour < excursion_start + excursion_length:
                    humidity = min(100.0, humidity + 5.0)
                timestamp = batch_start + timedelta(hours=hour)
                writer.writerow(
                    [
                        f"batch-{batch_number + 1:04d}",
                        timestamp.isoformat().replace("+00:00", "Z"),
                        product,
                        f"{temperature:.2f}",
                        f"{humidity:.1f}",
                        label,
                    ]
                )
                written += 1
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("examples/data/demo_telemetry.csv"),
        help="CSV file to write",
    )
    parser.add_argument("--batches", type=int, default=360, help="Number of synthetic batches")
    args = parser.parse_args()
    if args.batches < 30:
        parser.error("generate at least 30 batches so all classes can be represented")
    count = generate(args.output, batches=args.batches)
    print(f"Wrote {count:,} telemetry rows across {args.batches} batches to {args.output}")


if __name__ == "__main__":
    main()
