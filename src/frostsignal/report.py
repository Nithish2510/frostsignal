"""CSV, HTML, and Markdown output for prediction results."""

from __future__ import annotations

import csv
import html
from pathlib import Path
from typing import Any


def write_predictions(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        raise ValueError("there are no predictions to write")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def render_html(rows: list[dict[str, Any]], audit: dict[str, int]) -> str:
    probability_columns = sorted(
        key for key in rows[0] if key.startswith("probability_")
    ) if rows else []
    headings = [
        "batch_id",
        "product_class",
        "predicted_category",
        "confidence",
        *probability_columns,
        "estimated_missing_fraction",
    ]
    header = "".join(f"<th>{html.escape(name.replace('_', ' ').title())}</th>" for name in headings)
    body = []
    for row in rows:
        cells = "".join(f"<td>{html.escape(str(row.get(name, '')))}</td>" for name in headings)
        body.append(f"<tr>{cells}</tr>")
    audit_text = " · ".join(
        f"{html.escape(key.replace('_', ' ').title())}: {value}"
        for key, value in audit.items()
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FrostSignal prediction report</title>
<style>
body{{font:16px/1.55 system-ui,sans-serif;max-width:1180px;margin:36px auto;padding:0 20px;color:#172033;background:#f3f6fa}}
h1{{font-size:2.2rem}}.lead{{color:#586579;max-width:850px}}.card{{background:#fff;border:1px solid #dce3ed;border-radius:12px;padding:18px 22px;margin:18px 0;overflow:auto}}
table{{border-collapse:collapse;width:100%;font-size:.9rem}}th,td{{padding:9px 10px;border-bottom:1px solid #e8edf3;text-align:left;white-space:nowrap}}th{{background:#edf3f8;position:sticky;top:0}}
.notice{{border-left:4px solid #e19a28;padding:10px 14px;background:#fff7e6;color:#644300}}
</style></head><body>
<h1>FrostSignal</h1><p class="lead">Batch-level ML screening results. Use the probabilities to prioritize review of the telemetry trace.</p>
<p class="notice">Prototype only: a model category is not a food-safety determination or cargo-release instruction.</p>
<section class="card"><h2>Predicted batches</h2><table><thead><tr>{header}</tr></thead><tbody>{''.join(body)}</tbody></table></section>
<section class="card"><h2>Input audit</h2><p>{audit_text}</p></section>
</body></html>"""


def render_markdown(rows: list[dict[str, Any]], audit: dict[str, int]) -> str:
    counts: dict[str, int] = {}
    for row in rows:
        label = row["predicted_category"]
        counts[label] = counts.get(label, 0) + 1
    lines = [
        "# FrostSignal prediction summary",
        "",
        "Prototype screening output only. Model labels do not determine product safety.",
        "",
        f"- Batches scored: {len(rows)}",
    ]
    lines.extend(f"- Predicted {label}: {count}" for label, count in sorted(counts.items()))
    lines.extend(["", "## Input audit", ""])
    lines.extend(f"- {key.replace('_', ' ').title()}: {value}" for key, value in audit.items())
    lines.extend(["", "## Highest-confidence predictions", ""])
    lines.extend(
        f"- {row['batch_id']} ({row['product_class']}): {row['predicted_category']} "
        f"at {row['confidence']:.1%}"
        for row in sorted(rows, key=lambda item: item["confidence"], reverse=True)[:10]
    )
    return "\n".join(lines) + "\n"
