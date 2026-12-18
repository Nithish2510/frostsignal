# Data dictionary

## Telemetry input

| Default column | Required | Meaning |
| --- | --- | --- |
| batch_id | Yes | Stable identifier for one shipment or monitored batch. |
| timestamp | Yes | ISO-8601 time for a temperature observation. |
| product_class | Yes | One of chilled, frozen, or produce. |
| temperature_c | Yes | Temperature in degrees Celsius. |
| relative_humidity_pct | No | Relative humidity from 0 to 100 percent. |
| outcome_label | Training only | Historical review outcome: normal, review, or urgent. |

CLI flags can map different source column names to these fields. Duplicate batch/timestamp pairs are counted and the first valid row is retained. Invalid rows are counted in the audit.

## Feature groups

- Product band indicators identify the product category without imposing an artificial numeric order.
- Temperature summaries describe the observed range and variability.
- Excursion features quantify degree-hours and the longest consecutive run outside the configured band.
- Coverage features report observed rows and an estimated missing-hour fraction.
- Humidity features summarize available measurements and expose missingness.
