# FrostSignal

**Turn temperature logger traces into a batch review queue.**

FrostSignal is a machine-learning portfolio project for cold-chain telemetry. It converts hourly temperature and humidity readings into per-batch features, trains a Random Forest classifier, evaluates it on held-out batches, and predicts a screening category for new logs. Each prediction includes class probabilities and can be reviewed in a self-contained HTML report.

The bundled data is synthetic. Its labels are generated from known temperature-excursion scenarios so the pipeline can be demonstrated without private shipment data. Model scores on this dataset do not establish performance on real cargo or replace validated operating procedures.

## What the model uses

- Product-specific temperature bands for chilled goods, frozen goods, and produce.
- Degree-hours outside the configured band.
- Longest consecutive excursion and fraction of readings outside the band.
- Batch coverage, missing-reading estimate, temperature range, and temperature-change rate.
- Relative humidity summaries when those readings are available.
- Per-batch class probabilities and a macro-F1 evaluation report.

The model predicts one of three screening categories: **normal**, **review**, or **urgent**. These labels are workflow suggestions, not food-safety determinations.

## Project layout

~~~text
frostsignal/
├── README.md
├── CHANGELOG.md
├── CONTRIBUTING.md
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── docs/
│   ├── architecture.md
│   ├── data-dictionary.md
│   ├── interview-guide.md
│   ├── limitations.md
│   └── methodology.md
├── examples/
│   └── generate_demo.py
└── src/frostsignal/
    ├── __init__.py
    ├── __main__.py
    ├── cli.py
    ├── config.py
    ├── data.py
    ├── features.py
    ├── modeling.py
    ├── predict.py
    └── report.py
~~~

## Setup

Python 3.10 or newer is required.

~~~bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# PowerShell
.venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
python -m pip install -e .
~~~

## End-to-end demo

Generate labeled training traces, fit and evaluate the model, then make predictions:

~~~bash
python examples/generate_demo.py --output examples/data/demo_telemetry.csv --batches 360
frostsignal train examples/data/demo_telemetry.csv --artifact-dir artifacts/demo
frostsignal predict examples/data/demo_telemetry.csv \
  --model artifacts/demo/frostsignal.joblib \
  --output-dir reports/demo
~~~

The training command writes a reusable model and held-out metrics. The prediction command writes one CSV row per batch with the predicted class and probabilities, a portable visual review queue, and a short Markdown summary. The HTML report needs no server or internet connection.

## Train on your labeled history

Use one row per batch timestamp and retain a verified outcome label per historical batch:

~~~bash
frostsignal train historical_logger_data.csv \
  --batch-col shipment_id \
  --timestamp-col observed_at \
  --product-col product_type \
  --temperature-col temperature_c \
  --humidity-col humidity_pct \
  --label-col investigation_outcome \
  --artifact-dir artifacts/production-candidate
~~~

To score unlabeled readings, use the same feature columns without an outcome-label column:

~~~bash
frostsignal predict current_logger_data.csv \
  --model artifacts/production-candidate/frostsignal.joblib \
  --output-dir reports/current
~~~

See the [data dictionary](docs/data-dictionary.md) for accepted columns and product categories.

## Model evaluation

Training uses a stratified batch-level train/test split with a fixed random seed. The evaluation artifact includes per-class precision, recall, F1, macro-F1, a confusion matrix, and permutation feature importance. Keeping the split at the batch level prevents readings from the same batch from appearing on both sides of the split.

For real deployments, replace the synthetic labels with documented investigation outcomes, split by time or route, check calibration, and evaluate false negatives with domain experts.

## Interview-ready summary

> I built FrostSignal, an ML pipeline that turns temperature logger readings into batch-level risk-screening features. I engineered excursion degree-hours, consecutive violation duration, data coverage, and humidity summaries, then trained a Random Forest classifier with batch-level holdout evaluation. The CLI reports class probabilities and permutation importance so reviewers can see both the prediction and the evidence behind it. I used synthetic data for the demo and clearly separate its benchmark from real-world validation.

## Responsible interpretation

FrostSignal is a prototype for exploring telemetry and model workflows. It can produce false positives and false negatives, and its categories are not regulatory thresholds. Do not use the demo model to release, reject, or dispose of real goods. Read the [limitations](docs/limitations.md) and [methodology](docs/methodology.md).

## License

MIT. See [LICENSE](LICENSE).
