# Contributing

Thanks for your interest in FrostSignal.

- Preserve batch-level grouping when building model features or evaluating splits.
- Document changes to temperature bands, synthetic labels, and feature definitions.
- Keep the synthetic-vs-real-data distinction explicit in examples and reports.
- Do not describe a model output as a verified safety decision.

## Local workflow

~~~bash
python -m pip install -r requirements.txt
python examples/generate_demo.py --output examples/data/demo_telemetry.csv
frostsignal train examples/data/demo_telemetry.csv --artifact-dir artifacts/demo
~~~

When proposing a change, explain the modeling question it addresses and include a small example of the expected output.
