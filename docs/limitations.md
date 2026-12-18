# Limitations and intended use

FrostSignal is a portfolio prototype for learning a telemetry-to-model workflow. It is not validated for cargo disposition, compliance reporting, or safety decisions.

- Synthetic labels encode simple temperature-excursion scenarios and omit real product context.
- The example temperature bands are demonstration settings, not authoritative handling limits.
- A sensor reading may be wrong, poorly located, delayed, or missing.
- Humidity and temperature alone do not describe packaging, product core temperature, route, duration before loading, or handling history.
- False negatives and false positives are possible. Review the trace and relevant procedures with qualified operators.
- Training and holdout scores describe only the provided labeled sample.

Use this project to explore feature engineering and ML evaluation. Do not use the bundled model to release, reject, or dispose of real goods.
