# Architecture

1. data.py parses telemetry CSV rows, validates core fields, and records row-quality counts.
2. features.py aggregates timestamped readings into one feature vector per batch.
3. modeling.py creates a stratified batch-level holdout, trains a scikit-learn Random Forest, and writes metrics plus the serialized artifact.
4. predict.py loads the model artifact and returns class probabilities for unlabeled batch traces.
5. report.py renders CSV predictions as static HTML and Markdown.
6. cli.py exposes train and predict commands.

The boundary between feature extraction and the estimator is intentional: it makes the feature table inspectable and lets the same transformation be used during training and inference.
