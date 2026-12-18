# Methodology

## Product bands

The demo config defines illustrative bands for chilled goods, frozen goods, and produce. Bands are package defaults for synthetic examples and can be edited for experiments. They are not official food-handling standards.

## Feature extraction

Each batch is sorted by timestamp and summarized into a single vector. Features include product-class indicators, mean/standard-deviation/minimum/maximum temperature, humidity summaries, degree-hours above or below the configured band, the fraction of observations outside the band, maximum consecutive excursion duration, absolute temperature-change rate, observed sample count, covered-hour estimate, and estimated missing fraction.

Missing timestamps are not interpolated. Coverage features make gaps visible to the model and report.

## Synthetic labels

The generator injects normal traces, short moderate excursions, and long severe excursions. These scenarios are labeled normal, review, and urgent to exercise a three-class pipeline. This creates a reproducible demo but also means the model learns a synthetic label rule rather than a verified real-world outcome.

## Training and evaluation

The training path creates one feature row per batch, checks that each batch has one consistent outcome label, and uses a stratified train/test split with a fixed seed. A Random Forest classifier is fit on the training portion. The held-out portion is used for per-class precision/recall/F1, macro-F1, a confusion matrix, and permutation feature importance.

## Prediction

The model returns probabilities for its trained classes. The highest-probability class is reported alongside the full distribution. No probability threshold is interpreted as a safety guarantee.
