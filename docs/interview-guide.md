# FrostSignal — Interview Guide

## One-minute introduction

“FrostSignal is an ML prototype for turning cold-chain temperature logger traces into a batch review queue. I aggregate timestamped readings into features such as degree-hours outside a product band, the longest continuous excursion, coverage gaps, temperature variability, and humidity summaries. I train a Random Forest classifier at the batch level, evaluate it with a stratified holdout, and expose both class probabilities and permutation importance. The demo uses synthetic labels, so I present those metrics as a pipeline demonstration rather than evidence of real-world performance.”

## Why use a batch-level model?

The operational question concerns a shipment or monitored batch, not an isolated sensor row. Aggregating each batch keeps the prediction unit aligned with the review workflow and prevents rows from one batch being split between training and evaluation.

## Why Random Forest?

It handles nonlinear feature interactions, works with mixed feature scales, and provides a useful baseline for tabular data. The project supplements built-in tree importance with permutation importance measured on held-out batches. Neither importance method proves causality.

## What is degree-hours outside range?

For each observation, the feature adds the number of degrees above the configured upper band or below the lower band. Summing those deviations over hourly readings approximates both excursion magnitude and duration in one interpretable feature.

## How was the model evaluated?

FrostSignal creates a stratified split over batch-level feature rows. It reports per-class precision, recall, and F1, macro-F1, and a confusion matrix. Keeping entire batches together prevents within-batch leakage.

## What are the key limitations?

- Demo labels are generated from synthetic excursion scenarios, not expert investigations.
- Product temperature bands are illustrative defaults, not regulatory advice.
- Sensor placement, calibration, packaging, route conditions, and product-specific rules are not modeled.
- A high predicted probability is not proof of unsafe product, and a low probability is not proof of safety.
- Random holdout metrics on synthetic data do not establish performance on future routes or real shipments.

## Follow-up work

1. Replace generated labels with independently reviewed investigation records.
2. Evaluate by future time period, route, and sensor hardware generation.
3. Calibrate class probabilities and inspect false-negative costs with domain experts.
4. Add model-versioning and monitoring for feature and label drift.
