# 0005. Ensemble members share one pipeline; binary classification combines probabilities

- **Status:** Superseded by [0010](0010-saved-models-take-raw-rows.md)
- **Date:** 2026-12-23 (recorded retroactively)

## Context

The server transforms a request once and hands the result to the model. Members trained on different transformations would silently receive wrong features. Averaging class labels is meaningless.

## Decision

All members must use the same pipeline instance. Binary classification combines positive-class probabilities and thresholds at the end. Multiclass ensembles are refused.

## Alternatives considered

- Each member carries its own pipeline: more flexible, changes what the model receives. Open in the [backlog](../product/backlog.md).
- Vote on labels: loses ranking information needed for AUC.

## Consequences

- Inference stays identical for a single model and an ensemble.
- Models that want different preprocessing cannot be mixed well.
