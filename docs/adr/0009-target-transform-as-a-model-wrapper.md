# 0009. Target transforms are a wrapper around a model wrapper

- **Status:** Accepted
- **Date:** 2026-12-23

## Context

Skewed regression targets are often learned better on a log scale, and some competition metrics are defined there. Transforming the target by hand moves every metric and prediction to the transformed scale, and the inverse has to be remembered at inference time.

## Decision

The transform is an explicit regression model wrapper that contains another one. It transforms the targets on the way in and inverts predictions on the way out, with `log1p` as the default. Nothing is transformed unless the user wraps a model.

## Alternatives considered

- A trainer option: every trainer, ensemble and optimizer would have to apply the inverse, and the transform would not be saved with the model, so inference would need it separately.
- A pipeline step: pipelines transform features only, and do not see predictions.
- Transforming the target in the notebook: the inverse is easy to forget and is not part of the saved artifacts.

## Consequences

- Trainers need no change, and the saved model predicts on the original scale.
- The trainer's metric is measured on the original scale, while the inner model's loss and early stopping use the transformed scale. To score on the transformed scale, the metric itself has to say so.
- Custom transform functions must be picklable and importable wherever the model is loaded.
- A grid search has to route model parameter names through the scikit-learn wrapper, which needs a small subclass.
