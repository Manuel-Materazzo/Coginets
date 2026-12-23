# 0012. Ensembles are members plus a combiner, and save an inference-only model

- **Status:** Accepted
- **Date:** 2026-12-23

## Context

An ensemble held its members' trainers, which hold the training data and folds, and it was itself the saved model: the model file leaked the dataset and was large. The weight search and the meta-learner lived inside the ensemble classes, so they could not combine other predictions, such as those of saved runs. All members had to share one pipeline, because the server transformed a request once ([ADR 0005](0005-ensembles-share-one-pipeline.md)). Since [ADR 0010](0010-saved-models-take-raw-rows.md) every final model transforms raw rows itself.

## Decision

An ensemble is a list of members and a combiner. The combiner is an object of its own, fitted on a table of out-of-fold predictions with the target, metric and objective; it knows nothing about trainers.

Training an ensemble returns an inference-only ensemble model: each member's final model (by default the average of the fold models kept by validation, so nothing is trained again) and a copy of the fitted combiner. It holds no trainers and no training rows, and it is what gets saved. Members may have pipelines of their own. Fold pipelines that pickle to the same bytes transform each request once.

## Alternatives considered

- Keep saving the ensemble, stripping the data from its trainers: fragile, as every trainer type would need to know what to strip.
- Keep the shared-pipeline rule: no longer needed, and it stopped members from preprocessing differently.

## Consequences

- The model file no longer contains the dataset.
- Members can mix preprocessing styles (scaled inputs for linear models, ordinal codes for trees).
- The same combiners can blend saved runs.
- The ensemble's own `predict` delegates to the trained ensemble model, so it needs `train` first.
