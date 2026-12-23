# 0010. Saved models take raw rows

- **Status:** Accepted
- **Date:** 2026-12-23

## Context

Averaging the models of the cross-validation folds usually beats one model refitted on all rows. But each fold fits its own pipeline, and the pipelines differ: an ordinal code shifts when a fold lacks a category, an imputed median depends on the fold's rows. A fold model given rows transformed by another pipeline gets wrong features without any error. The server transformed every request with one saved pipeline and handed the result to the model ([ADR 0005](0005-ensembles-share-one-pipeline.md)).

## Decision

A saved model takes raw rows (after the preprocessor) and transforms them itself. Each fold model keeps the pipeline fitted on its own training rows. The single-model script saves the average of the fold models, and no separate pipeline file. A model that finds the columns of the raw rows missing, for example because they were already transformed, refuses them with an error.

The server still serves bundles saved before this decision: a model without the raw-row marker gets rows transformed by the saved pipeline, and the server refuses to start when that pipeline file is missing. The pipeline file is optional in the manifest.

## Alternatives considered

- Keep transformed input and average the fold models behind one pipeline fitted on all rows: wrong whenever the pipeline's output depends on its fitting rows, and per-member pipelines in ensembles stay hard.
- Refit one pipeline per fold at prediction time from stored rows: stores the training data in the artifact, and is slow.

## Consequences

- Fold averaging is correct for any pipeline, and ensemble members can have pipelines of their own.
- Code that called `model.predict(pipeline.transform(X))` must now call `model.predict(X)`; the old call fails with an error that says so.
- A model file now holds several fitted pipelines, so it is larger.
- The server keeps a second, legacy path until old bundles are retrained.
