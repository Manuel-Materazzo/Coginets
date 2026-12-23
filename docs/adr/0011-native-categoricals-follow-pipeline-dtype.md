# 0011. Native categorical columns follow the pipeline's output type

- **Status:** Accepted
- **Date:** 2026-12-23

## Context

Every pipeline turned categories into ordinal codes, which tree models split on as if they were ordered. XGBoost, LightGBM, CatBoost and histogram gradient boosting can split on categories themselves, usually better, but each library is told about them differently: a flag, the pandas type, a list of column names, or a setting whose default changes between scikit-learn versions.

## Decision

The pipeline decides: a column it outputs with the pandas category type is a native categorical column. A transformer turns columns into category columns with the categories seen at fit, and values unseen at fit become missing. Each wrapper then does what its library needs: XGBoost always enables categorical support, LightGBM reads the type as it is, histogram gradient boosting is told to read categories from the type, CatBoost gets the category columns' names at fit and their values as text, and TabNet refuses category columns with an error naming them. The generic pipeline offers ordinal, one-hot and native encodings.

## Alternatives considered

- A per-wrapper list of categorical column names: duplicates what the pipeline already knows, and breaks when a pipeline renames columns.
- A trainer option that converts columns: the conversion would sit outside the fitted pipeline, so the final model could not reproduce it on raw rows.

## Consequences

- Switching between ordinal codes and native categories is a pipeline setting; models and trainers don't change.
- Scikit-learn searches (the default grid) build CatBoost without data, so they can't tell it the category columns: use the custom grid or Bayesian optimizers with native categories and CatBoost.
- CatBoost's category statistics are slow on very small data.
