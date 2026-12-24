# Data processing

Three stages turn a file into model input: loading, preprocessing and the transformation pipeline.

```mermaid
flowchart LR
    File[CSV in resources] --> Load[Load: rename columns, drop rows without target and non-features]
    Load --> Schema[Record input schema]
    Schema --> Pre[Preprocess in place]
    Pre --> Pipe[Pipeline: fit on training rows, apply to others]
    Pipe --> Model
```

## Loading

- `+` is spelled out as `plus`, so that signed names such as lags before and after stay distinct. Other characters than letters, digits and underscore become underscores, and leading or trailing underscores are removed.
- Loading fails loudly if two columns end up with the same or an empty name, or if the target or a column to drop is missing.
- Columns that are not features, such as a row id, can be named to be dropped. The bundled scripts drop the house id, so it is neither a model input nor part of the input schema, and the API rejects it as an unknown field.
- The number of rows dropped for a missing target is logged, and rows whose features repeat an earlier row are counted in a warning, because copies spread over folds inflate scores.
- Loading training and test files together is a separate option. It keeps only the features present in both, warns about the others, and also returns the test features in the same column order, plus the dropped columns (e.g. ids for a submission).

## Train/test check

An explicit helper that the user calls; nothing runs it automatically. It logs and returns the columns found on one side only, differing types, categories that only the test set has, and columns that are constant on one side only. On request it also runs adversarial validation: a quick classifier is cross-validated at telling training rows from test rows, and its score (0.5 means indistinguishable) is reported with the features that separate the two. It is off by default because it trains models. Row ids should be dropped first, since they separate the sets by themselves.

For more than a yes or no, a separate adversarial validation labels training rows 0 and test rows 1 and cross-validates a classifier (LightGBM on the generic pipeline by default, or a given pipeline and model) with the usual trainer. It returns the AUC, the feature importances averaged over the fold models, and each training row's out-of-fold probability of looking like a test row. The most test-like training rows can serve as a validation split that resembles the test set. Rows of the two sets that share an index label stay distinct.

## Input schema

Recorded from the raw columns, **before** preprocessing, because API clients send raw data. Each column is integer, float, string, boolean or datetime. Columns holding booleans or numbers in a generic or categorical type are typed by their content.

## Preprocessor

The project's hook for cleaning that is not a fitted transformation. It modifies the table it receives, and its result must not depend on seeing other rows of the training set, since the API runs it on each request. The bundled one does nothing. Preprocessing must happen before the pipeline is built, so the pipeline sees the final columns.

## Pipeline

- Sorts columns by type into categorical (text, category, boolean) and numerical (numbers, excluding durations). Other types are reported, and pipelines that select by type drop them.
- Produces named columns, which feature importance relies on. A custom step that cannot do this still works, with a warning that names may be lost.
- Cross-validation fits a separate copy per fold, so nothing learned from validation rows leaks into training.
- The pipeline receives the target of the training rows when it is fitted, so supervised steps work.
- Every statistic computed across rows (target or frequency encoding, group aggregates, ranks) belongs in the pipeline, not in the preprocessor, which sees validation rows.

Three pipelines ship:

| Pipeline | Behaviour |
|---|---|
| House prices (example) | Fills a missing "Functional" rating with "typical". Where the dataset description says a missing category means the house has no such thing (pool, garage, basement, fence, alley and so on), it becomes its own category; other missing categories take the most frequent value. Missing numbers take the median (TabNet cannot take gaps), with an extra flag for street frontage, masonry area and garage year. Ordinal encoding with a reserved code for unseen categories, or optionally native category columns (missing categories then stay missing). |
| Generic | For any table. Missing numbers take the median (optional), optionally followed by standardization for linear models, neural networks and nearest neighbours. Missing categories become their own "missing" category (optional), then categories are encoded as ordinal codes (unseen ones get a reserved code), one-hot columns (unseen ones get all zeros) or native category columns (unseen ones become missing). |
| Pass-through | No transformation. |

**Native category columns** are pandas category columns with the categories seen when the pipeline was fitted ([ADR 0011](../adr/0011-native-categoricals-follow-pipeline-dtype.md)). XGBoost, LightGBM, CatBoost and histogram gradient boosting split on them directly; TabNet refuses them.

## Fold-safe encoders

Encoders that learn statistics across rows go in the pipeline, which each fold fits on its own training rows. Each outputs only its new columns, so it is used as an extra branch of a column transformer next to the usual steps:

| Encoder | Output | Rows it hasn't seen |
|---|---|---|
| Count | Per column, how many fitting rows have the row's value | Unseen or missing values get 0 |
| Frequency | Per column, the share of fitting rows (with a value) that have it | Unseen or missing values get 0 |
| Group aggregates | Per group of one or more columns, statistics of value columns (mean and standard deviation by default), and how many group standard deviations each row's value is from its group mean | Unseen groups get missing statistics; a group with a zero or undefined standard deviation gives a missing z-score |

Target encoding needs no encoder of its own: scikit-learn's `TargetEncoder` works as a pipeline branch, because the pipeline receives the target of each fold's training rows, and it cross-fits within them as well. For example, a branch `('target', TargetEncoder(target_type='continuous'), ['city'])` replaces each city with a smoothed mean of the training target.

## Optional feature helpers

Not used by the bundled scripts.

- **Time:** calendar parts and cyclical (sine/cosine) encodings from dates, times or day counts. With day counts, weekday and month are approximate.
- **Text:** cleaning (emoji, encoding errors, markup, links, handles, stop words) and three readability scores. Needs optional packages and a one-off stop-word download ([Provisioning](../operations/provisioning.md)).
- **Synthetic data:** a standalone script generates sample rows resembling the example dataset.
