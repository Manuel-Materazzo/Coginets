# Domain model

## Conceptual diagram

```mermaid
erDiagram
    DATASET ||--|| SCHEMA : "describes inputs"
    DATASET ||--o{ FOLD : "is split into"
    PREPROCESSOR ||--|| DATASET : cleans
    PIPELINE ||--o{ TRAINER : "used by"
    MODEL-WRAPPER ||--|| TRAINER : "trained by"
    TRAINER ||--o{ FOLD : evaluates
    OPTIMIZER }o--|| TRAINER : "judged by"
    OPTIMIZER ||--|| PARAMETER-SET : produces
    ENSEMBLE ||--|{ MEMBER : has
    MEMBER ||--|| TRAINER : "wraps"
    MEMBER |o--o| OPTIMIZER : "may use"
    ARTIFACT-SET ||--|| SCHEMA : contains
    ARTIFACT-SET ||--|| PREPROCESSOR : contains
    ARTIFACT-SET ||--|| PIPELINE : contains
    ARTIFACT-SET ||--|| MODEL : "contains one wrapper or ensemble"
    ARTIFACT-SET ||--o| MANIFEST : "verified by"
```

## Entities

| Entity | Meaning |
|---|---|
| Dataset | Feature table plus one target column. Rows without a target are discarded. |
| Schema | Name and type of every raw input column. It is the API's input contract. |
| Preprocessor | Project-specific cleaning applied before the pipeline, both in training and inference. |
| Pipeline | Fitted transformations (imputation, encoding and so on). |
| Model wrapper | A model of one library, for one objective. |
| Objective | Regression or classification. Fixed by the wrapper. |
| Metric | The score a trainer reports and optimizers chase. |
| Trainer | A validation strategy bound to a pipeline, a wrapper and a metric. |
| Fold | One train/validation split. |
| Splitter | What produces the folds: chosen by objective and grouping, or supplied by the user. |
| Out-of-fold prediction | The prediction for a row made by the model that did not train on it. |
| Fold model | The pipeline fitted on one fold's training rows and the model(s) trained behind it. |
| Final model | What predicts on new raw rows: the average of fold models, or one model refitted on all rows. |
| Parameter set | Hyperparameters produced by an optimizer. |
| Ensemble | Several members plus a combiner (weights or a meta-model). |
| Artifact set | The files one training run leaves for inference. |

## Metrics

| Metric | Objective | Better | Scored on |
|---|---|---|---|
| MAE (default for regression) | Regression | Lower | Values |
| MSE | Regression | Lower | Values |
| RMSE | Regression | Lower | Values |
| RMSLE (negative predictions count as 0) | Regression | Lower | Values |
| MAPE | Regression | Lower | Values |
| R² | Regression | Higher | Values |
| AUC (default for classification) | Classification | Higher | Probabilities |
| Log loss | Classification | Lower | Probabilities |
| Accuracy | Classification | Higher | Labels |
| QWK (quadratic weighted kappa) | Classification | Higher | Labels |
| F1 (binary: the larger label is positive; multiclass: macro average) | Classification | Higher | Labels |

A trainer refuses a metric that does not match its objective. Labels come from probabilities: the positive class above 0.5 for binary targets, the most probable class for multiclass ones. One module scores every metric, so trainers, ensembles, grid search and early stopping agree.

A **custom metric** can stand in for any of these: a name, a scoring function, a direction, the objective it judges, whether it takes probabilities, and optionally the name of an equivalent early stopping metric for each library. Libraries without one keep the default of their training loss, except histogram gradient boosting, which scores every round with the function itself. The function is saved with trainers and models, so it must be defined at module level (no lambdas).

## States

```mermaid
stateDiagram-v2
    [*] --> Configured
    Configured --> Tuned : optimizer (optional)
    Configured --> Validated : cross-validation or holdout
    Tuned --> Validated
    Validated --> FullyTrained : refit on all rows
    FullyTrained --> Saved : artifacts and manifest
    Saved --> Serving : API start, verification passes
    Saved --> Refused : API start, verification fails
```

After cross-validation alone, the model and pipeline in memory belong to the last fold. Only the refit produces the model meant to be saved.

## Cascade and invalidation rules

| Change | Effect |
|---|---|
| Data differs from what a caching trainer was built with (including in-place edits) | It refuses to validate; build a new trainer. |
| An ensemble is validated with different data | Members are re-validated; with the same data, results are reused. |
| An ensemble is trained again | Previous member models are replaced. |
| Any artifact file changes after the manifest was written | The API refuses to start. |
| Library versions differ from the manifest | Warning only. |
| Pipeline or preprocessor code changes | Old artifacts may no longer load: retrain. |

Artifacts are written one file at a time into one folder, and a new run overwrites the previous one. There is no versioning or rollback.
