# Ensembles

An ensemble combines several members, each being a trainer with either fixed parameters or an optimizer to find them.

## Flow

```mermaid
flowchart TD
    A[For each member] --> B{Parameters given?}
    B -- no, has optimizer --> C[Tune, final learning rate 0.03]
    B -- yes --> D[Cross-validate]
    C --> D
    D --> E[Collect out-of-fold predictions]
    E --> F[Leaderboard, best first]
    F --> G[Fit the combiner]
    G --> S[Score the combination by cross-fitting]
    S --> H[Refit every member on all rows]
```

## Combiners

| Kind | Regression | Binary classification |
|---|---|---|
| Weighted | Weighted average, weights summing to 1, found by a seeded evolutionary search (1000 trials by default, starting from equal weights and from each member alone) | Same, on positive-class probabilities |
| Stacked | Ridge regression on member predictions | Logistic regression on member probabilities |

For binary classification the combined probability becomes a label at 0.5, unless the metric is AUC, in which case probabilities are returned.

A combiner is an object of its own: it is fitted on a table of predictions (one column per member) with the target, the metric and the objective, and knows nothing about trainers. The same combiners can therefore combine any out-of-fold predictions, not only an ensemble's.

The weight search can optionally run in parallel, with the same trade-off as in [tuning](training-and-tuning.md#hyperparameter-optimizers).

## Rules

- All members share one pipeline instance and one objective.
- All members use the same validation folds (the same sets of rows), which cover every row exactly once. This is checked before any tuning or training.
- The ensemble uses the first member's metric and warns if others differ.
- The target must have a unique row index.
- Every row needs an out-of-fold prediction, so members must use cross-validation trainers.
- Multiclass targets are rejected.
- Predictions take data that has already been transformed by the shared pipeline.

## Ensemble score

Validation returns, and keeps, a cross-fitted score of the combination. For each fold, a new combiner is fitted on the out-of-fold predictions of the other folds and scores that fold's rows, with the ensemble metric. The fold scores are averaged, as members' scores are, so the two compare directly. It is logged next to the best single member and the mean of the members, to show whether combining helped.

The combiner kept for predictions is the one fitted on all out-of-fold rows. The weight search therefore runs once per fold plus once.

## Limitations

- Members tuned by an optimizer on these same folds have optimistic out-of-fold predictions, so the ensemble score is optimistic too, and tuned members look better to the combiner than untuned ones. The honest fix is nested cross-validation, which is not implemented.
- Only the combiner is cross-fitted; members are not retrained for it. The predictions it learns from come from models that saw the held-out fold, a smaller source of optimism.
- The best single member is picked on the same scores it is reported with, so it is slightly optimistic too.

See the [backlog](../product/backlog.md) for what a saved ensemble contains.
