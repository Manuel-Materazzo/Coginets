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
    S --> H[Build each member's final model]
    H --> I[Inference-only ensemble model]
```

## Combiners

| Kind | Regression | Binary classification |
|---|---|---|
| Weighted | Weighted average, weights summing to 1, found by a seeded evolutionary search (1000 trials by default, starting from equal weights and from each member alone) | Same, on positive-class probabilities |
| Stacked | Ridge regression on member predictions | Logistic regression on member probabilities |
| Hill climbing | Ensemble selection: starts from the best single member and keeps adding the member (again, if already in) that improves the metric of the average most, until no addition helps (at most 100 additions by default). Weights are the share of picks, so members that never help get 0 | Same, on positive-class probabilities |
| Rank average | Refused | AUC only. Each member's probability becomes its percentile among that member's out-of-fold probabilities, and the percentiles are averaged, with equal or given weights. The reference is fixed when fitted, so one row alone gets the same value as in a batch. The output orders rows; it is not a calibrated probability |

For binary classification the combined probability becomes a label at 0.5, unless the metric is AUC, in which case probabilities are returned.

A combiner is an object of its own: it is fitted on a table of predictions (one column per member) with the target, the metric and the objective, and knows nothing about trainers. The same combiners can therefore combine any out-of-fold predictions, not only an ensemble's.

The weight search can optionally run in parallel, with the same trade-off as in [tuning](training-and-tuning.md#hyperparameter-optimizers).

## Rules

- All members share one objective. Each may have a pipeline of its own.
- All members use the same validation folds (the same sets of rows), which cover every row exactly once, or once per repeat when members repeat their folds. This is checked before any tuning or training.
- The ensemble uses the first member's metric and warns if others differ.
- The target must have a unique row index.
- Every row needs an out-of-fold prediction, so members must use cross-validation trainers.
- Multiclass targets are rejected.
- Predictions take raw rows: each member's final model transforms them with its own fitted pipelines.

## Blending saved runs

Runs saved by experiments (see [artifacts](artifacts-and-storage.md#runs)) can be blended without their trainers. Loading several runs aligns them on the rows of the first, and refuses runs on other rows, with other folds, or where only some have test predictions. Blending fits a combiner on their out-of-fold predictions, scores it by cross-fitting over their folds (as for an ensemble), and combines their test predictions into the metric's output, ready for a submission file with the competition's id column.

## Ensemble score

Validation returns, and keeps, a cross-fitted score of the combination. For each fold, a new combiner is fitted on the out-of-fold predictions of the other folds and scores that fold's rows, with the ensemble metric. The fold scores are averaged, as members' scores are, so the two compare directly. It is logged next to the best single member and the mean of the members, to show whether combining helped.

The combiner kept for predictions is the one fitted on all out-of-fold rows. A weight search or hill climb therefore runs once per fold plus once.

## Limitations

- Members tuned by an optimizer on these same folds have optimistic out-of-fold predictions, so the ensemble score is optimistic too, and tuned members look better to the combiner than untuned ones. The honest fix is nested cross-validation, which is not implemented.
- Only the combiner is cross-fitted; members are not retrained for it. The predictions it learns from come from models that saw the held-out fold, a smaller source of optimism.
- The best single member is picked on the same scores it is reported with, so it is slightly optimistic too.

## Saved ensemble model

Training returns an **ensemble model** for inference only: each member's final model and a copy of the fitted combiner ([ADR 0012](../adr/0012-ensembles-are-members-plus-a-combiner.md)). By default a member's final model is the average of the fold models its validation kept, so nothing is trained again; on request each member is instead refitted once on all rows ([final models](training-and-tuning.md#results)). The ensemble model holds no trainers and no training rows (except inside nearest-neighbour members, see [artifacts](artifacts-and-storage.md#portability)), so it is what to save. Fold pipelines that pickle to the same bytes, such as those of members built on one pipeline object, transform each request once.
