# Training and tuning

## Trainers

A trainer answers two questions: how good is this model with these parameters (validation), and what is the final model (full training).

| Trainer | Validation | Use |
|---|---|---|
| Simple | One holdout: about 25%, stratified for classification or split by group; with a custom splitter, its first split | Quick experiments |
| Accurate cross | K-fold cross-validation, 5 folds by default | Reliable scores; required by ensembles |
| Cached accurate cross | Same, with folds prepared once from the data given at creation | Tuning, where many validations reuse the same data |

## Splits

**The split must mirror how the test set relates to the training set**: later in time, new groups (patients, stores), or both. A split that doesn't gives a score the test set won't reproduce. Shuffled folds over overlapping time windows put near-copies of validation rows into training: the score is optimistic and early stopping picks far too many rounds.

Default fold choice:

| Objective | Without grouping columns | With grouping columns |
|---|---|---|
| Regression | Shuffled K-fold | Shuffled group K-fold |
| Classification | Stratified K-fold | Stratified group K-fold |

Grouping keeps rows that share the same values from appearing on both sides of a split. The grouping columns are still model features: the folds show how the model does on unseen groups, but the final model can still learn from the group values. If the test set has only new groups, leave those columns out in the pipeline.

Shuffled group K-fold (grouped regression) shuffles the groups with the seed, then gives each to the fold with the fewest rows so far: fold sizes differ by at most the largest group.

Every trainer takes a **seed** (0 by default) for the shuffled splits and the holdout. Another seed gives fresh folds, to check a result or to average over several runs. With the pinned scikit-learn version, shuffling stratified group K-fold weakens its stratification (folds can have quite different class shares) and doesn't reorder groups with identical class counts; groups are still never split.

Every trainer also takes a **custom splitter** (any scikit-learn splitter, for example a time-series split), which replaces the default choice in validation and tuning; the seed and the fold count are then ignored. It receives the groups of the grouping columns, and only a group-aware splitter honors them. A shuffling splitter needs its own fixed seed, or every validation uses different folds. A splitter that never validates some rows (a time-series split) gives out-of-fold predictions for the others only, which ensembles don't accept. The simple trainer uses the first split, which in a time-series split is the one with the least training data.

Cross-validation trainers can **repeat** the default folds: repeat r shuffles with seed + r, so the folds differ between repeats. Every row then gets one out-of-fold prediction per repeat; they are averaged per row (probabilities before they become labels), and the row keeps its first repeat's fold number. The score and round count are means over all folds of all repeats, and each fold's score is kept. The final fold-average model averages the fold models of every repeat. Repeats need the default folds (not a custom splitter) and a unique row index.

Trainers also take **extra training rows** (features and target), for example the original dataset a synthetic competition set was generated from. They are added to the training part of every fold and to a refit, are never validated or scored, and play no part in grouping or stratification. Their columns must be those of the training rows.

For time series without a suitable splitter, a helper cuts each series into contiguous blocks of rows, to use as a grouping column. It keeps neighbouring rows together, but it doesn't validate on the future, and the block column must be left out of the features.

## Results

The pipeline is fitted on the training rows of each fold only, and receives their target, so supervised encodings stay out of the validation rows. When training with early stopping or a fixed round count, the wrapper is first told the trainer's metric, so that it can watch it while stopping. Early stopping waits 100 rounds without improvement by default, and its round cap grows as the learning rate shrinks ([model wrappers](model-wrappers.md#contract)).

**Seed averaging** (optional): given a list of model seeds, every fold trains one model per seed, under the library's seed parameter, and scores their average: probabilities are averaged before they become labels, and the fold's round count is the mean of the seeds'. Fold models and refits keep one model per seed. Tuning is several times slower with seeds, so tune with a single-seed trainer and average seeds for the final validation and model.

Cross-validation returns the mean score, the mean best round count (rounded down) and, on request, the out-of-fold predictions, each with the number of the fold that predicted it. On request it also keeps a copy of every fold's fitted pipeline and model, as **fold models**.

The trainer then builds the **final model**, in one of two ways:

- **Fold average** (default): the fold models of the validation, averaged. Each fold model transforms rows with its own pipeline, so the transformation matches what its model was trained on. The kept fold models are reused when the last validation used the same rows and parameters, otherwise the trainer validates again.
- **Refit**: one model trained on all rows for the mean best round count. After K-fold cross-validation the count is multiplied by K/(K−1), rounded up, because the refit sees that many more rows than each fold did (not with a custom splitter, whose training share is unknown, nor with a simple trainer).

Final models **take raw rows**, as given to the trainer: they transform them themselves. Rows already transformed by the pipeline are refused with an error, rather than predicted wrongly. Regression models predict values. Classification models predict probabilities when the metric judges probabilities (AUC, log loss), and labels otherwise, with a 0.5 threshold for two classes and the most probable class for more; class probabilities are available for every classifier.

```mermaid
flowchart TD
    A[Parameters] --> B{Round count given?}
    B -- no --> C[Each fold: stop early on validation]
    B -- yes --> D[Each fold: train exactly that many]
    C --> E[Mean score, mean best round count, fold models]
    D --> E
    E --> F{Final model}
    F -- fold average --> G[Average of the fold models]
    F -- refit --> H[One model on all rows]
```

## Decision thresholds

Some metrics judge labels that a model doesn't predict directly. Thresholds turn its out-of-fold outputs into labels, and are then applied to the final model:

- **Ordinal cutpoints**, for an ordered target judged by quadratic weighted kappa (or any label metric): a regression score, or class probabilities reduced to their expected class, is cut at sorted cutpoints between consecutive classes. The search (Nelder-Mead) starts from the score quantiles at the cumulative class shares and maximizes the metric; it works on standardized scores, so the scale of the scores doesn't matter.
- **A binary threshold**, for a label metric such as F1 on an imbalanced target: the 1st to 99th percentiles of the positive-class probabilities are tried, and the best one is kept.

Fitting thresholds on the same rows they are scored on is optimistic, so they are also **scored by cross-fitting**: each fold's rows get labels from thresholds fitted on the other folds, and all the labels are scored together. A class missing from some folds' training rows is handled (those thresholds simply don't predict it). The thresholds kept are fitted on all rows. Wrapped around a final model or ensemble model, they make a model that takes raw rows and predicts labels.

Example, an ordinal target judged by QWK and learned as a regression (as in the Problematic Internet Use competition): validate the regressor keeping its fold models, fit ordinal cutpoints on its out-of-fold predictions with their fold numbers, compare the cross-fitted QWK to the regressor's own score, and save the final model wrapped with the cutpoints.

## Hyperparameter optimizers

All take a trainer as the judge, search in the direction of its metric, restart from the model's baseline on every run, and apply a chosen **final learning rate** to the returned parameters only (the search itself runs at the baseline rate).

| Optimizer | Strategy | Evaluation |
|---|---|---|
| Custom grid (recommended grid) | Step by step: search one group of parameters, fix the winners, move on | The trainer's own validation, early stopped for every combination |
| Default grid | Same steps, using scikit-learn's grid search | The trainer's folds, with a round count re-estimated before every step and fixed within it |
| Optuna | Bayesian search, 100 trials by default, optional time limit, pruning | The trainer's own validation |
| Hyperopt | Bayesian search, 100 trials by default, optional time limit | The trainer's own validation |

Both Bayesian searches try the model's starter parameters first, for the keys their space covers (Hyperopt, which needs a value for every key, takes the middle of the range for the others). Optuna prunes by default: the trainer reports its running mean score after every fold, and after 10 complete trials a trial whose running mean is worse than the median of earlier trials at the same fold stops there. A one-fold (simple) trainer never prunes. Pruning is off when trials run in parallel processes.

Each combination of the custom grid gets its own round count, so steps that change model capacity (such as tree depth) are compared fairly. Scikit-learn's grid search cannot stop early per combination: the default grid stays biased, within a step, towards the values that suit the step's round count.

Tuning picks parameters on the same folds that then score them, so **a score obtained after tuning on those folds is optimistic**. Re-score the chosen parameters on fresh folds (another seed) or on data kept aside.

Searches are seeded and reproducible. The Optuna optimizer can optionally run trials in parallel processes; results are then no longer reproducible, and this does not work on Windows without a Dask cluster.

The default training script uses the default grid with a cached cross-validation trainer and a final learning rate of 0.03.
