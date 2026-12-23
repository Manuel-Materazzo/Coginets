# Kaggle improvements: design

- **Date:** 2026-12-23
- **Status:** approved (2026-12-23); work is committed straight on `master`, one commit per item
- **Scope:** the twelve suggestions agreed in conversation, built around option (a): saved models take raw rows.

## Intent

The library is used by forking it into a Kaggle competition repository (Blood-Glucose, MentalHealth and Problematic-Internet-Use branches). The goal is better leaderboard results with less notebook code. That means the techniques strong Kaggle solutions rely on (fold-averaged test predictions, seed and repeat averaging, competition metrics, OOF threshold fitting, native categoricals, diverse blends) should be library features with honest CV numbers, not hand-written cells.

What the competition branches showed (they are the reference users):
- The test rows were always passed through `pipeline.transform` before `predict`. The transformation was imputation and ordinal encoding, never scaling (the `StandardScaler` in MentalHealth is commented out). The usage was correct for refit-on-all models.
- Problematic-Internet-Use hand-wrote an OOF-fitted mapping from a regression output (PCIAT total) to ordinal classes (sii), scored with QWK (cells 36–41). That is what item 4 provides.
- Blood-Glucose hand-wrote a per-patient z-score over the whole dataset (disabled). In CV that leaks across folds. Item 5's group aggregates provide it fold-safe.
- Every notebook wrote `submission.csv` by hand.

## Goals

1. Final models average the fold models; refit-on-all stays available.
2. Early stopping patience and round cap suit low learning rates.
3. LogLoss, RMSLE, F1, MAPE and R² metrics, plus user-defined metrics.
4. Decision thresholds (QWK cutpoints, binary F1/accuracy threshold) fitted on OOF predictions, with a cross-fitted score.
5. Native categorical support, and fold-safe count, frequency, target and group-aggregate encoders.
6. Model-seed averaging.
7. More diverse ensembles: per-member pipelines, sklearn model wrappers, hill-climbing and rank-average combiners.
8. Runs (OOF and test predictions, score, params) saved to disk and blendable later.
9. Adversarial validation.
10. Optuna pruning, trial count and timeout arguments, starter params tried first, wider search spaces.
11. Extra training-only rows (Playground "original dataset").
12. Repeated K-fold, with OOF predictions averaged over the repeats.

## Non-goals

- Multiclass ensembles; label encoding for XGBoost; the API returning labels or probabilities for classifiers (backlog items, unchanged).
- Time-series splits in ensembles, nested CV, native model formats, API authentication, GPU settings.
- Experiment tracking beyond the run folders of item 8.

## Anti-goals

- **A CV number that hides a fit on the validation rows.** Every new step fitted on OOF predictions (thresholds, combiners) reports a cross-fitted score. Extra training rows are never validated. Encoders are fitted per fold.
- **Silent wrong predictions from the old calling pattern.** Passing already-transformed data to a raw-row model must raise a clear error.
- **Breaking artifacts already saved.** The API keeps serving an old `target/` folder (model plus `pipeline.pkl`).
- **A slower test suite for no reason.** The new auto-generated wrapper tests must stay fast (small data, few rounds).

## Constraints

- Python 3.10, pinned dependency versions in `src/requirements-core.txt`; no new dependencies (scipy, optuna and scikit-learn 1.5.2, with `TargetEncoder`, are already there).
- Windows development machine; the full suite takes about 3 minutes, so scoped tests while working and the full suite once per group.
- AGENTS.md: docs updated in the same change, ADRs for decisions (immutable, superseded rather than rewritten), absolute `src.` imports, minimal test classes that inherit the shared bases.

## Approaches considered (for raw rows vs. transformed input)

| Approach | Trade-off | Outcome |
|---|---|---|
| **(a) Models take raw rows.** Each fold model keeps the pipeline fitted on its own training rows. | Supersedes ADR 0005 and changes how fork code calls `predict`. In return, fold averaging is correct for any pipeline, per-member pipelines come almost for free, and the saved ensemble no longer needs the trainers. | **Chosen** by the user. |
| (b) Keep transformed input; average fold models only behind one pipeline fitted on all rows. | Wrong whenever the pipeline's output depends on its fitting rows (ordinal codes shift when a fold lacks a category, imputed medians differ). Per-member pipelines stay hard. | Rejected. |
| (c) Refit one pipeline per fold at prediction time from stored rows. | Stores the training data in the artifact, slow. | Dropped. |

## Design

### A. Raw-row models (items 1 and 7, foundation for the rest)

**Inference objects** (new module `src/models/fitted_models.py`, all subclasses of `ModelInferenceWrapper` with `takes_raw_rows = True`):

- `FoldModel`: one fitted pipeline plus one or more fitted model wrappers trained behind it (several when seeds are averaged). It records the raw input columns it was fitted on. `predict`/`predict_proba` transform once and average the models' outputs.
- `FoldAveragedModel`: a list of `FoldModel`s plus the output rules. Predictions are averaged across folds: values for regression, probabilities for classification. The output follows the trainer's metric, as validation does today: probabilities for metrics that need them (AUC, LogLoss), otherwise labels (binary threshold 0.5, multiclass argmax, mapped to the sorted class labels of `y`).
- A full refit is a `FoldAveragedModel` with one fold.

**Loud failure:** a `FoldModel` checks that the incoming frame has its recorded raw input columns. If they are missing, it raises `ValueError` saying the model takes raw rows and the data looks already transformed. An empty pipeline transforms twice harmlessly.

**Trainers:**
- `validate_model(..., keep_models=False)`. With `True`, each fold's pipeline and model wrappers are deep-copied into `trainer.fold_models`. Off by default, so tuning doesn't pay for the copies.
- `trainer.final_model(X, y, params, strategy='folds' | 'refit', scale_rounds=True)` returns a `FoldAveragedModel`. `'folds'` reuses the kept fold models of the last validation with the same data and params, or runs one. `'refit'` trains on all rows for the mean round count, multiplied by K/(K−1) when `scale_rounds` is set (only for the default K-fold; a custom splitter keeps the plain mean). The pipeline is deep-copied into the result, so later trainer use can't change it.
- `train_model` is unchanged: it stays the internal fit on transformed data.

**Ensembles:**
- The shared-pipeline requirement goes away: each member's trainer brings its own pipeline (sharing one object is still allowed). The same-folds rule stays.
- Validation keeps every member's fold models. `ensemble.train(X, y, strategy='folds' | 'refit')` builds each member's final model and returns an `EnsembleModel`, an inference-only object holding the member models, the fitted combiner and the output rules, but no trainers and no data. That also resolves the backlog item "a saved ensemble contains the training data". `Ensemble.predict` delegates to it, so existing code that saves the `Ensemble` keeps working (with the old size problem). The scripts save the `EnsembleModel`.
- `predict` takes raw rows. Within one call, members whose fitted fold pipelines are byte-identical when pickled share one transformation (cache keyed by the pickle digest). A cache miss only costs time.

**Artifacts and API:**
- The training scripts save the raw-row model and no longer write `pipeline.pkl`. The manifest lists the files it hashed: `model.pkl`, `preprocessor.pkl` and `data-model.json` are required, `pipeline.pkl` is optional.
- The API applies the preprocessor, then calls `model.predict` on raw rows when `getattr(model, 'takes_raw_rows', False)`. Otherwise it uses the legacy path: `pipeline.pkl`, then `predict`.

**ADR 0010** "Saved models take raw rows" supersedes ADR 0005. ADR 0005's status line becomes "Superseded by 0010"; its text stays.

### B. Early stopping (item 2)

- Default `early_stopping_rounds=100` for the XGBoost, LightGBM, CatBoost and HGB wrappers. TabNet keeps 20 epochs.
- Round cap: wrapper argument `max_rounds=None`. When `None`, the cap is `max(2000, ceil(200 / learning_rate))`, using the params' learning rate or else the library default (XGBoost 0.3, LightGBM 0.1, HGB 0.1, CatBoost 0.03). It replaces the hard-coded 2000 in `train_until_optimal` and HGB's `_MAX_ITERATIONS`. At the final rate of 0.03 the cap is 6667.
- The backlog line on fixed patience is reworded (patience is still a round count, but now a large one).

### C. Metrics (item 3)

- `AccuracyMetric` gains `LogLoss`, `RMSLE`, `F1`, `MAPE` and `R2`. Regression: MAE, MSE, RMSE, RMSLE, MAPE, R2. Classification: AUC, Accuracy, QWK, LogLoss, F1 (binary F1 on labels, multiclass macro F1).
- One module, `src/utils/metrics.py`, owns scoring (`score(metric, y_true, y_pred)`), whether a metric needs probabilities, and the direction. The trainer, ensembles and HGB's validation curve use it instead of their own `match` blocks.
- RMSLE clips negative predictions to 0 before scoring.
- Early-stopping names per library. `None` means "keep the library default", as QWK does today. MSE, RMSE and R² stop on the same round, so R² is watched as RMSE where there's no R² metric.

| Metric | XGBoost | LightGBM | CatBoost | TabNet |
|---|---|---|---|---|
| LogLoss | `logloss` / `mlogloss` | `binary_logloss` / `multi_logloss` | `Logloss` / `MultiClass` | `logloss` |
| RMSLE | `rmsle` | None | `MSLE` | None |
| MAPE | `mape` | `mape` | `MAPE` | None |
| R2 | `rmse` | `rmse` | `R2` | `rmse` |
| F1 | None | None | `F1` / `TotalF1` | None |

- `CustomMetric(name, fn, direction, objective, needs_probabilities=False, eval_metrics=None)` is accepted wherever an `AccuracyMetric` is. `eval_metrics` maps a library key (`'xgboost'`, `'lightgbm'`, `'catboost'`, `'tabnet'`) to its early-stopping name. `.value` is the name, for logs.

### D. Thresholds (item 4)

New module `src/postprocessing/thresholds.py`:
- `OrdinalThresholds`: cutpoints that turn a continuous score into ordered class labels, fitted to maximize QWK (or another label metric). Starting cutpoints come from the class proportions of `y` (quantiles of the score), so any scale works: sii from a sii regressor, or from a PCIAT-total regressor. They're refined with scipy Nelder-Mead and kept sorted. A multiclass probability matrix is first reduced to the expected class index.
- `BinaryThreshold`: the probability cut that maximizes F1 or accuracy, searched over the OOF probability quantiles.
- `fit_thresholds(oof_predictions, y, metric, folds)` returns the fitted thresholds and a cross-fitted score: each fold is scored with thresholds fitted on the other folds.
- `ThresholdedModel(model, thresholds)` is a raw-row model that applies them. It wraps a `FoldAveragedModel` or an `EnsembleModel`.

### E. Categoricals and encoders (item 5)

- **Native categoricals are decided by the pipeline's output dtype:** category columns go in natively, numbers as numbers. A new transformer `ToCategory` fixes the categories at fit (unseen values become missing), so train, validation and test share codes. When category columns arrive:
  - XGBoost sets `enable_categorical=True` (hist method);
  - LightGBM uses them as is;
  - CatBoost gets `cat_features` (values cast to strings, missing as a `'nan'` token);
  - HGB uses `categorical_features='from_dtype'`;
  - TabNet and the new numeric-only wrappers raise a clear error.
- `HousingPricesCompetitionDTPipeline(X, native_categorical=False)` and a new generic pipeline `GenericDTPipeline(X, categorical='ordinal' | 'onehot' | 'native', scale=False)` show the switch.
- Encoders in `src/pipelines/encoders.py`, all fitted inside the per-fold pipeline:
  - `CountEncoder` and `FrequencyEncoder` (unseen values become 0);
  - scikit-learn's `TargetEncoder` (documented, with a usage example; it cross-fits internally);
  - `GroupAggregates(group_columns, value_columns, stats=('mean', 'std'), zscore=True)`, with statistics computed on the fitting rows only.
- **ADR 0011** "Native categorical handling follows the pipeline's output dtype".

### F. Seeds, repeats and extra rows (items 6, 11, 12)

All three are trainer constructor arguments.

- **`seeds: list[int] | None`:** every fold trains once per model seed. A new `ModelWrapper.with_seed(params, seed)` sets the library's own seed name and removes its aliases. The fold's prediction is the seed average, and that is what gets scored. Rounds are averaged over everything. The `FoldModel` holds one model per seed. The cost multiplies by the number of seeds, and docs suggest tuning with a single-seed trainer.
- **`n_repeats: int = 1`:** repeat r uses the fold seed `seed + r`. Scores and rounds are averaged over all K×R folds. OOF predictions are averaged per row. Every fold model enters the final model.
  - `n_repeats > 1` with a custom `cv` is an error; use a repeated splitter as `cv` instead.
  - Grouped regression gets a seeded, shuffled group K-fold (`ShuffledGroupKFold` in `split_utils`: groups shuffled, then each one assigned to the currently smallest fold). It becomes the default for grouped regression, which also fixes the backlog item "the seed doesn't change grouped regression folds".
  - Ensembles: the rule becomes "all members have the same validation folds, and every row is validated the same number of times (at least once)". The cross-fitted ensemble score loops over all folds.
- **`extra_train: tuple[DataFrame, Series] | None`:** added to every fold's training part and to a full refit, before the pipeline is fitted. Never validated, ignored by grouping and stratification. The cached trainer's data check is unaffected.

### G. Runs and blending (item 8)

- `src/utils/runs.py`:
  - `save_run(name, oof, test_predictions, score, metric, params, folds)` writes `target/runs/<name>/` with `oof.csv` (row index, prediction, fold id), `test.csv` and `run.json` (score, metric, params, timestamp, library versions).
  - `load_runs(names)` returns a `RunSet`: OOF frame, test frame, folds, scores. It checks that the runs share their row index and folds.
- `run_experiment(name, trainer, X, y, X_test, params=None, strategy='folds')` validates with kept models, builds the final model, predicts the test rows, saves the run, and returns `(model, run)`.
- `make_submission(predictions, ids, target_column, path='submission.csv')` writes the CSV.
- **Combiners become standalone objects** (`src/ensembles/combiners.py`) with `fit(oof, y)`, `combine(predictions)` and `fit_and_combine` for cross-fitting:
  - `WeightedCombiner` (today's CMA-ES search);
  - `StackingCombiner` (today's Ridge / Logistic);
  - `HillClimbingCombiner` (Caruana selection with replacement, non-negative weights, stops when nothing improves);
  - `RankAverageCombiner` (AUC). Each member's prediction is mapped to its percentile among that member's OOF predictions, so a single API row ranks consistently.
- `Ensemble(members, combiner)`. `WeightedEnsemble` and `StackedEnsemble` stay as thin compatibility subclasses.
- `blend_runs(run_set, y, combiner)` returns the combined test predictions and the cross-fitted score.
- **ADR 0012** "An ensemble is members plus a standalone combiner; the saved ensemble is inference-only".

### H. More model types (item 7)

New wrappers, named so the test generator picks them up:
- `LinearRegressorWrapper` (Ridge) and `LinearClassifierWrapper` (LogisticRegression);
- `KNNRegressorWrapper` / `KNNClassifierWrapper`;
- `ExtraTreesRegressorWrapper` / `ExtraTreesClassifierWrapper`;
- `RandomForestRegressorWrapper` / `RandomForestClassifierWrapper`;
- `MLPRegressorWrapper` / `MLPClassifierWrapper`.

How they fit the wrapper contract:
- Linear, kNN and MLP scale their inputs internally (a `StandardScaler` inside the estimator), so they're safe behind any pipeline. One-hot encoding is the pipeline's job (`GenericDTPipeline(categorical='onehot')`).
- Round semantics:
  - forests: rounds are trees, and early stopping grows trees in warm-started stages, like HGB;
  - MLP: rounds are epochs (`partial_fit` with patience on the validation rows);
  - linear and kNN have no rounds. `fit` records the given count to keep the contract, and `train_until_optimal` fits once and reports 1.
- `get_loss` returns the validation curve, or a single point for linear and kNN.
- Grid and Bayesian spaces for each.

### I. Adversarial validation (item 9)

`src/utils/adversarial_validation.py`: `adversarial_validation(X, X_test, pipeline=None, model=None, n_splits=5, seed=0)`. It labels train rows 0 and test rows 1, cross-validates (LightGBM classifier and `GenericDTPipeline` by default), and returns:
- the AUC;
- the feature importances;
- each train row's OOF probability of looking like test, usable to build a test-like validation split.

### J. Tuning (item 10)

- `OptunaOptimizer(..., n_trials=100, timeout=None, pruning=True)`. `AccurateCrossTrainer.validate_model` gains an `on_fold(step, running_mean)` callback. The optimizer reports to the trial and raises `TrialPruned` (median pruner, 10 startup trials). The simple trainer has one fold and never prunes.
- The starter params that fall inside the space are enqueued as the first trial (Optuna), or given as `points_to_evaluate` (Hyperopt, which also gets `n_trials` and `timeout`).
- Search spaces:
  - XGBoost: `reg_lambda` log-scale 1e-3–10 (Bayesian and the regularization grid step), `min_child_weight` 1–20;
  - LightGBM: `min_child_weight` and `max_bin`, and the same log-scale regularization for the classifier and the regressor (closes that backlog item);
  - CatBoost: unchanged.

## Order of work

Each item is a separate change, with its tests and doc updates, done in this order. The suite runs in full at the end of each group.

1. **Group 1:** B (early stopping), C (metrics), J (tuning).
2. **Group 2:** A (raw-row models, ADR 0010), G (runs, submission, combiner objects, ADR 0012), F (seeds, repeats, extra rows).
3. **Group 3:** D (thresholds), E (categoricals and encoders, ADR 0011).
4. **Group 4:** H (model types and combiners), I (adversarial validation).

The training scripts, README and `docs/` move to the new calls as each item lands.

## Breaking changes (for forks)

- `predict` of saved models and ensembles takes raw rows. Drop `pipeline.transform` before it.
- `Ensemble.train` returns an `EnsembleModel`. Saving the `Ensemble` still works.
- Default patience goes from 10 to 100 rounds: slower but better-stopped training and tuning.
- Grouped regression folds are shuffled by the trainer seed, so CV numbers change.
- New scripts no longer write `pipeline.pkl`. Old target folders still load.

## Calls made in this design (not discussed, open to change)

- Fold models are kept only on request (`keep_models`), to keep tuning light.
- Refit rounds scale by K/(K−1) by default when refitting.
- Patience 100 and the `200 / learning_rate` cap formula.
- R² watched as RMSE where a library lacks it; RMSLE clips negative predictions.
- Native categoricals switch on from the pipeline's output dtype, with no wrapper flag.
- Linear, kNN and MLP wrappers scale internally.
- Rank averaging percentiles against the OOF predictions, so single-row predictions are stable.
- Grouped regression switches to a shuffled group K-fold by default.
- The design doc lives in `docs/superpowers/specs/`, outside the "implemented today" pages of `docs/`.

## Left to the builder

Exact signatures beyond those given, internal helper names, test data sizes, and the wording of docs and log messages.
