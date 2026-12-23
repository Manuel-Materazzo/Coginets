# Kaggle Improvements Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement the twelve Kaggle improvements of the design. Saved models take raw rows; fold-averaged final models; seeds, repeats and extra rows; new metrics, thresholds, categoricals, encoders, model types, combiners, runs and adversarial validation.

**Architecture:** Trainers keep each fold's fitted pipeline and model(s) as `FoldModel`s. A `FoldAveragedModel` predicts from raw rows. Ensembles become members plus a standalone `Combiner`, and save an inference-only `EnsembleModel`. Metric logic moves to one module, `src/utils/metrics.py`, which trainers, ensembles, HGB and post-processing share.

**Tech Stack:** Python 3.10, pandas 2.2, scikit-learn 1.5.2, xgboost 2.1.2, lightgbm 4.5.0, catboost 1.2.7, optuna 4.0, hyperopt 0.2.7, scipy 1.14, pytorch-tabnet 4.1, FastAPI; tests are `unittest` classes run by pytest.

**Spec:** `docs/superpowers/specs/2026-12-23-kaggle-improvements-design.md`

## Global Constraints

- No new dependencies; `src/requirements-core.txt` stays as is.
- Absolute imports from `src.`; snake_case functions, PascalCase classes; model wrappers end in `Wrapper`. A module defining a concrete wrapper ends in `_regressor`/`_classifier`. Shared base modules define no class ending in `RegressorWrapper`/`ClassifierWrapper`.
- Type hints on signatures, docstrings on public and abstract methods, no comments unless the logic is non-obvious.
- Docs: change the affected `docs/` page in the same commit. ADRs are immutable: a superseded ADR only gets its status line changed. `docs/architecture` and `docs/operations` describe what is implemented; remove an item from `docs/product/backlog.md` when it is implemented.
- `AGENTS.md` is untracked (the user's): edit it when the architecture list changes, never stage it. Never stage `.tmp`, `audit.md` or `audit-1a11b7f.md`.
- Commit straight on `master`, one commit per task, staging explicit paths only. Message style: `Feat: …`, `Fix: …`, `Refactor: …`, `Docs: …`, mentioning the design item, e.g. `(Kaggle B)`.
- Run tests with: `cmd //c "C:\Users\Manuel\miniconda3\condabin\conda.bat activate coginets && cd c:\Users\Manuel\Documents\PyCharmProjects\BoostUtils && python -m pytest <target> -q"`. Below, `RUN <target>` means this command.
- Scoped tests while working. The full suite (`RUN tests/`) runs at the end of each group and must pass before the next group starts.
- Defaults pinned by the spec: patience 100 rounds (XGBoost, LightGBM, CatBoost, HGB); TabNet keeps 20; round cap `max(2000, ceil(200 / learning_rate))` with library default rates XGBoost 0.3, LightGBM 0.1, HGB 0.1, CatBoost 0.03; Optuna median pruner with 10 startup trials; refit rounds × K/(K−1).

## Review Focus

1. **A test row with a category unseen by a fold** must predict, not raise. Ordinal codes become −1 and `ToCategory` gives missing. Pinned in Task 5 (`test_unseen_category_predicts`) and Task 13.
2. **A single row through the API** with a raw-row model or a rank-average ensemble must equal the batch prediction for that row. Pinned in Task 6 (`test_single_row_matches_batch`) and Task 16.
3. **Binary labels that are not 0/1** (e.g. 3 and 7) must come back as the original labels, and F1 treats the larger label as positive. Pinned in Task 2 (`test_f1_positive_label_is_largest`) and Task 5 (`test_binary_labels_follow_metric`).
4. **Loading a pickled final model or ensemble model** in a fresh process path must predict the same, and an ensemble model must not carry training rows. Pinned in Task 5 (`test_pickle_round_trip`) and Task 8 (`test_ensemble_model_carries_no_training_rows`).
5. **Calling the old way** (`model.predict(pipeline.transform(X))`) must raise a `ValueError` mentioning raw rows, not predict garbage. Pinned in Task 5 (`test_transformed_input_raises`).

---

## Group 1: early stopping, metrics, tuning

### Task 1: Early-stopping patience and round cap (Kaggle B)

**Files:**
- Modify: `src/models/model_wrapper.py`, `src/models/xgb_base.py`, `src/models/lgbm_base.py`, `src/models/catboost_base.py`, `src/models/hgb_base.py`, `src/models/tabnet_base.py`
- Test: `tests/models/test_round_cap.py` (new)
- Docs: `docs/architecture/model-wrappers.md`, `docs/architecture/training-and-tuning.md`, `docs/product/backlog.md`

**Interfaces:**
- Produces: `ModelWrapper.__init__(self, early_stopping_rounds: int = 100, max_rounds: int | None = None)`; `ModelWrapper.get_max_rounds(self, params: dict | None) -> int`; class attribute `ModelWrapper._default_learning_rate: float` (XGB 0.3, LGBM 0.1, CatBoost 0.03, HGB 0.1). TabNet keeps `early_stopping_rounds=20` and uses `max_rounds or 2000` epochs.

- [ ] **Step 1: Write the failing tests** in `tests/models/test_round_cap.py`:

```python
class TestRoundCap(unittest.TestCase):
    def test_default_patience_is_100(self):
        for wrapper in (XGBRegressorWrapper, LGBMRegressorWrapper, CatBoostRegressorWrapper, HGBRegressorWrapper):
            self.assertEqual(wrapper().early_stopping_rounds, 100)
        self.assertEqual(TabNetRegressorWrapper().early_stopping_rounds, 20)

    def test_cap_scales_with_learning_rate(self):
        w = XGBRegressorWrapper()
        self.assertEqual(w.get_max_rounds({'learning_rate': 0.03}), 6667)
        self.assertEqual(w.get_max_rounds({'learning_rate': 0.01}), 20000)
        self.assertEqual(w.get_max_rounds({}), 2000)            # 0.3 -> 667 -> floor 2000
        self.assertEqual(CatBoostRegressorWrapper().get_max_rounds(None), 6667)
        self.assertEqual(XGBRegressorWrapper(max_rounds=50).get_max_rounds({'learning_rate': 0.001}), 50)

    def test_early_stopping_respects_cap(self):
        # for each of XGB, LGBM, CatBoost, HGB regressors: max_rounds=5, early_stopping_rounds=1000,
        # train_until_optimal on make_regression(200) -> get_best_iteration() <= 5
```

- [ ] **Step 2: Run and see them fail.** `RUN tests/models/test_round_cap.py` → FAIL (`get_max_rounds` missing, patience 10).
- [ ] **Step 3: Implement.** Add `get_max_rounds` to `ModelWrapper`: `max_rounds` if set, otherwise `max(2000, ceil(200 / lr))`, with `lr = (params or {}).get('learning_rate', self._default_learning_rate)`. Replace the hard-coded `2000` in every `train_until_optimal` and HGB's `_MAX_ITERATIONS` with `self.get_max_rounds(params)`. Every subclass `__init__` forwards `max_rounds`.
- [ ] **Step 4: Run the wrapper tests.** `RUN tests/models/` → PASS (existing tests pass `early_stopping_rounds=1` explicitly).
- [ ] **Step 5: Update the docs.** Patience and cap in `model-wrappers.md` and `training-and-tuning.md`. Reword the backlog line "Early-stopping patience is a fixed round count" to say it is now 100 rounds, still independent of the rate.
- [ ] **Step 6: Commit.** `Feat: patience 100 rounds and a round cap that scales with the learning rate (Kaggle B)`

### Task 2: Metrics module and new metrics (Kaggle C)

**Files:**
- Create: `src/utils/metrics.py`
- Modify: `src/enums/accuracy_metric.py`, `src/enums/optimization_direction.py`, `src/trainers/trainer.py`, `src/ensembles/ensemble.py`, `src/ensembles/weighted_ensemble.py`, `src/models/hgb_base.py`, `src/models/xgb_base.py`, `src/models/lgbm_base.py`, `src/models/catboost_base.py`, `src/models/tabnet_regressor.py`, `src/models/tabnet_classifier.py`
- Test: `tests/test_metrics.py` (new); add cases to `eval_metric_cases` in `tests/models/test_xgb_*.py`, `test_lgbm_*.py`, `test_catboost_*.py`
- Docs: `docs/architecture/training-and-tuning.md` (metric table), `docs/architecture/model-wrappers.md` (early-stopping names table from the spec)

**Interfaces:**
- Produces:
  - `AccuracyMetric.LogLoss = "log_loss"`, `.RMSLE = "RMSLE"`, `.F1 = "F1"`, `.MAPE = "MAPE"`, `.R2 = "R2"`;
  - in `src/utils/metrics.py`: `REGRESSION_METRICS: frozenset` (MAE, MSE, RMSE, RMSLE, MAPE, R2) and `CLASSIFICATION_METRICS: frozenset` (AUC, Accuracy, QWK, LogLoss, F1);
  - `score(metric, y_true, y_pred) -> float`;
  - `needs_probabilities(metric) -> bool` (AUC, LogLoss);
  - `to_metric_output(values: np.ndarray, metric, objective: Objective, classes: np.ndarray | None) -> np.ndarray`. Regression and probability metrics return the values unchanged. Binary 1-D values become `classes[(values > 0.5).astype(int)]`; a multiclass matrix becomes `classes[argmax]`.
  - `get_metric_direction` covers the new metrics: LogLoss, RMSLE and MAPE minimize; R2 and F1 maximize.

- [ ] **Step 1: Write the failing tests** in `tests/test_metrics.py`:
  - `test_scores_match_sklearn`: each metric against its sklearn function on fixed arrays. RMSLE is `sqrt(mean_squared_log_error)`, binary F1 uses `pos_label` = largest label, multiclass F1 is macro.
  - `test_rmsle_clips_negative_predictions`: `score(RMSLE, [1, 2], [-5, 2]) == score(RMSLE, [1, 2], [0, 2])`.
  - `test_f1_positive_label_is_largest`: `score(F1, [3, 7, 7], [7, 7, 3]) == f1_score(..., pos_label=7)`.
  - `test_needs_probabilities`: True for AUC and LogLoss only.
  - `test_directions`: one assertion per new metric.
  - `test_to_metric_output`: labels {3, 7} with `[0.2, 0.9]` give `[3, 7]`; a multiclass matrix gives argmax labels; AUC returns the values unchanged.
  - `test_trainer_logloss_oof_are_probabilities`: `AccurateCrossTrainer(NumericPipeline, LGBMClassifierWrapper(early_stopping_rounds=3), metric=LogLoss, n_splits=3)`. The OOF `predictions` lie strictly between 0 and 1, and the score equals `log_loss(real, predictions)` averaged over folds.
  - `test_eval_metric_names`: `XGBRegressorWrapper._eval_metric_name(RMSLE, y) == 'rmsle'`; LightGBM RMSLE → `None`; CatBoost `MultiClass` for 3-class LogLoss and `TotalF1:average=Macro` for 3-class F1.
  - Wrapper `eval_metric_cases` additions:
    - XGB regressor: `(MAPE, 2, 'mape')`, `(R2, 2, 'rmse')`;
    - XGB classifier: `(LogLoss, 2, 'logloss')`, `(LogLoss, 3, 'mlogloss')`;
    - LGBM regressor: `(MAPE, 2, 'mape')`; LGBM classifier: `(LogLoss, 2, 'binary_logloss')`;
    - CatBoost regressor: `(R2, 2, 'R2')`; CatBoost classifier: `(LogLoss, 2, 'Logloss')`, `(F1, 2, 'F1')`.
    - `NumericPipeline` is the one in `tests/ensembles/test_ensemble_behaviour.py`: import it from there.
- [ ] **Step 2: Run and see them fail.** `RUN tests/test_metrics.py` → FAIL (import error).
- [ ] **Step 3: Implement `src/utils/metrics.py` and the enum and direction additions.** `Trainer` uses `REGRESSION_METRICS`/`CLASSIFICATION_METRICS` for validation, `score` in `calculate_accuracy`, and `needs_probabilities` in `get_predictions` and `_train_and_score`. `Ensemble._to_metric_output` and `WeightedEnsemble` delegate to `to_metric_output`. HGB's `_validation_curve` calls `score` (probabilities when `needs_probabilities`, binary reduced to the positive column as today). Extend each wrapper's `_eval_metric_name` per the spec table; CatBoost now uses `is_multiclass(y)`. TabNet: the classifier maps LogLoss → `["logloss"]`, the regressor maps R2 → `["rmse"]`.
- [ ] **Step 4: Run the tests.** `RUN tests/test_metrics.py tests/models/ tests/trainers/test_trainer_behaviour.py tests/ensembles/test_ensemble_behaviour.py` → PASS.
- [ ] **Step 5: Update the docs** (metric list, early-stopping names table) and commit. `Feat: LogLoss, RMSLE, F1, MAPE and R2 metrics in one metrics module (Kaggle C)`

### Task 3: Custom metrics (Kaggle C)

**Files:**
- Modify: `src/utils/metrics.py`, `src/enums/optimization_direction.py`, `src/models/eval_metric.py`, the five `_eval_metric_name` / `_get_eval_metric` owners, `src/models/hgb_base.py`, `src/trainers/trainer.py`
- Test: `tests/test_metrics.py`
- Docs: `docs/architecture/training-and-tuning.md`

**Interfaces:**
- Consumes: Task 2's `score`, `needs_probabilities`.
- Produces: `@dataclass(frozen=True, eq=False) class CustomMetric` in `src/utils/metrics.py` with fields `name: str`, `fn: Callable[[Any, Any], float]`, `direction: OptimizationDirection`, `objective: Objective`, `needs_probabilities: bool = False`, `eval_metrics: Mapping[str, str] | None = None`, and property `value -> str` (the name). `custom_eval_name(metric, library: str) -> str | None` in `src/models/eval_metric.py`, with library keys `'xgboost' | 'lightgbm' | 'catboost' | 'tabnet'`. `Metric = AccuracyMetric | CustomMetric` type alias in `metrics.py`.

- [ ] **Step 1: Write the failing tests:**
  - `test_custom_metric_scores_oof`: `CustomMetric('MedAE', median_absolute_error, MINIMIZE, REGRESSION)` with an XGB regressor trainer (3 folds); the returned score equals the mean of `median_absolute_error` per fold, computed from the OOF comparison.
  - `test_custom_metric_direction`: `get_metric_direction(custom) is MINIMIZE`, and `OptunaOptimizer(trainer, wrapper).direction` follows it.
  - `test_custom_metric_watched_by_early_stopping`: `eval_metrics={'xgboost': 'mae'}`; after `train_until_optimal` with `with_eval_metric(params, custom)`, the loss key is `'mae'`.
  - `test_custom_metric_objective_mismatch_raises`: a classification custom metric on a regressor trainer raises `ValueError`.
  - `test_hgb_watches_custom_metric`: an HGB regressor curve key equals `'MedAE'`.
- [ ] **Step 2: Run and see them fail.** `RUN tests/test_metrics.py` → FAIL.
- [ ] **Step 3: Implement.** `score` calls `metric.fn(y_true, y_pred)` for a `CustomMetric`, and `needs_probabilities` reads its field. `get_metric_direction` returns `metric.direction` when it has one. `Trainer` validates `metric.objective` for custom metrics. Each wrapper's `_eval_metric_name` returns `custom_eval_name(metric, '<library>')` first. HGB's `higher_is_better` comes from the direction.
- [ ] **Step 4: Run the tests.** `RUN tests/test_metrics.py tests/models/` → PASS.
- [ ] **Step 5: Update the docs** (custom metrics; `fn` must be a module-level function so trainers and models pickle) and commit. `Feat: user-defined metrics (Kaggle C)`

### Task 4: Tuning: pruning, trial count, timeout, starter trial, spaces (Kaggle J)

**Files:**
- Modify: `src/trainers/trainer.py` (abstract signature), `src/trainers/accurate_cross_trainer.py`, `src/trainers/cached_accurate_cross_trainer.py`, `src/trainers/simple_trainer.py`, `src/hyperparameter_optimizers/hp_optimizer.py`, `optuna_optimizer.py`, `hyperopt_bayesian_optimizer.py`, `src/models/xgb_base.py`, `src/models/lgbm_base.py`, `lgbm_regressor.py`, `lgbm_classifier.py`
- Test: `tests/hyperparameter_optimizers/test_optimizer_behaviour.py`
- Docs: `docs/architecture/training-and-tuning.md`, `docs/product/backlog.md` (drop the LightGBM log/linear line)

**Interfaces:**
- Produces:
  - `validate_model(..., on_fold: Callable[[int, float], None] | None = None)` on every trainer, called after each fold with `(fold_index, running_mean_score)`. The simple trainer calls it once with index 0.
  - `OptunaOptimizer(trainer, model_wrapper, direction=None, seed=0, distributed=False, n_trials=100, timeout=None, pruning=True)`; `HyperoptBayesianOptimizer(trainer, model_wrapper, direction=None, seed=0, n_trials=100, timeout=None)`. Both keep the attribute `trials` (= `n_trials`), which the tests set.
  - `HyperparameterOptimizer._starter_values(self) -> dict`: the starter params whose keys are in the Bayesian space and whose values lie inside its bounds (or among its choices), keyed by space key. Built on a hyperopt-node parser shared with Optuna's `__suggest`: `describe_node(node) -> tuple[str, str, Any]` (label, kind, bounds or choices), extracted from `optuna_optimizer.py` into `hp_optimizer.py`.
  - Pruning is disabled when `distributed=True`.
  - Spaces:
    - XGB Bayesian: `min_child_weight` quniform 1–20, `reg_lambda` loguniform 1e-3–10. XGB grid: a 5th step `{'recalibrate_iterations': False, 'reg_lambda': [0, 0.01, 0.1, 1, 5, 10]}`.
    - LightGBM: one Bayesian space in `LGBMBaseWrapper` for both classes, with today's regressor keys plus `min_child_weight` loguniform 1e-3–10 and `max_bin` quniform 63–511.

- [ ] **Step 1: Write the failing tests:**
  - `test_optuna_prunes_bad_trials`: a stub trainer (`metric=AccuracyMetric.MAE`, `validate_model(X, y, log_level, params, on_fold=None, **_)`). It calls `on_fold(i, v)` for i in 0..4 with `v = params['max_depth']` and returns `(v, 1, None)`. With `n_trials=30`, at least one trial is `TrialState.PRUNED`.
  - `test_optuna_first_trial_is_starter`: XGB regressor, `n_trials=1`. `study.trials[0].params` has `max_depth 5`, `min_child_weight 1`, `gamma 0`, `subsample 0.8`, `colsample_bytree 0.8`.
  - `test_hyperopt_first_trial_is_starter`: the same through `Trials` (`trials.trials[0]['misc']['vals']`).
  - `test_timeout_stops_tuning`: the stub sleeps 0.05 s per call; `n_trials=1000, timeout=0.5` gives fewer than 1000 trials.
  - `test_lgbm_spaces_are_log_scale`: classifier and regressor `reg_alpha`/`reg_lambda` nodes are `loguniform`.
  - `test_on_fold_reports_running_mean`: an `AccurateCrossTrainer` with 3 folds calls back with indices `[0, 1, 2]`, and the last value equals the returned score.
- [ ] **Step 2: Run and see them fail.** `RUN tests/hyperparameter_optimizers/test_optimizer_behaviour.py` → FAIL.
- [ ] **Step 3: Implement.**
  - Optuna: `optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=1)` when pruning. The objective passes `on_fold=lambda step, value: (trial.report(value, step), trial.should_prune() and raise TrialPruned)` (written as a small function). `study.enqueue_trial` with the starter values keyed by label. `optimize(n_trials=self.trials, timeout=self.timeout)`.
  - Hyperopt: `fmin(..., timeout=self.timeout, points_to_evaluate=[starter])`, with `hp.choice` values given as indexes.
- [ ] **Step 4: Run the tests.** `RUN tests/hyperparameter_optimizers/ tests/trainers/` → PASS.
- [ ] **Step 5: Update the docs and commit.** `Feat: Optuna pruning, trial count and timeout, starter trial first, wider spaces (Kaggle J)`
- [ ] **Step 6: Group check.** `RUN tests/` → all pass. Note the new duration for the docs' "~3 min" if it changed a lot (update AGENTS.md locally and `docs/operations/testing.md`).

---

## Group 2: raw-row models, runs, seeds, repeats, extra rows

### Task 5: Fold models and final models (Kaggle A)

**Files:**
- Create: `src/models/fitted_models.py`
- Modify: `src/trainers/trainer.py`, `accurate_cross_trainer.py`, `cached_accurate_cross_trainer.py`, `simple_trainer.py`
- Test: `tests/trainers/test_final_model.py` (new)
- Docs: `docs/architecture/training-and-tuning.md` (Results section), `docs/architecture/domain-model.md`

**Interfaces:**
- Consumes: Task 2's `to_metric_output`, `needs_probabilities`.
- Produces (all with class attribute `takes_raw_rows = True`):
  - `class FoldModel(ModelInferenceWrapper)`:
    - `__init__(self, pipeline: DTPipeline, models: list[ModelWrapper], input_columns: list[str], objective: Objective)`;
    - `transform(self, X: DataFrame) -> DataFrame`: raises `ValueError("... takes raw rows ...")` when input columns are missing;
    - `output(self, processed: DataFrame) -> np.ndarray`: mean of `predict` (regression) or `predict_proba` (classification);
    - `predict_values(self, X) -> np.ndarray` = `output(transform(X))`;
    - `predict(self, X)` = `predict_values`.
  - `class FoldAveragedModel(ModelInferenceWrapper)`:
    - `__init__(self, folds: list[FoldModel], objective: Objective, metric: Metric, classes: np.ndarray | None)`;
    - `predict_values(self, X) -> np.ndarray` (mean over folds);
    - `predict(self, X) -> np.ndarray` = `to_metric_output(...)`;
    - `predict_proba(self, X)` (classification only, else `NotImplementedError`).
  - `Trainer.validate_model(..., keep_models: bool = False)`, which fills `self.fold_models: list[FoldModel]` (deep copies) and remembers the data fingerprint and params it was kept for.
  - `Trainer.final_model(self, X: DataFrame, y: Series, params: dict | None = None, strategy: str = 'folds', scale_rounds: bool = True) -> FoldAveragedModel`:
    - `'folds'` reuses kept models when the fingerprint and params are equal (`==`), else validates with `keep_models=True, log_level=0`;
    - `'refit'` trains on all rows for the last mean round count, × K/(K−1) rounded up when `scale_rounds and self.cv is None` on a cross trainer (no scaling on the simple trainer);
    - any other value raises `ValueError`.
  - `Trainer.last_rounds: int` is set by every validation.

- [ ] **Step 1: Write the failing tests** in `tests/trainers/test_final_model.py` (use `NumericPipeline`/`make_data` from the ensemble behaviour tests, and an XGB regressor with `early_stopping_rounds=3`, `learning_rate 0.3`):
  - `test_fold_average_is_mean_of_fold_models`: `final_model(X, y)` predictions ≈ the mean of `fold.models[0].predict(fold.pipeline.transform(X))` over `trainer.fold_models`.
  - `test_final_model_reuses_kept_models`: after `validate_model(keep_models=True)`, `final_model` with the same params doesn't call `validate_model` again (`mock.patch.object(trainer, 'validate_model', wraps=...)`, call count 0).
  - `test_refit_scales_rounds`: 5 folds; `final_model(strategy='refit').folds[0].models[0].get_best_iteration() == ceil(trainer.last_rounds * 5 / 4)`; with `scale_rounds=False` it equals `last_rounds`.
  - `test_transformed_input_raises`: `final.predict(trainer.pipeline.transform(X))` raises `ValueError`, and the message contains "raw rows".
  - `test_unseen_category_predicts`: data with a string column through `HousingPricesCompetitionDTPipeline`-style ordinal encoding (or `GenericDTPipeline` once it exists; use a local `DTPipeline` with an `OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)` now); a test row with an unseen value gives a finite prediction.
  - `test_binary_labels_follow_metric`: LGBM classifier, labels {3, 7}. With Accuracy, predictions ⊂ {3, 7}; with AUC, values strictly between 0 and 1.
  - `test_multiclass_proba_shape`: 3 classes → `predict_proba` shape `(n, 3)`, and `predict` equals `classes[argmax]`.
  - `test_pickle_round_trip`: `pickle.loads(pickle.dumps(final)).predict(X)` equals `final.predict(X)`.
  - `test_final_model_isolated_from_trainer`: predictions don't change after another `trainer.validate_model` with other params.
- [ ] **Step 2: Run and see them fail.** `RUN tests/trainers/test_final_model.py` → FAIL.
- [ ] **Step 3: Implement** the two classes and the trainer changes. The fold loop deep-copies the fold's pipeline and wrapper into a `FoldModel` when `keep_models`. Classes are `np.unique(y)` for classification. `train_model` is unchanged.
- [ ] **Step 4: Run the tests.** `RUN tests/trainers/` → PASS.
- [ ] **Step 5: Update the docs and commit.** `Feat: trainers build fold-averaged or refitted final models that take raw rows (Kaggle A)`

### Task 6: Raw-row artifacts, API and the single-model script (Kaggle A)

**Files:**
- Modify: `src/utils/manifest.py`, `src/api.py`, `src/main.py`, `README.md`, Dockerfiles only if they name `pipeline.pkl` (check with Grep)
- Create: `docs/adr/0010-saved-models-take-raw-rows.md`
- Modify docs: `docs/adr/0005-ensembles-share-one-pipeline.md` (status line only: `Superseded by [0010](0010-saved-models-take-raw-rows.md)`), `docs/architecture/artifacts-and-storage.md`, `inference-and-security.md`, `overview.md`
- Test: `tests/test_api.py`

**Interfaces:**
- Consumes: Task 5's `FoldAveragedModel`, `Trainer.final_model`.
- Produces: `REQUIRED_ARTIFACT_FILES = ('model.pkl', 'preprocessor.pkl', 'data-model.json')`, `OPTIONAL_ARTIFACT_FILES = ('pipeline.pkl',)`, and `ARTIFACT_FILES` = both, kept for compatibility. `save_manifest()` hashes the required files plus any optional file present. `verify_manifest` requires the required files and checks every listed one. The API uses the legacy path when `not getattr(model, 'takes_raw_rows', False)`, and refuses to start if that path lacks `pipeline.pkl`.

- [ ] **Step 1: Write the failing tests** in `tests/test_api.py`, with a helper `_save_raw_bundle(X, y, target_dir)` that saves a `final_model` (AccurateCrossTrainer, 2 folds) and no `pipeline.pkl`:
  - `test_raw_model_predicts`: `/predict` equals `model.predict(raw rows)`.
  - `test_single_row_matches_batch`: posting row k alone equals element k of the 5-row batch.
  - `test_raw_bundle_has_no_pipeline_in_manifest`: `'pipeline.pkl' not in manifest['artifacts']`, and `verify_manifest` passes.
  - `test_legacy_bundle_without_pipeline_refused`: delete `pipeline.pkl` from a copied legacy bundle and save the manifest again; `create_app` raises.
  - Existing legacy tests stay unchanged and pass.
- [ ] **Step 2: Run and see them fail.** `RUN tests/test_api.py` → FAIL.
- [ ] **Step 3: Implement** the manifest and API changes. `main.py` saves `trainer.final_model(X, y, params=optimized_params)` and stops saving the pipeline. README usage: drop `pipeline.transform`.
- [ ] **Step 4: Run the tests.** `RUN tests/test_api.py tests/test_paths.py` → PASS.
- [ ] **Step 5: Write ADR 0010** (context: fold pipelines differ; decision; alternatives (b) and (c) from the spec; consequences: the breaking call and legacy loading). Update the docs and commit. `Feat: saved models take raw rows, the API keeps serving legacy bundles (Kaggle A, ADR 0010)`

### Task 7: Standalone combiners (Kaggle G, refactor)

**Files:**
- Create: `src/ensembles/combiners.py`
- Modify: `src/ensembles/ensemble.py`, `weighted_ensemble.py`, `stacked_ensemble.py`
- Test: `tests/ensembles/test_combiners.py` (new); adapt `tests/ensembles/test_ensemble_behaviour.py` only where it reaches into moved internals (`_objective`, `meta_learner`, `weights`)

**Interfaces:**
- Consumes: Task 2's `score`, `to_metric_output`.
- Produces:
  - `class Combiner(ABC)` with:
    - `fit(self, predictions: DataFrame, y: Series, metric: Metric, objective: Objective, classes: np.ndarray | None) -> 'Combiner'`;
    - `combine(self, predictions: DataFrame) -> np.ndarray`;
    - `fresh(self) -> 'Combiner'` (unfitted copy with the same settings);
    - `show(self) -> None`.
  - `WeightedCombiner(trials: int = 1000, distributed: bool = False, seed: int = 0)` with `weights_: Series`.
  - `StackingCombiner(max_iter: int | None = None)` with `meta_learner_`.
  - `cross_fitted_score(combiner: Combiner, predictions: DataFrame, y: Series, folds: list[Index], metric, objective, classes) -> float`.
  - `Ensemble(members, combiner: Combiner)`. `WeightedEnsemble(members, distributed=False)` and `StackedEnsemble(members)` keep their constructors and `trials`, `weights` / `meta_learner` and `show_weights()` as properties or methods forwarding to the combiner.

- [ ] **Step 1: Write the failing tests** in `tests/ensembles/test_combiners.py`:
  - `test_weighted_weights_sum_to_one`;
  - `test_fresh_is_unfitted_with_same_settings` (`trials` kept, no `weights_`);
  - `test_cross_fitted_score_matches_ensemble`: `cross_fitted_score` on an ensemble's OOF predictions and folds equals `ensemble.score`.
- [ ] **Step 2: Run and see them fail.** `RUN tests/ensembles/test_combiners.py` → FAIL.
- [ ] **Step 3: Move** the weight search and the meta-learner into the combiners. `Ensemble` holds `self.combiner`, `post_validation_callback` fits it, and `_cross_fitted_score` calls `cross_fitted_score`. Behaviour is unchanged.
- [ ] **Step 4: Run the tests.** `RUN tests/ensembles/` → PASS.
- [ ] **Step 5: Commit.** `Refactor: ensemble combiners are standalone objects (Kaggle G)`

### Task 8: Ensembles on raw rows, per-member pipelines, inference-only ensemble model (Kaggle A, G)

**Files:**
- Modify: `src/ensembles/ensemble.py`, `src/main_ensemble.py`, `src/models/fitted_models.py`
- Create: `docs/adr/0012-ensembles-are-members-plus-a-combiner.md`
- Docs: `docs/architecture/ensembles.md`, `artifacts-and-storage.md`, `docs/product/backlog.md` (remove "A saved ensemble contains the training data"; "Ensemble members with their own pipelines" is done)
- Test: `tests/ensembles/ensemble_base.py`, `tests/ensembles/test_ensemble_behaviour.py`

**Interfaces:**
- Consumes: Tasks 5 and 7.
- Produces:
  - `class EnsembleModel(ModelInferenceWrapper)` in `fitted_models.py`, with `takes_raw_rows = True`:
    - `__init__(self, members: list[FoldAveragedModel], names: list[str], combiner: Combiner, metric, objective, classes)`;
    - `predict_values(self, X) -> np.ndarray`, `predict(self, X)`, `predict_proba(self, X)`.
    - Fold pipelines whose pickle digests are equal share one `transform` per call; digests are computed in `__init__`.
  - `Ensemble.train(self, X, y, strategy: str = 'folds') -> EnsembleModel`, stored as `self.model`. `Ensemble.predict`/`predict_proba` delegate to it (`RuntimeError` if not trained).
  - The shared-pipeline check is removed; the same-objective and same-folds checks stay.

- [ ] **Step 1: Update and add the tests:**
  - `ensemble_base._fit_and_predict` and the behaviour tests call `predict(X)` on raw rows.
  - New in the behaviour tests:
    - `test_members_with_different_pipelines`: one `NumericPipeline` and one scaling pipeline; train, then predict shape `(n,)`.
    - `test_train_folds_does_not_retrain`: patch each member trainer's `train_model`; after validation, `train(X, y)` calls it 0 times. With `strategy='refit'` it calls it once per member.
    - `test_ensemble_model_carries_no_training_rows`: `CachedAccurateCrossTrainer` members, and X has a string column `note` with value `'SENTINEL-1234'` dropped by `NumericPipeline`. `b'SENTINEL-1234'` is in `pickle.dumps(ensemble)` but not in `pickle.dumps(ensemble.train(X, y))`.
    - `test_ensemble_model_pickle_round_trip`.
- [ ] **Step 2: Run and see them fail.** `RUN tests/ensembles/` → FAIL.
- [ ] **Step 3: Implement.** Members are validated with `keep_models=True`. `train` builds `member_trainer.final_model(X, y, params=member['params'], strategy=strategy)` per member, then the `EnsembleModel`. `main_ensemble.py` saves the returned model and no longer saves the pipeline.
- [ ] **Step 4: Run the tests.** `RUN tests/ensembles/ tests/test_api.py` → PASS.
- [ ] **Step 5: Write ADR 0012, update the docs and commit.** `Feat: ensembles predict raw rows, allow per-member pipelines and save an inference-only model (Kaggle A, G, ADR 0012)`

### Task 9: Runs, experiments, submissions and blending (Kaggle G)

**Files:**
- Create: `src/utils/runs.py`
- Modify: `src/trainers/accurate_cross_trainer.py`, `simple_trainer.py` (a `fold` column in the prediction comparison)
- Test: `tests/test_runs.py` (new)
- Docs: `docs/architecture/artifacts-and-storage.md` (runs folder), `docs/architecture/ensembles.md` (blending runs)

**Interfaces:**
- Consumes: Tasks 5, 7 and 8.
- Produces:
  - Prediction comparisons gain an integer `fold` column (0..K−1; the simple trainer uses 0).
  - `@dataclass class Run` with `name: str`, `oof: Series`, `folds: Series`, `test: Series | None`, `score: float`, `metric: str`, `params: dict`.
  - `save_run(run: Run, runs_dir: Path | None = None) -> Path` writes `oof.csv` (index, `prediction`, `fold`), `test.csv` and `run.json` (params via `json.dumps(default=repr)`, plus a timestamp and versions).
  - `load_runs(names: list[str], runs_dir: Path | None = None) -> RunSet`, where `@dataclass class RunSet` has `oof: DataFrame`, `test: DataFrame | None`, `folds: Series`, `scores: Series`. It raises `ValueError` when indexes or folds differ.
  - `run_experiment(name, trainer, X, y, X_test=None, params=None, strategy='folds') -> tuple[FoldAveragedModel, Run]`. The OOF is the probability column for binary classification and the predictions for regression; multiclass raises `NotImplementedError`.
  - `make_submission(predictions, ids: Series, target_column: str, path: str | Path = 'submission.csv') -> DataFrame`.
  - `blend_runs(run_set, y, combiner, metric, objective, classes=None) -> tuple[np.ndarray | None, float]`.
  - The default runs directory is `get_target_dir() / 'runs'`.

- [ ] **Step 1: Write the failing tests:**
  - `test_save_load_round_trip`: OOF, folds and score equal; a param holding a class survives as its repr.
  - `test_run_experiment_saves_test_predictions`: `test.csv` equals `model.predict(X_test)`.
  - `test_load_runs_mismatch_raises`.
  - `test_blend_runs_score_is_cross_fitted`: equals `cross_fitted_score` on the same OOF and folds.
  - `test_make_submission_columns`: columns `[ids.name, target_column]`, row order kept, file written.
  - `test_comparison_has_fold_column`: values `{0, 1, 2}` for 3 folds.
- [ ] **Step 2: Run and see them fail.** `RUN tests/test_runs.py` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the tests.** `RUN tests/test_runs.py tests/trainers/ tests/ensembles/` → PASS.
- [ ] **Step 5: Update the docs and commit.** `Feat: saved runs, experiments, submissions and blending of runs (Kaggle G)`

### Task 10: Seed averaging (Kaggle F)

**Files:**
- Modify: `src/models/model_wrapper.py` and each base wrapper (seed names), `src/trainers/trainer.py`, all three trainers
- Test: `tests/trainers/test_seeds_repeats_extra.py` (new)
- Docs: `docs/architecture/training-and-tuning.md`

**Interfaces:**
- Consumes: Task 5's `FoldModel` (one model per seed).
- Produces:
  - `ModelWrapper.with_seed(self, params: dict | None, seed: int) -> dict`: sets `self._seed_name` and removes `self._seed_aliases`. Seed names: XGB/LGBM/HGB `random_state` (alias `seed`), CatBoost `random_seed` (alias `random_state`), TabNet `seed`.
  - Trainer constructors take `seeds: list[int] | None = None`.
  - The fold score is computed on the seed average (probabilities averaged, then labels via `to_metric_output`). The fold's round count is the seed mean.
  - `None` behaves exactly as today.

- [ ] **Step 1: Write the failing tests:**
  - `test_seeds_average_predictions`: XGB with `subsample 0.5`. The OOF with `seeds=[0, 1]` ≈ the mean of the OOF with `[0]` and with `[1]` (same folds).
  - `test_fold_model_has_one_model_per_seed`.
  - `test_with_seed_uses_library_name`: CatBoost `{'random_state': 1}` → `{'random_seed': 5}`.
  - `test_label_metric_averages_probabilities`: Accuracy with `seeds=[0, 1]`; the OOF labels equal the thresholded mean probabilities.
- [ ] **Step 2: Run and see them fail.** `RUN tests/trainers/test_seeds_repeats_extra.py` → FAIL.
- [ ] **Step 3: Implement** in `_train_and_score`: loop over seeds, collect the values, average, score.
- [ ] **Step 4: Run the tests.** `RUN tests/trainers/ tests/models/` → PASS.
- [ ] **Step 5: Update the docs (tune with a single-seed trainer) and commit.** `Feat: trainers average models over seeds (Kaggle F)`

### Task 11: Repeated folds and shuffled group K-fold (Kaggle F)

**Files:**
- Modify: `src/utils/split_utils.py`, `src/trainers/trainer.py`, `accurate_cross_trainer.py`, `cached_accurate_cross_trainer.py`, `src/ensembles/ensemble.py`
- Test: `tests/trainers/test_seeds_repeats_extra.py`, `tests/test_utils.py`
- Docs: `docs/architecture/training-and-tuning.md`, `ensembles.md`, `docs/product/backlog.md` (drop "group K-fold doesn't shuffle")

**Interfaces:**
- Produces:
  - `class ShuffledGroupKFold` in `split_utils.py`, with `__init__(self, n_splits: int = 5, random_state: int = 0)`, `split(self, X, y=None, groups=None)` and `get_n_splits(...)`. Groups are shuffled, then each one is assigned to the fold with the fewest rows. It becomes the default splitter for grouped regression.
  - Trainer constructors take `n_repeats: int = 1`; `n_repeats > 1` with `cv` raises `ValueError`.
  - Repeat r uses fold seed `seed + r`, and fold ids are `r * K + k`.
  - The OOF comparison is averaged per row: values or probabilities averaged, labels recomputed, `fold` = the first repeat's fold id.
  - The score and rounds are the means over all K×R folds.
  - `Trainer.last_fold_scores: list[float]`.
  - Ensemble folds rule: identical fold sets across members, and every row validated the same number of times (≥ 1).

- [ ] **Step 1: Write the failing tests:**
  - `test_shuffled_group_kfold`: no group on both sides; seeds 0 and 1 give different folds; fold sizes differ by at most the largest group size.
  - `test_grouped_regression_seed_changes_folds`.
  - `test_repeats_average_oof`: `n_repeats=2`; the OOF index is unique and equals y's; `len(trainer.last_fold_scores) == 2 * K`; the score equals their mean.
  - `test_repeats_with_cv_raise`.
  - `test_final_model_has_all_repeat_folds`: `2 * K` fold models.
  - `test_ensemble_accepts_repeated_members`: two members with `n_repeats=2` validate and train.
- [ ] **Step 2: Run and see them fail.** `RUN tests/trainers/test_seeds_repeats_extra.py tests/test_utils.py` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the tests.** `RUN tests/trainers/ tests/ensembles/ tests/test_utils.py` → PASS.
- [ ] **Step 5: Update the docs and commit.** `Feat: repeated folds averaged per row, shuffled group K-fold for grouped regression (Kaggle F)`

### Task 12: Extra training-only rows (Kaggle F)

**Files:**
- Modify: `src/trainers/trainer.py`, all three trainers
- Test: `tests/trainers/test_seeds_repeats_extra.py`
- Docs: `docs/architecture/training-and-tuning.md`

**Interfaces:**
- Produces: trainer constructors take `extra_train: tuple[DataFrame, Series] | None = None`. The rows are appended to every fold's training part and to a `'refit'` final model, never validated, and ignored by grouping and stratification. Columns differing from X raise `ValueError` at the first use.

- [ ] **Step 1: Write the failing tests:**
  - `test_extra_rows_train_but_never_validate`: spy on the pipeline's `fit_transform`; each fold fits on `len(train_fold) + len(extra)` rows, and the OOF index equals y's index.
  - `test_extra_rows_in_refit`: the refit fits on `len(X) + len(extra)` rows.
  - `test_extra_columns_mismatch_raises`.
- [ ] **Step 2: Run and see them fail.** `RUN tests/trainers/test_seeds_repeats_extra.py` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the tests.** `RUN tests/trainers/` → PASS.
- [ ] **Step 5: Update the docs and commit.** `Feat: extra training-only rows (Kaggle F)`
- [ ] **Step 6: Group check.** `RUN tests/` → all pass.

---

## Group 3: thresholds, categoricals, encoders

### Task 13: Decision thresholds (Kaggle D)

**Files:**
- Create: `src/postprocessing/__init__.py`, `src/postprocessing/thresholds.py`
- Test: `tests/test_thresholds.py` (new)
- Docs: new section in `docs/architecture/training-and-tuning.md`; `docs/architecture/overview.md` components; AGENTS.md architecture list (local only)

**Interfaces:**
- Consumes: `score`, `FoldAveragedModel.predict_values`, `EnsembleModel.predict_values`, the comparison `fold` column (Task 9).
- Produces:
  - `OrdinalThresholds(metric=AccuracyMetric.QWK, initial_cutpoints: list[float] | None = None)` with `fit(scores, y) -> self`, `apply(scores) -> np.ndarray` and attributes `classes_` and `cutpoints_` (sorted, `len(classes_) - 1` values). A 2-D score is reduced to its expected class index.
  - `BinaryThreshold(metric=AccuracyMetric.F1)` with `fit(probabilities, y) -> self`, `apply(probabilities)` and attributes `threshold_` and `classes_`.
  - `fit_thresholds(thresholds, oof, y: Series, folds: Series) -> tuple[thresholds, float]`: returns thresholds fitted on all rows and the cross-fitted score.
  - `ThresholdedModel(model, thresholds)`, with `takes_raw_rows = True` and `predict(X) = thresholds.apply(model.predict_values(X))`.
- Algorithm: the initial cutpoints are the score quantiles at the cumulative class shares of y. `scipy.optimize.minimize(method='Nelder-Mead')` minimizes `-score(metric, y, apply(scores))`; the result is sorted. `BinaryThreshold` scans the 1st–99th percentiles of the probabilities.

- [ ] **Step 1: Write the failing tests:**
  - `test_ordinal_beats_rounding`: scores `1.3 * label + 0.4 + noise`; the fitted QWK is greater than the QWK of `round(scores)` clipped to the classes.
  - `test_cutpoints_sorted_and_counted`.
  - `test_scale_invariant`: scores ×100 give the same labels.
  - `test_probability_matrix_input`.
  - `test_binary_threshold_imbalanced`: 10% positives; `threshold_` is below 0.5 and F1 is ≥ F1 at 0.5.
  - `test_cross_fitted_not_above_in_sample`.
  - `test_class_missing_from_a_fold` runs without error.
  - `test_thresholded_model_labels`: a regressor `FoldAveragedModel` gives labels ⊂ the classes.
- [ ] **Step 2: Run and see them fail.** `RUN tests/test_thresholds.py` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the tests.** `RUN tests/test_thresholds.py` → PASS.
- [ ] **Step 5: Update the docs (including a QWK-from-regression example mirroring the Problematic-Internet-Use notebook) and commit.** `Feat: decision thresholds fitted on OOF predictions with a cross-fitted score (Kaggle D)`

### Task 14: Native categoricals and the generic pipeline (Kaggle E)

**Files:**
- Create: `src/pipelines/transformers.py`, `src/pipelines/generic_dt_pipeline.py`, `docs/adr/0011-native-categoricals-follow-pipeline-dtype.md`
- Modify: `src/models/xgb_base.py`, `catboost_base.py`, `tabnet_base.py`, `src/pipelines/housing_prices_competition_dt_pipeline.py`
- Test: `tests/test_native_categoricals.py` (new)
- Docs: `docs/architecture/data-processing.md`, `model-wrappers.md`

**Interfaces:**
- Produces:
  - `ToCategory(TransformerMixin, BaseEstimator)`: fit records each column's categories; transform returns pandas category columns with those categories (unseen values become missing); `get_feature_names_out` is one-to-one.
  - `GenericDTPipeline(X, categorical: str = 'ordinal', scale: bool = False, impute: bool = True)` with `categorical` one of `'ordinal' | 'onehot' | 'native'`:
    - numbers: median imputer (if `impute`), then `StandardScaler` (if `scale`);
    - categories: a constant `'missing'` imputer, then `OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)`, `OneHotEncoder(handle_unknown='ignore', sparse_output=False)` or `ToCategory`.
  - `HousingPricesCompetitionDTPipeline(X, native_categorical: bool = False)`.
  - Wrappers:
    - XGB always builds with `enable_categorical=True`;
    - CatBoost computes `cat_features` from the category columns at fit, and casts them to `str` with missing values as `'nan'` in fit, early stopping and predict;
    - TabNet raises `ValueError` naming the category columns;
    - LightGBM and HGB need no change (the tests prove it).

- [ ] **Step 1: Write the failing tests:**
  - `test_to_category_unseen_is_missing`.
  - `test_native_pipeline_keeps_category_dtype` (pandas output of the `ColumnTransformer`).
  - `test_native_categorical_wrappers`: for each of the XGB, LGBM, CatBoost and HGB regressors, `AccurateCrossTrainer(GenericDTPipeline(X, 'native'), …)` validates, and `final_model` predicts finite values for a test frame with an unseen category.
  - `test_tabnet_rejects_category_columns`.
  - `test_onehot_pipeline_columns`: no object columns, and one column per category seen.
- [ ] **Step 2: Run and see them fail.** `RUN tests/test_native_categoricals.py` → FAIL.
- [ ] **Step 3: Implement.** Document that `DefaultGridOptimizer` can't pass category columns to CatBoost.
- [ ] **Step 4: Run the tests.** `RUN tests/test_native_categoricals.py tests/models/ tests/test_housing_pipeline.py` → PASS.
- [ ] **Step 5: Write ADR 0011, update the docs and commit.** `Feat: native categorical columns and a generic pipeline (Kaggle E, ADR 0011)`

### Task 15: Fold-safe encoders (Kaggle E)

**Files:**
- Create: `src/pipelines/encoders.py`
- Test: `tests/test_encoders.py` (new)
- Docs: `docs/architecture/data-processing.md` (encoders, plus a `TargetEncoder` example)

**Interfaces:**
- Produces:
  - `CountEncoder(columns: list[str] | None = None)` and `FrequencyEncoder(columns: list[str] | None = None)`: output only `<col>_count` / `<col>_frequency`, with unseen values as 0.
  - `GroupAggregates(group_columns: list[str], value_columns: list[str], stats: tuple[str, ...] = ('mean', 'std'), zscore: bool = True)`: outputs only `<value>_<stat>_by_<g1>_<g2>…` and `<value>_zscore_by_…`, from statistics of the fitting rows. Unseen groups get missing statistics, and a zero or undefined std gives a missing z-score.
  - All are sklearn transformers with `get_feature_names_out`, meant for a `ColumnTransformer` or `FeatureUnion` branch.

- [ ] **Step 1: Write the failing tests:**
  - `test_count_encoder_unseen_zero`.
  - `test_frequency_sums_to_one_on_fit_data`.
  - `test_group_aggregates_use_fit_rows_only`: transform on new rows uses the fit means.
  - `test_zscore_formula`.
  - `test_target_encoder_fits_per_fold`: sklearn `TargetEncoder` inside a `DTPipeline` through an `AccurateCrossTrainer` validates. A spy shows that each fold's `fit_transform` received that fold's `y`.
- [ ] **Step 2: Run and see them fail.** `RUN tests/test_encoders.py` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the tests.** `RUN tests/test_encoders.py` → PASS.
- [ ] **Step 5: Update the docs and commit.** `Feat: count, frequency and group-aggregate encoders fitted per fold (Kaggle E)`
- [ ] **Step 6: Group check.** `RUN tests/` → all pass.

---

## Group 4: model types, combiners, adversarial validation

### Task 16: Scikit-learn model wrappers (Kaggle H)

**Files:**
- Create:
  - `src/models/sklearn_base.py` (`SklearnBaseWrapper`, `IterativeSklearnBaseWrapper`; no Regressor/ClassifierWrapper names);
  - wrapper modules `linear_regressor.py`, `linear_classifier.py`, `knn_regressor.py`, `knn_classifier.py`, `extra_trees_regressor.py`, `extra_trees_classifier.py`, `random_forest_regressor.py`, `random_forest_classifier.py`, `mlp_regressor.py`, `mlp_classifier.py`;
  - one test file per wrapper in `tests/models/` (`contract_v2 = True`).
- Docs: `docs/architecture/model-wrappers.md`, `docs/operations/testing.md` (new model count), AGENTS.md list (local)

**Interfaces:**
- Produces:
  - Classes: `LinearRegressorWrapper` (Ridge), `LinearClassifierWrapper` (LogisticRegression), `KNNRegressorWrapper`/`KNNClassifierWrapper`, `ExtraTreesRegressorWrapper`/`ExtraTreesClassifierWrapper`, `RandomForestRegressorWrapper`/`RandomForestClassifierWrapper`, `MLPRegressorWrapper`/`MLPClassifierWrapper`.
  - Linear, kNN and MLP estimators are `make_pipeline(StandardScaler(), estimator)`.
  - Framework-injected keys the estimator doesn't accept (`learning_rate`, `random_state`, the private eval key) are dropped before construction. MLP maps `learning_rate` → `learning_rate_init` and builds `hidden_layer_sizes` from `hidden_units` and `n_layers`.
  - Rounds:
    - forests grow in warm-started stages of 25 trees up to `max_rounds or 1000`, with patience counted in trees;
    - MLP counts epochs via `partial_fit`, with patience `early_stopping_rounds` (default 20), up to `max_rounds or 500`, restoring the best epoch;
    - linear and kNN fit once and report 1 after early stopping, or the given count after `fit`.
  - `get_loss` returns the validation curve (one point for linear and kNN).
  - Feature importance: forests use `feature_importances_`, linear models the mean `abs(coef_)`, kNN and MLP permutation importance on the last validation or training rows (kept out of pickles, as HGB does).
  - Spaces (grids with `recalibrate_iterations`):
    - Ridge `alpha` loguniform 1e-3–100; Logistic `C` loguniform 1e-3–100;
    - kNN `n_neighbors` quniform 3–50 and `weights` choice uniform/distance;
    - forests `max_depth` quniform 4–20, `min_samples_leaf` quniform 1–20, `max_features` uniform 0.3–1.0;
    - MLP `hidden_units` quniform 32–256 step 32, `n_layers` quniform 1–3, `alpha` loguniform 1e-5–1e-1.

- [ ] **Step 1: Write the test files.** Each configures `ModelWrapperBase` like `test_xgb_regressor.py`. kNN classes override `test_user_seed_survives` with `self.skipTest("kNN has no seed")`; the scaled wrappers override `_seed_of` to read the last pipeline step. Extra tests:
  - `test_linear_scales_inputs_internally` (in `test_linear_regressor.py`): predictions with one feature ×1e6 equal those without the factor.
  - `test_forest_rounds_are_tree_stages` (in `test_random_forest_regressor.py`): `get_best_iteration() % 25 == 0`.
- [ ] **Step 2: Run and see them fail.** `RUN tests/models/` → FAIL (modules missing).
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the tests.** `RUN tests/models/ tests/trainers/ tests/hyperparameter_optimizers/ tests/ensembles/` → PASS (the auto-generated matrices now include the new wrappers). If the suite time grows by more than a minute, cut data or rounds in the generated tests, not coverage.
- [ ] **Step 5: Update the docs and commit.** `Feat: linear, kNN, extra trees, random forest and MLP wrappers (Kaggle H)`

### Task 17: Hill-climbing and rank-average combiners (Kaggle H)

**Files:**
- Modify: `src/ensembles/combiners.py`
- Test: `tests/ensembles/test_combiners.py`
- Docs: `docs/architecture/ensembles.md`

**Interfaces:**
- Consumes: Task 7's `Combiner`.
- Produces:
  - `HillClimbingCombiner(max_iterations: int = 100)` with `weights_: Series`. It starts from the best single member, adds the member (with replacement) whose inclusion improves the metric most, stops when nothing improves, and sets `weights_` = counts / total.
  - `RankAverageCombiner(weights: list[float] | None = None)` with `reference_: dict[str, np.ndarray]` (the sorted OOF predictions per member). `combine` maps each value to `searchsorted(reference, value, 'right') / len(reference)` and takes the weighted average. `fit` raises `ValueError` unless the metric is AUC or a regression metric.

- [ ] **Step 1: Write the failing tests:**
  - `test_hill_climbing_weights`: non-negative, summing to 1; a pure-noise member gets weight 0; the score is ≥ the best single member on the OOF.
  - `test_rank_average_single_row_matches_batch`.
  - `test_rank_average_rejects_label_metric`.
  - `test_ensemble_with_hill_climbing_trains_and_predicts`.
- [ ] **Step 2: Run and see them fail.** `RUN tests/ensembles/test_combiners.py` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the tests.** `RUN tests/ensembles/` → PASS.
- [ ] **Step 5: Update the docs and commit.** `Feat: hill-climbing and rank-average combiners (Kaggle H)`

### Task 18: Adversarial validation (Kaggle I)

**Files:**
- Create: `src/utils/adversarial_validation.py`
- Test: `tests/test_adversarial_validation.py` (new)
- Docs: `docs/architecture/data-processing.md` (or `training-and-tuning.md` Splits section), `docs/product/context.md` scope if needed

**Interfaces:**
- Consumes: `GenericDTPipeline` (Task 14), `LGBMClassifierWrapper`, `AccurateCrossTrainer` with `keep_models` (Task 5).
- Produces: `adversarial_validation(X, X_test, pipeline=None, model=None, n_splits=5, seed=0) -> AdversarialResult`, where `@dataclass class AdversarialResult` has `auc: float`, `feature_importance: DataFrame` (feature importances averaged over the fold models), and `test_likeness: Series` (OOF probability of looking like test, indexed like X). The combined frame gets a fresh `RangeIndex`, so overlapping labels in X and X_test work.

- [ ] **Step 1: Write the failing tests:**
  - `test_same_distribution_auc_near_half`: AUC between 0.35 and 0.65.
  - `test_shifted_feature_detected`: AUC > 0.9, and the shifted feature ranks first.
  - `test_test_likeness_indexed_like_X`.
  - `test_overlapping_index_labels`.
- [ ] **Step 2: Run and see them fail.** `RUN tests/test_adversarial_validation.py` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the tests.** `RUN tests/test_adversarial_validation.py` → PASS.
- [ ] **Step 5: Update the docs and commit.** `Feat: adversarial validation (Kaggle I)`
- [ ] **Step 6: Final check.** `RUN tests/` → all pass. Re-read `docs/README.md`, `docs/product/backlog.md` and the root README for stale statements (shared pipeline, transformed input, `pipeline.pkl`, patience 10), fix them, and commit them as `Docs: …` if anything is left over.
