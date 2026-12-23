import copy
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
from pandas import DataFrame, Series

from src.enums.accuracy_metric import AccuracyMetric
from src.models.model_wrapper import ModelWrapper
from src.pipelines.dt_pipeline import DTPipeline
from src.trainers.trainer import Trainer


class AccurateCrossTrainer(Trainer):

    def __init__(self, pipeline: DTPipeline, model_wrapper: ModelWrapper, metric: AccuracyMetric | None = None,
                 grouping_columns: list[str] | None = None, n_splits: int = 5, cv: Any = None, seed: int = 0,
                 seeds: list[int] | None = None, n_repeats: int = 1,
                 extra_train: tuple[DataFrame, Series] | None = None):
        super().__init__(pipeline, model_wrapper, metric=metric, grouping_columns=grouping_columns, n_splits=n_splits,
                         cv=cv, seed=seed, seeds=seeds, n_repeats=n_repeats, extra_train=extra_train)

    def _get_splits(self, X: DataFrame, y: Series) -> Iterable[tuple[DataFrame, DataFrame, Series, Series]]:
        """
        Yields (train_X, val_X, train_y, val_y) for each fold, repeat after repeat.
        """
        groups = self.get_groups(X)
        for repeat in range(self.n_repeats):
            for train_index, val_index in self.get_kfold_type(self.seed + repeat).split(X, y, groups):
                yield X.iloc[train_index], X.iloc[val_index], y.iloc[train_index], y.iloc[val_index]

    def validate_model(self, X: DataFrame, y: Series, log_level=2, iterations=None, params=None,
                       output_prediction_comparison=False,
                       on_fold: Callable[[int, float], None] | None = None,
                       keep_models: bool = False) -> tuple[float, int, DataFrame]:
        """
        Trains one model per fold (those of cv, or n_splits, 5 by default) by cross-validation.
        Data is split into folds, each model is trained on all folds but one and validated on the remaining one.
        The validation fold is always different, so with the default folds we are basically training and validating
        over the entire dataset. A custom cv may leave rows that are never validated.
        Accuracy score and optimal iterations of each model are then meaned to get overall values.
        If no rounds are provided, the models are trained using early stopping and will return the optimal number of
        boosting rounds alongside the Accuracy.

        Every fold fits its own copy of the pipeline, except the last one, which fits the trainer's pipeline itself.
        After the call, the pipeline and the model are therefore both the ones of the last fold (not fitted on all
        the data): use final_model for the final model.

        :param keep_models: keep a copy of every fold's fitted pipeline and model in fold_models, for final_model.
        :param output_prediction_comparison: whether to output a dataframe containing predictions and actual values.
        :param X:
        :param y:
        :param iterations:
        :param log_level:
        :param params:
        :return:
        """
        if self.n_repeats > 1 and not y.index.is_unique:
            raise ValueError("The index of y must be unique to average the repeats' predictions per row")
        self.evals = []
        oof_comparisons_dataframes = []
        cv_scores = []
        best_rounds = []
        fold_models = []

        original_pipeline = self.pipeline

        try:
            splits = iter(self._get_splits(X, y))
            split = next(splits, None)
            while split is not None:
                # looking ahead finds the last fold whatever the splitter
                next_split = next(splits, None)
                # a fresh copy per fold prevents data leakage across folds
                self.pipeline = original_pipeline if next_split is None else copy.deepcopy(original_pipeline)

                best_iteration, accuracy, prediction_comparison = self._train_and_score(
                    *split, iterations=iterations, params=params,
                    output_prediction_comparison=output_prediction_comparison)

                if prediction_comparison is not None:
                    prediction_comparison['fold'] = len(cv_scores)
                    oof_comparisons_dataframes.append(prediction_comparison)
                if keep_models:
                    # the per-fold copies are not reused, only the trainer's own pipeline must be copied
                    fold_models.append(self._fold_model(
                        X.columns, None if self.pipeline is original_pipeline else self.pipeline))

                best_rounds.append(best_iteration)
                cv_scores.append(accuracy)
                if on_fold is not None:
                    on_fold(len(cv_scores) - 1, float(np.mean(cv_scores)))
                split = next_split
        finally:
            self.pipeline = original_pipeline

        results = self._aggregate_cv_results(cv_scores, best_rounds, oof_comparisons_dataframes, log_level)
        self._record_validation(X, y, params, results[1], fold_models if keep_models else None)
        return results

    def _refit_round_scale(self) -> float:
        """
        With the default K folds, each fold trained on (K-1)/K of the rows: a refit on all of them gets K/(K-1) times
        the rounds. A custom splitter's training share is unknown, so it gets none.
        """
        if self.cv is not None or not self.n_splits or self.n_splits < 2:
            return 1.0
        return self.n_splits / (self.n_splits - 1)
