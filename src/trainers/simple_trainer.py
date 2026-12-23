from collections.abc import Callable
from typing import Any

from pandas import DataFrame, Series
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from src.enums.accuracy_metric import AccuracyMetric
from src.enums.objective import Objective
from src.models.model_wrapper import ModelWrapper
from src.pipelines.dt_pipeline import DTPipeline
from src.trainers.trainer import Trainer
from src.utils.logger import log


class SimpleTrainer(Trainer):

    def __init__(self, pipeline: DTPipeline, model_wrapper: ModelWrapper, metric: AccuracyMetric | None = None,
                 grouping_columns: list[str] | None = None, n_splits: int = 5, cv: Any = None, seed: int = 0,
                 seeds: list[int] | None = None, extra_train: tuple[DataFrame, Series] | None = None):
        super().__init__(pipeline, model_wrapper, metric=metric, grouping_columns=grouping_columns, n_splits=n_splits,
                         cv=cv, seed=seed, seeds=seeds, extra_train=extra_train)

    def _split(self, X: DataFrame, y: Series) -> tuple[DataFrame, DataFrame, Series, Series]:
        """
        With cv, the holdout is its first split. Otherwise holds out about 25% of the data: whole groups when
        there are grouping columns, rows (stratified by class for classification) when there are none.
        """
        groups = self.get_groups(X)
        if self.cv is not None or groups is not None:
            splitter = self.cv if self.cv is not None \
                else GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=self.seed)
            train_index, val_index = next(iter(splitter.split(X, y, groups)))
            return X.iloc[train_index], X.iloc[val_index], y.iloc[train_index], y.iloc[val_index]

        stratify = y if self.model_wrapper.get_objective() == Objective.CLASSIFICATION else None
        return train_test_split(X, y, random_state=self.seed, stratify=stratify)

    def validate_model(self, X: DataFrame, y: Series, log_level=1, iterations=None, params=None,
                       output_prediction_comparison=False,
                       on_fold: Callable[[int, float], None] | None = None,
                       keep_models: bool = False) -> tuple[float, int, DataFrame]:
        """
        Trains a Model on the provided training data by splitting it into training and validation sets.
        When no iterations are provided, uses early stopping and returns the optimal number of iterations
        alongside the accuracy.
        :param output_prediction_comparison: whether to output a dataframe containing predictions and actual values.
        :param iterations: number of training iterations. If None, uses early stopping.
        :param log_level:
        :param X:
        :param y:
        :param params:
        :return:
        """
        self.evals = []
        best_iteration, accuracy, prediction_comparison = self._train_and_score(
            *self._split(X, y), iterations=iterations, params=params,
            output_prediction_comparison=output_prediction_comparison)
        if prediction_comparison is not None:
            prediction_comparison['fold'] = 0
        self.last_fold_scores = [float(accuracy)]
        if on_fold is not None:
            on_fold(0, accuracy)
        self._record_validation(X, y, params, best_iteration,
                                [self._fold_model(X.columns)] if keep_models else None)
        if log_level > 0:
            log.result("Validation {}".format(self.metric.value), accuracy)

        return accuracy, best_iteration, prediction_comparison
