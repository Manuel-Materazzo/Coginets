from collections.abc import Callable
from typing import Any

from pandas import DataFrame, Series

from src.enums.accuracy_metric import AccuracyMetric
from src.models.model_wrapper import ModelWrapper
from src.pipelines.dt_pipeline import DTPipeline
from src.trainers.accurate_cross_trainer import AccurateCrossTrainer
from src.utils.data_utils import data_fingerprint


class CachedAccurateCrossTrainer(AccurateCrossTrainer):
    """
    AccurateCrossTrainer that takes X and y at initialization time and caches the kfold splits.
    """

    def __init__(self, pipeline: DTPipeline, model_wrapper: ModelWrapper, X: DataFrame, y: Series,
                 metric: AccuracyMetric | None = None, grouping_columns: list[str] | None = None,
                 n_splits: int = 5, cv: Any = None, seed: int = 0, seeds: list[int] | None = None,
                 n_repeats: int = 1, extra_train: tuple[DataFrame, Series] | None = None):
        super().__init__(pipeline, model_wrapper, metric=metric, grouping_columns=grouping_columns, n_splits=n_splits,
                         cv=cv, seed=seed, seeds=seeds, n_repeats=n_repeats, extra_train=extra_train)
        # copies, so that later in-place preprocessing of the caller's data can be detected
        self.X = X.copy()
        self.y = y.copy()
        self._data_fingerprint = data_fingerprint(self.X, self.y)
        self.splits = list(super()._get_splits(self.X, self.y))

    def _get_splits(self, X: DataFrame, y: Series) -> list[tuple[DataFrame, DataFrame, Series, Series]]:
        return self.splits

    def validate_model(self, X: DataFrame, y: Series, log_level=2, iterations=None, params=None,
                       output_prediction_comparison=False,
                       on_fold: Callable[[int, float], None] | None = None,
                       keep_models: bool = False) -> tuple[float, int, DataFrame]:
        """
        Same as AccurateCrossTrainer.validate_model, using the splits cached at initialization time.

        X and y must match the data provided at initialization time, as cached splits are used.
        """
        if data_fingerprint(X, y) != self._data_fingerprint:
            raise ValueError("X and y must match the data provided at initialization time, "
                             "as this trainer uses cached splits.")

        return super().validate_model(X, y, log_level=log_level, iterations=iterations, params=params,
                                      output_prediction_comparison=output_prediction_comparison, on_fold=on_fold,
                                      keep_models=keep_models)
