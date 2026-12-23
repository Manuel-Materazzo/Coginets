"""
Decision thresholds fitted on out of fold predictions: cutpoints that turn a regression score (or class probabilities)
into ordinal labels, and a probability threshold for binary labels. fit_thresholds also scores them by cross-fitting
over the validation folds, as the in-sample score of thresholds fitted on the same rows is optimistic.
"""
import copy
from typing import Any

import numpy as np
from pandas import Series
from scipy.optimize import minimize

from src.enums.accuracy_metric import AccuracyMetric
from src.enums.optimization_direction import OptimizationDirection, get_metric_direction
from src.models.model_inference_wrapper import ModelInferenceWrapper
from src.utils.metrics import Metric, score


def _sign(metric: Metric) -> float:
    """1 when the metric is maximized, -1 when minimized: sign * score is always to be maximized."""
    return -1.0 if get_metric_direction(metric) == OptimizationDirection.MINIMIZE else 1.0


def _as_array(values: Any) -> np.ndarray:
    values = np.asarray(values.to_list() if isinstance(values, Series) else values)
    return values.astype(float)


class OrdinalThresholds:
    """
    Sorted cutpoints between consecutive classes: a score below the first cutpoint gets the first class, one between
    cutpoints k-1 and k the class k. The cutpoints maximize the metric (QWK by default) with Nelder-Mead, from the score
    quantiles at the cumulative class shares. A 2-D score (class probabilities, columns in class order) is first
    reduced to its expected class index.
    """

    def __init__(self, metric: Metric = AccuracyMetric.QWK, initial_cutpoints: list[float] | None = None):
        """
        :param initial_cutpoints: where the search starts, one per pair of consecutive classes. Ignored when the
            fitted classes need another number of them.
        """
        self.metric = metric
        self.initial_cutpoints = initial_cutpoints

    @staticmethod
    def _reduce(scores: Any) -> np.ndarray:
        scores = _as_array(scores)
        if scores.ndim == 2:
            return scores @ np.arange(scores.shape[1])
        return scores

    def fit(self, scores: Any, y: Series) -> 'OrdinalThresholds':
        """
        :param scores: one score per row of y, or one row of class probabilities.
        :return: self.
        """
        reduced = self._reduce(scores)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        if len(self.classes_) < 2:
            self.cutpoints_ = np.array([])
            return self

        # the search runs on standardized scores, so the result doesn't depend on their scale
        center, spread = reduced.mean(), reduced.std() or 1.0
        standardized = (reduced - center) / spread
        if self.initial_cutpoints is not None and len(self.initial_cutpoints) == len(self.classes_) - 1:
            start = (np.sort(np.asarray(self.initial_cutpoints, dtype=float)) - center) / spread
        else:
            shares = np.cumsum([np.mean(y == label) for label in self.classes_])[:-1]
            start = np.quantile(standardized, shares)

        sign = _sign(self.metric)

        def loss(cutpoints: np.ndarray) -> float:
            labels = self.classes_[np.digitize(standardized, np.sort(cutpoints))]
            return -sign * score(self.metric, y, labels)

        result = minimize(loss, start, method='Nelder-Mead')
        best = result.x if loss(result.x) <= loss(start) else start
        self.cutpoints_ = np.sort(best) * spread + center
        return self

    def apply(self, scores: Any) -> np.ndarray:
        """
        :return: one label per row, among the fitted classes.
        :raises RuntimeError: if not fitted.
        """
        if not hasattr(self, 'cutpoints_'):
            raise RuntimeError("OrdinalThresholds is not fitted, use fit() first")
        return self.classes_[np.digitize(self._reduce(scores), self.cutpoints_)]


class BinaryThreshold:
    """
    The positive class probability above which a row gets the larger label: the one of the 1st to 99th percentiles of
    the probabilities that scores best on the metric (F1 by default).
    """

    def __init__(self, metric: Metric = AccuracyMetric.F1):
        self.metric = metric

    def fit(self, probabilities: Any, y: Series) -> 'BinaryThreshold':
        """
        :return: self.
        :raises ValueError: if y has more than two classes.
        """
        probabilities = _as_array(probabilities)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        if len(self.classes_) > 2:
            raise ValueError(f"BinaryThreshold needs two classes, got {len(self.classes_)}")
        if len(self.classes_) < 2:
            self.threshold_ = 0.5
            return self

        sign = _sign(self.metric)
        candidates = np.unique(np.percentile(probabilities, np.arange(1, 100)))
        scores = [sign * score(self.metric, y, self.classes_[(probabilities > threshold).astype(int)])
                  for threshold in candidates]
        self.threshold_ = float(candidates[int(np.argmax(scores))])
        return self

    def apply(self, probabilities: Any) -> np.ndarray:
        """
        :raises RuntimeError: if not fitted.
        """
        if not hasattr(self, 'threshold_'):
            raise RuntimeError("BinaryThreshold is not fitted, use fit() first")
        if len(self.classes_) < 2:
            return np.repeat(self.classes_, len(_as_array(probabilities)))
        return self.classes_[(_as_array(probabilities) > self.threshold_).astype(int)]


Thresholds = OrdinalThresholds | BinaryThreshold


def fit_thresholds(thresholds: Thresholds, oof: Any, y: Series, folds: Series) -> tuple[Thresholds, float]:
    """
    Fits the thresholds on all out of fold predictions, and scores them by cross-fitting: each fold's rows get labels
    from a copy fitted on the other folds, and the labels of all rows are scored together.
    :param oof: out of fold predictions, row by row with y (e.g. the 'predictions' or 'probabilities' column of a
        trainer's comparison).
    :param folds: the fold of each row, row by row with y (e.g. the comparison's 'fold' column).
    :return: the thresholds, fitted on all rows, and the cross-fitted score in their metric.
    """
    values = _as_array(oof)
    target = np.asarray(y)
    fold_ids = np.asarray(folds)
    labels = np.empty(len(target), dtype=np.asarray(y).dtype)
    for fold in np.unique(fold_ids):
        held_out = fold_ids == fold
        fitted = copy.deepcopy(thresholds).fit(values[~held_out], Series(target[~held_out]))
        labels[held_out] = fitted.apply(values[held_out])
    cross_fitted = score(thresholds.metric, target, labels)
    return thresholds.fit(values, Series(target)), float(cross_fitted)


class ThresholdedModel(ModelInferenceWrapper):
    """
    A final model (or ensemble model) whose values or probabilities become labels through fitted thresholds.
    """

    takes_raw_rows = True

    def __init__(self, model: Any, thresholds: Thresholds):
        """
        :param model: has predict_values(X) on raw rows, like FoldAveragedModel and EnsembleModel.
        :param thresholds: fitted.
        """
        self.model = model
        self.thresholds = thresholds

    def predict(self, X: Any) -> np.ndarray:
        return self.thresholds.apply(self.model.predict_values(X))
