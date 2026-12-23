from enum import Enum
from typing import Any

from src.enums.accuracy_metric import AccuracyMetric


class OptimizationDirection(Enum):
    MINIMIZE = "MINIMIZE"
    MAXIMIZE = "MAXIMIZE"


_METRIC_DIRECTIONS = {
    AccuracyMetric.MAE: OptimizationDirection.MINIMIZE,
    AccuracyMetric.MSE: OptimizationDirection.MINIMIZE,
    AccuracyMetric.RMSE: OptimizationDirection.MINIMIZE,
    AccuracyMetric.AUC: OptimizationDirection.MAXIMIZE,
    AccuracyMetric.Accuracy: OptimizationDirection.MAXIMIZE,
    AccuracyMetric.QWK: OptimizationDirection.MAXIMIZE,
    AccuracyMetric.RMSLE: OptimizationDirection.MINIMIZE,
    AccuracyMetric.MAPE: OptimizationDirection.MINIMIZE,
    AccuracyMetric.R2: OptimizationDirection.MAXIMIZE,
    AccuracyMetric.LogLoss: OptimizationDirection.MINIMIZE,
    AccuracyMetric.F1: OptimizationDirection.MAXIMIZE,
}


def get_metric_direction(metric: Any) -> OptimizationDirection:
    """
    Returns whether the metric has to be minimized or maximized: a custom metric's own direction, or the known
    direction of an AccuracyMetric.
    :raises ValueError: if the direction of the metric is not known.
    """
    if isinstance(getattr(metric, 'direction', None), OptimizationDirection):
        return metric.direction
    if metric not in _METRIC_DIRECTIONS:
        raise ValueError(f"Unknown optimization direction for metric {metric}: pass an explicit direction")
    return _METRIC_DIRECTIONS[metric]
