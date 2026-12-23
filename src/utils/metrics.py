"""
Scoring for every trainer metric: the value of a metric, whether it judges probabilities or labels, and how
predictions are turned into what the metric judges. Trainers, ensembles and wrappers share these functions.
"""
import math
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, log_loss, mean_absolute_error, \
    mean_absolute_percentage_error, mean_squared_error, mean_squared_log_error, r2_score, roc_auc_score

from src.enums.accuracy_metric import AccuracyMetric
from src.enums.objective import Objective

Metric = AccuracyMetric

REGRESSION_METRICS = frozenset({AccuracyMetric.MAE, AccuracyMetric.MSE, AccuracyMetric.RMSE, AccuracyMetric.RMSLE,
                                AccuracyMetric.MAPE, AccuracyMetric.R2})
CLASSIFICATION_METRICS = frozenset({AccuracyMetric.AUC, AccuracyMetric.Accuracy, AccuracyMetric.QWK,
                                    AccuracyMetric.LogLoss, AccuracyMetric.F1})

_PROBABILITY_METRICS = frozenset({AccuracyMetric.AUC, AccuracyMetric.LogLoss})


def needs_probabilities(metric: Metric) -> bool:
    """
    Whether the metric judges class probabilities (AUC, log loss) rather than labels or values.
    """
    return metric in _PROBABILITY_METRICS


def score(metric: Metric, y_true: Any, y_pred: Any) -> float:
    """
    Scores predictions with the metric. Probability metrics take positive-class probabilities for binary targets
    and a probability matrix for multiclass ones; label metrics take labels.
    RMSLE clips negative predictions to 0. Binary F1 treats the larger label as the positive class; multiclass F1
    is the macro average.
    """
    match metric:
        case AccuracyMetric.MAE:
            return mean_absolute_error(y_true, y_pred)
        case AccuracyMetric.MSE:
            return mean_squared_error(y_true, y_pred)
        case AccuracyMetric.RMSE:
            return math.sqrt(mean_squared_error(y_true, y_pred))
        case AccuracyMetric.RMSLE:
            return math.sqrt(mean_squared_log_error(y_true, np.clip(np.asarray(y_pred, dtype=float), 0, None)))
        case AccuracyMetric.MAPE:
            return mean_absolute_percentage_error(y_true, y_pred)
        case AccuracyMetric.R2:
            return r2_score(y_true, y_pred)
        case AccuracyMetric.AUC:
            return roc_auc_score(y_true, y_pred, multi_class='ovr')
        case AccuracyMetric.LogLoss:
            return log_loss(y_true, y_pred, labels=np.unique(y_true) if np.ndim(y_pred) > 1 else None)
        case AccuracyMetric.Accuracy:
            return accuracy_score(y_true, y_pred)
        case AccuracyMetric.QWK:
            return cohen_kappa_score(y_true, y_pred, weights='quadratic')
        case AccuracyMetric.F1:
            labels = np.unique(np.concatenate([np.asarray(y_true).ravel(), np.asarray(y_pred).ravel()]))
            if len(labels) > 2:
                return f1_score(y_true, y_pred, average='macro')
            return f1_score(y_true, y_pred, pos_label=np.unique(np.asarray(y_true))[-1])
        case _:
            raise ValueError(f"Unknown accuracy metric: {metric}")


def to_metric_output(values: np.ndarray, metric: Metric, objective: Objective,
                     classes: np.ndarray | None) -> np.ndarray:
    """
    Turns raw predictions into what the metric judges: regression values and probabilities for probability metrics
    are returned unchanged; binary positive-class probabilities become labels at 0.5, a multiclass probability
    matrix becomes the most probable labels.
    :param values: regression values, positive-class probabilities, or a probability matrix.
    :param classes: sorted class labels of the training target (classification only).
    """
    if objective != Objective.CLASSIFICATION or needs_probabilities(metric):
        return values
    if np.ndim(values) > 1:
        return np.asarray(classes)[np.argmax(values, axis=1)]
    return np.asarray(classes)[(np.asarray(values) > 0.5).astype(int)]
