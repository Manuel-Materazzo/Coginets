"""
Helpers shared by the wrappers for the user-overridable seed and the early stopping metric.

The metric given to ModelWrapper.with_eval_metric travels in the params under a private key: its library name can
depend on the number of classes, which is only known once the training target is available.
Every wrapper method that hands params to a model removes the key first.
"""
from typing import Any

import numpy as np

from src.enums.accuracy_metric import AccuracyMetric

EVAL_METRIC_KEY = '_eval_metric'


def add_eval_metric(params: dict | None, metric: AccuracyMetric) -> dict:
    return {**(params or {}), EVAL_METRIC_KEY: metric}


def split_eval_metric(params: dict | None) -> tuple[dict, AccuracyMetric | None]:
    """Returns a copy of the params without the private key, and the metric it held."""
    params = dict(params or {})
    return params, params.pop(EVAL_METRIC_KEY, None)


def with_default_seed(params: dict, aliases: tuple[str, ...] = ()) -> dict:
    """Seeds with random_state=0 unless the params already set a seed, under that name or an alias of the library."""
    if any(name in params for name in ('random_state', *aliases)):
        return dict(params)
    return {'random_state': 0, **params}


def custom_eval_name(metric: Any, library: str) -> str | None:
    """
    The early stopping name a custom metric gives for the library ('xgboost', 'lightgbm', 'catboost' or 'tabnet'),
    or None, also for built-in metrics.
    """
    return (getattr(metric, 'eval_metrics', None) or {}).get(library)


def is_multiclass(y: Any) -> bool:
    return len(np.unique(np.asarray(y))) > 2
