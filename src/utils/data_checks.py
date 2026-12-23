"""Explicit checks on the data, to call from a notebook or script."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from pandas import DataFrame, Series
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.utils.logger import log


@dataclass
class TrainTestReport:
    """
    Differences between the training and the test features. The adversarial fields are only filled when the
    adversarial validation was requested.
    """
    train_only: list[str] = field(default_factory=list)
    test_only: list[str] = field(default_factory=list)
    # column -> (train dtype, test dtype)
    dtype_differences: dict[str, tuple[str, str]] = field(default_factory=dict)
    # categorical column -> values that only the test set has
    test_only_categories: dict[str, list] = field(default_factory=dict)
    constant_only_in_train: list[str] = field(default_factory=list)
    constant_only_in_test: list[str] = field(default_factory=list)
    adversarial_auc: float | None = None
    # feature -> drop in AUC when it is shuffled, largest first
    adversarial_features: dict[str, float] = field(default_factory=dict)


def check_train_test(X: DataFrame, X_test: DataFrame, adversarial_validation: bool = False, n_splits: int = 5,
                     top_features: int = 10) -> TrainTestReport:
    """
    Compares the training features with the test features and logs what differs. Changes neither.
    :param X: Training features, without the target.
    :param X_test: Test features.
    :param adversarial_validation: Also train a classifier to tell training rows from test rows, on the columns of
        both. An AUC near 0.5 means they look alike, near 1 that some features separate them. Drop row ids first,
        as they separate the sets on their own.
    :param n_splits: Folds of the adversarial validation.
    :param top_features: How many of the adversarial classifier's most important features to report.
    :return: The differences.
    :raises ValueError: if the adversarial validation has fewer than n_splits rows in one of the sets.
    """
    common = [column for column in X.columns if column in X_test.columns]
    report = TrainTestReport(
        train_only=[column for column in X.columns if column not in X_test.columns],
        test_only=[column for column in X_test.columns if column not in X.columns])

    for column in common:
        train, test = X[column], X_test[column]
        if str(train.dtype) != str(test.dtype):
            report.dtype_differences[column] = (str(train.dtype), str(test.dtype))
        if _is_categorical(train):
            unseen = set(test.dropna().unique()) - set(train.dropna().unique())
            if unseen:
                report.test_only_categories[column] = sorted(unseen, key=str)
        constant_train, constant_test = train.nunique(dropna=False) <= 1, test.nunique(dropna=False) <= 1
        if constant_train and not constant_test:
            report.constant_only_in_train.append(column)
        elif constant_test and not constant_train:
            report.constant_only_in_test.append(column)

    _log_differences(report)
    if adversarial_validation:
        _validate_adversarially(X[common], X_test[common], report, n_splits, top_features)
    return report


def _is_categorical(column: Series) -> bool:
    return pd.api.types.is_bool_dtype(column.dtype) or not (
        pd.api.types.is_numeric_dtype(column.dtype) or pd.api.types.is_datetime64_any_dtype(column.dtype)
        or pd.api.types.is_timedelta64_dtype(column.dtype))


def _log_differences(report: TrainTestReport) -> None:
    findings = {
        'Columns only in train': ', '.join(report.train_only),
        'Columns only in test': ', '.join(report.test_only),
        'Different dtypes (train, test)': ', '.join(f"{column} {dtypes}"
                                                    for column, dtypes in report.dtype_differences.items()),
        'Categories only in test': '; '.join(f"{column}: {_shorten(values)}"
                                             for column, values in report.test_only_categories.items()),
        'Constant in train only': ', '.join(report.constant_only_in_train),
        'Constant in test only': ', '.join(report.constant_only_in_test),
    }
    for label, text in findings.items():
        if text:
            log.warning(f"{label}: {text}")
    if not any(findings.values()):
        log.success("No differences between the train and test columns, dtypes and categories")


def _shorten(values: list, limit: int = 10) -> str:
    more = f" and {len(values) - limit} more" if len(values) > limit else ''
    return ', '.join(str(value) for value in values[:limit]) + more


def _encode(column: Series) -> np.ndarray:
    """Numbers for the adversarial classifier, NaN for missing values."""
    if not _is_categorical(column):
        if pd.api.types.is_numeric_dtype(column.dtype):
            values = column.to_numpy(dtype=float, na_value=np.nan)
        else:
            values = np.where(column.isna(), np.nan, column.array.asi8.astype(float))
        return np.nan_to_num(values, nan=np.nan, posinf=1e300, neginf=-1e300)
    codes, _ = pd.factorize(column.astype(object).where(column.isna(), column.astype(str)))
    return np.where(codes < 0, np.nan, codes.astype(float))


def _validate_adversarially(X: DataFrame, X_test: DataFrame, report: TrainTestReport, n_splits: int,
                            top_features: int) -> None:
    if X.columns.empty:
        log.warning("Adversarial validation skipped: the sets have no column in common")
        return
    if min(len(X), len(X_test)) < n_splits:
        raise ValueError(f"Adversarial validation needs at least {n_splits} rows in each set")

    combined = pd.concat([X, X_test], ignore_index=True)
    features = np.column_stack([_encode(combined[column]) for column in combined.columns])
    is_test = np.repeat([0, 1], [len(X), len(X_test)])

    scores, importances = [], []
    for train_index, validation_index in StratifiedKFold(n_splits, shuffle=True, random_state=0).split(features,
                                                                                                      is_test):
        model = HistGradientBoostingClassifier(random_state=0)
        model.fit(features[train_index], is_test[train_index])
        validation_X, validation_y = features[validation_index], is_test[validation_index]
        scores.append(roc_auc_score(validation_y, model.predict_proba(validation_X)[:, 1]))
        importances.append(permutation_importance(model, validation_X, validation_y, scoring='roc_auc',
                                                  n_repeats=3, random_state=0).importances_mean)

    report.adversarial_auc = float(np.mean(scores))
    ranked = sorted(zip(combined.columns, np.mean(importances, axis=0)), key=lambda item: item[1], reverse=True)
    report.adversarial_features = {column: float(value) for column, value in ranked[:top_features] if value > 0}
    log.result("Adversarial validation AUC", f"{report.adversarial_auc:.3f}")
    if report.adversarial_features:
        log.info("Features that separate train from test: " + ', '.join(
            f"{column} ({value:.3f})" for column, value in report.adversarial_features.items()))
