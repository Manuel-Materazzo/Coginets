import hashlib
import re
from pathlib import Path
from typing import NamedTuple

import pandas as pd
from pandas import DataFrame, Series

from src.utils.logger import log

_RESOURCES_DIR = Path(__file__).resolve().parent.parent.parent / 'resources'


class TrainTestData(NamedTuple):
    X: DataFrame
    y: Series
    X_test: DataFrame
    test_dropped: DataFrame


def load_data(filename: str, target_column: str, drop_columns: list[str] | None = None) -> tuple[DataFrame, Series]:
    """
    Loads a CSV dataset from the resources directory, standardizes column names
    ('+' becomes 'plus', other characters '_', leading and trailing '_' are stripped), removes rows with missing
    target values, and separates features from the target. Logs the number of removed rows and warns about rows
    whose features repeat those of an earlier row.
    :param filename: CSV filename in the resources directory.
    :param target_column: Standardized name of the target column.
    :param drop_columns: Standardized names of columns that are not features, such as a row id.
    :return: Tuple of (features DataFrame, target Series).
    :raises ValueError: if standardized names are empty or collide, or the target column or a column to drop is
        missing, or the target column is to be dropped.
    """
    data = _read_csv(filename)
    file_path = _RESOURCES_DIR / filename
    if target_column not in data.columns:
        raise ValueError(f"Target column '{target_column}' not found in {file_path}. "
                         f"Available columns: {', '.join(data.columns)}")
    drop_columns = list(drop_columns or [])
    if target_column in drop_columns:
        raise ValueError(f"The target column '{target_column}' can't be in drop_columns")
    unknown = [column for column in drop_columns if column not in data.columns]
    if unknown:
        raise ValueError(f"Columns to drop not found in {file_path}: {', '.join(unknown)}. "
                         f"Available columns: {', '.join(data.columns)}")

    # Remove rows with missing target, separate target from predictors
    pruned_data = data.dropna(axis=0, subset=[target_column])
    dropped_rows = len(data) - len(pruned_data)
    if dropped_rows:
        log.info(f"Dropped {dropped_rows} of {len(data)} rows of {filename} without a value for '{target_column}'")
    y = pruned_data[target_column]
    X = pruned_data.drop([target_column, *drop_columns], axis=1)

    duplicates = int(X.duplicated().sum())
    if duplicates:
        log.warning(f"{duplicates} rows of {filename} have the same features as an earlier row. Copies split "
                    f"between training and validation folds inflate the score")
    return X, y


def load_train_test(train_filename: str, test_filename: str, target_column: str,
                    drop_columns: list[str] | None = None) -> TrainTestData:
    """
    Like load_data, and also loads the test file, keeping only the features present in both files: columns that
    exist only in the training file can't be used at prediction time and often encode the target.
    :param train_filename: CSV filename of the training data in the resources directory.
    :param test_filename: CSV filename of the test data in the resources directory.
    :param target_column: Standardized name of the target column.
    :param drop_columns: Standardized names of columns that are not features, such as a row id. Each must be in the
        training file.
    :return: (X, y, X_test, test_dropped). X_test has the columns of X in the same order; test_dropped holds the
        drop_columns of the test file, row by row, e.g. the ids of a submission.
    :raises ValueError: as load_data.
    """
    X, y = load_data(train_filename, target_column, drop_columns)
    test = _read_csv(test_filename)

    train_only = [column for column in X.columns if column not in test.columns]
    if train_only:
        log.warning(f"Dropped from the features, as they are not in {test_filename}: {', '.join(train_only)}")
        X = X.drop(columns=train_only)

    drop_columns = list(drop_columns or [])
    test_only = [column for column in test.columns
                 if column not in X.columns and column not in drop_columns and column != target_column]
    if test_only:
        log.warning(f"Ignored, as they are not in {train_filename}: {', '.join(test_only)}")

    dropped = test[[column for column in drop_columns if column in test.columns]]
    return TrainTestData(X, y, test[list(X.columns)], dropped)


def _read_csv(filename: str) -> DataFrame:
    data = pd.read_csv(_RESOURCES_DIR / filename)
    data.columns = _standardize_column_names(list(data.columns), filename)
    return data


def _standardize_column_names(columns: list[str], filename: str) -> list[str]:
    # '+' is spelled out so that signed names, such as lags 'bg-1' and 'bg+1', stay distinct
    names = [re.sub('[^A-Za-z0-9_]+', '_', column.replace('+', 'plus')).strip('_') for column in columns]
    originals: dict[str, list[str]] = {}
    for original, name in zip(columns, names):
        originals.setdefault(name, []).append(original)
    clashes = [f"{sources} -> '{name}'" for name, sources in originals.items() if len(sources) > 1 or not name]
    if clashes:
        raise ValueError(f"Column names in {filename} are empty or duplicated after standardization, "
                         f"rename them in the file: {'; '.join(clashes)}")
    return names


def data_fingerprint(X: DataFrame, y: Series) -> tuple:
    """
    Summarizes the content, index and dtypes of X and y, to detect that the data changed.
    """
    row_hashes = tuple(hashlib.sha256(pd.util.hash_pandas_object(data).to_numpy().tobytes()).hexdigest()
                       for data in (X, y))
    return tuple(X.dtypes.items()), y.dtype, row_hashes
