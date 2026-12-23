import hashlib
import re
from pathlib import Path

import pandas as pd
from pandas import DataFrame, Series

_RESOURCES_DIR = Path(__file__).resolve().parent.parent.parent / 'resources'


def load_data(filename: str, target_column: str) -> tuple[DataFrame, Series]:
    """
    Loads a CSV dataset from the resources directory, standardizes column names
    (other characters become '_', leading and trailing '_' are stripped), removes rows with missing target values,
    and separates features from the target.
    :param filename: CSV filename in the resources directory.
    :param target_column: Standardized name of the target column.
    :return: Tuple of (features DataFrame, target Series).
    :raises ValueError: if standardized names are empty or collide, or the target column is missing.
    """
    file_path = _RESOURCES_DIR / filename
    data = pd.read_csv(file_path)
    data.columns = _standardize_column_names(list(data.columns), filename)
    if target_column not in data.columns:
        raise ValueError(f"Target column '{target_column}' not found in {file_path}. "
                         f"Available columns: {', '.join(data.columns)}")

    # Remove rows with missing target, separate target from predictors
    pruned_data = data.dropna(axis=0, subset=[target_column])
    y = pruned_data[target_column]
    X = pruned_data.drop([target_column], axis=1)
    return X, y


def _standardize_column_names(columns: list[str], filename: str) -> list[str]:
    names = [re.sub('[^A-Za-z0-9_]+', '_', column).strip('_') for column in columns]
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
