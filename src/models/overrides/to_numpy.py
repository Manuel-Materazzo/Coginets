from typing import Any

import numpy as np
from pandas import DataFrame, Series


def to_numpy(data: Any) -> np.ndarray:
    """
    Converts pandas objects to numpy arrays (TabNet doesn't accept them); anything else is returned unchanged.
    """
    return data.to_numpy() if isinstance(data, (DataFrame, Series)) else data
