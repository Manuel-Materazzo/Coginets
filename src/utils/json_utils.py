import pandas as pd


def map_dtype(dtype):
    """
    Map pandas dtypes to JSON-compatible types
    :param dtype:
    :return:
    """
    if pd.api.types.is_bool_dtype(dtype):
        return 'bool'
    elif pd.api.types.is_datetime64_any_dtype(dtype):
        return 'datetime'
    elif pd.api.types.is_integer_dtype(dtype):
        return 'int'
    elif pd.api.types.is_float_dtype(dtype):
        return 'float'
    else:
        return 'str'
