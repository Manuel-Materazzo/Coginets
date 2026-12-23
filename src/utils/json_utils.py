import pandas as pd


def map_column(column: pd.Series) -> str:
    """
    JSON-compatible type of a column. Object and category columns holding booleans or numbers, such as a
    True/False column with blanks read from a CSV, are typed by their content.
    :param column:
    :return:
    """
    if isinstance(column.dtype, pd.CategoricalDtype):
        content = pd.api.types.infer_dtype(column.cat.categories)
        return {'boolean': 'bool', 'integer': 'int', 'floating': 'float'}.get(content, map_dtype(column.dtype))
    if column.dtype == object and pd.api.types.infer_dtype(column, skipna=True) == 'boolean':
        return 'bool'
    return map_dtype(column.dtype)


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
