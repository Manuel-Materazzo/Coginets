import numpy as np
import pandas as pd
from pandas import DataFrame


def generate_yearly_features(df: DataFrame, date_col: str, date_format: str | None = None) -> DataFrame:
    """
    Generates seasonality cycle features for a dataframe, adding the columns to it.
    A datetime column gives calendar values (month is 1-12). A numeric column is read as a count of days,
    so day of week depends on the day that was counted as 0, and month (0-11) is approximate.
    :param df: Data to add the features to.
    :param date_col: Datetime, integer day count, or (with date_format) string column.
    :param date_format: Format used to parse date_col into datetimes.
    :return: The same dataframe.
    """

    # when format is provided, parse the date
    if date_format is not None:
        df[date_col] = pd.to_datetime(df[date_col], format=date_format)

    dates = df[date_col]
    if pd.api.types.is_datetime64_any_dtype(dates):
        df['dayofyear'] = dates.dt.dayofyear
        df['dayofweek'] = dates.dt.dayofweek
        df['month'] = dates.dt.month
    elif pd.api.types.is_numeric_dtype(dates):
        df['dayofyear'] = dates % 365
        df['dayofweek'] = dates % 7
        df['month'] = dates % 365 // 31
    else:
        raise TypeError(f"Column '{date_col}' has dtype {dates.dtype}; pass date_format to parse it as dates")
    # create sin and cos waves for features, to suggest that time is cyclical
    df['sin_dayofweek'] = np.sin(2 * np.pi * df['dayofweek'] / 7)
    df['cos_dayofweek'] = np.cos(2 * np.pi * df['dayofweek'] / 7)
    df['sin_day'] = np.sin(2 * np.pi * df['dayofyear'] / 365.25)
    df['cos_day'] = np.cos(2 * np.pi * df['dayofyear'] / 365.25)
    df['sin_month'] = np.sin(2 * np.pi * df['month'] / 12)
    df['cos_month'] = np.cos(2 * np.pi * df['month'] / 12)

    return df


def generate_daily_features(df: DataFrame, time_col: str, seconds: bool = False, time_format: str = None) -> DataFrame:
    """
    Generates day cycle features for a dataframe.
    :param time_format:
    :param seconds:
    :param time_col:
    :param df:
    :return:
    """

    # when format is provided, parse the time
    if time_format is not None:
        df[time_col] = pd.to_datetime(df[time_col], format=time_format)

    # extract an hour and minute series
    df['hour'] = df[time_col].dt.hour
    df['minute'] = df[time_col].dt.minute
    if seconds:
        df['seconds'] = df[time_col].dt.second

    # create sin and cos wave for features, to suggest that time is cyclical
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['minute_sin'] = np.sin(2 * np.pi * df['minute'] / 60)
    df['minute_cos'] = np.cos(2 * np.pi * df['minute'] / 60)
    if seconds:
        df['seconds_sin'] = np.sin(2 * np.pi * df['seconds'] / 60)
        df['seconds_cos'] = np.cos(2 * np.pi * df['seconds'] / 60)

    return df
