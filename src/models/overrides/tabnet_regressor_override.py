from typing import Any

import numpy as np
from pytorch_tabnet.tab_model import TabNetRegressor
from sklearn.preprocessing import StandardScaler

from src.models.overrides.to_numpy import to_numpy


def _to_column(y: Any) -> np.ndarray:
    return to_numpy(y).reshape(-1, 1)


class TabNetRegressorOverride(TabNetRegressor):

    def __init__(self, n_d_n_a=None, max_epochs=100, drop_last=False, **kwargs):
        if n_d_n_a is not None:
            kwargs['n_d'] = n_d_n_a
            kwargs['n_a'] = n_d_n_a
        self.n_d_n_a = n_d_n_a
        super().__init__(**kwargs)
        # fit() arguments kept as estimator params: sklearn pipelines only call fit(X, y)
        self.max_epochs = max_epochs
        # pytorch-tabnet drops the last batch by default, which leaves nothing to train on below batch_size rows
        self.drop_last = drop_last

    @classmethod
    def _get_param_names(cls):
        return sorted(TabNetRegressor._get_param_names() + ['n_d_n_a', 'max_epochs', 'drop_last'])

    def set_params(self, **params):
        if 'n_d_n_a' in params:
            n_d_n_a = params.pop('n_d_n_a')
            self.n_d_n_a = n_d_n_a
            params['n_d'] = n_d_n_a
            params['n_a'] = n_d_n_a
        return super().set_params(**params)

    def fit(self, X_train, y_train, eval_set=None, **kwargs):
        """
        Same as TabNetRegressor.fit, but also accepts pandas DataFrames/Series, and trains on the standardized target.
        """
        kwargs.setdefault('max_epochs', self.max_epochs)
        # batch normalization can't train on a last batch of a single row (1024 is pytorch-tabnet's batch size)
        single_row_batch = len(X_train) % kwargs.get('batch_size', 1024) == 1
        kwargs['drop_last'] = kwargs.get('drop_last', self.drop_last) or single_row_batch
        self.target_scaler_ = StandardScaler().fit(_to_column(y_train))
        if eval_set is not None:
            eval_set = [(to_numpy(X), self.target_scaler_.transform(_to_column(y))) for X, y in eval_set]

        super().fit(to_numpy(X_train), self.target_scaler_.transform(_to_column(y_train)), eval_set=eval_set, **kwargs)

    def predict(self, X: Any) -> np.ndarray:
        return self.target_scaler_.inverse_transform(super().predict(to_numpy(X)))
