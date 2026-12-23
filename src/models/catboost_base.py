from abc import abstractmethod
from typing import Any

import numpy as np
from pandas import CategoricalDtype, DataFrame
from hyperopt import hp

from src.enums.accuracy_metric import AccuracyMetric
from src.models.eval_metric import add_eval_metric, custom_eval_name, is_multiclass, split_eval_metric, \
    with_default_seed
from src.models.model_wrapper import ModelWrapper
from src.utils.metrics import CustomMetric


class CatBoostBaseWrapper(ModelWrapper):

    _default_learning_rate = 0.03
    _seed_name = 'random_seed'
    _seed_aliases = ('random_state',)

    def __init__(self, early_stopping_rounds: int = 100, max_rounds: int | None = None):
        super().__init__(early_stopping_rounds=early_stopping_rounds, max_rounds=max_rounds)

    @abstractmethod
    def _get_model_class(self):
        """Returns the CatBoost model class (CatBoostRegressor or CatBoostClassifier)."""

    @staticmethod
    def _category_columns(X: Any) -> list:
        if not isinstance(X, DataFrame):
            return []
        return [column for column in X.columns if isinstance(X[column].dtype, CategoricalDtype)]

    @classmethod
    def _cast_categories(cls, X: Any) -> Any:
        """
        CatBoost takes categories as strings or integers: category columns become strings, missing values 'nan'.
        """
        columns = cls._category_columns(X)
        if not columns:
            return X
        X = X.copy()
        for column in columns:
            X[column] = X[column].astype(object).where(X[column].notna(), 'nan').astype(str)
        return X

    def get_base_model(self, iterations: int, params: dict | None = None) -> Any:
        """
        Without data, the model can't know the category columns: scikit-learn searches (the default grid) can't give
        it category columns.
        """
        params = {**self._seeded(params), 'iterations': iterations}
        return self._get_model_class()(
            **params,
            silent=True
        )

    def with_eval_metric(self, params: dict | None, metric: AccuracyMetric) -> dict:
        """
        Early stopping watches the metric, unless params already set eval_metric. MSE is watched as RMSE, which stops
        on the same round. Multiclass AUC is watched as AUC-mu, CatBoost's single-valued multiclass AUC. QWK is
        CatBoost's WKappa (quadratic weights), RMSLE is watched as MSLE (same round), multiclass F1 as macro TotalF1.
        """
        return add_eval_metric(params, metric)

    @staticmethod
    def _eval_metric_name(metric: AccuracyMetric, y: Any) -> str | None:
        if isinstance(metric, CustomMetric):
            return custom_eval_name(metric, 'catboost')
        multiclass = is_multiclass(y)
        return {
            AccuracyMetric.MAE: 'MAE',
            AccuracyMetric.MSE: 'RMSE',
            AccuracyMetric.RMSE: 'RMSE',
            AccuracyMetric.AUC: 'AUC',
            AccuracyMetric.Accuracy: 'Accuracy',
            AccuracyMetric.QWK: 'WKappa',
            AccuracyMetric.LogLoss: 'MultiClass' if multiclass else 'Logloss',
            AccuracyMetric.RMSLE: 'MSLE',
            AccuracyMetric.MAPE: 'MAPE',
            AccuracyMetric.R2: 'R2',
            AccuracyMetric.F1: 'TotalF1:average=Macro' if multiclass else 'F1',
        }.get(metric)

    @staticmethod
    def _seeded(params: dict | None) -> dict:
        params, _ = split_eval_metric(params)
        return with_default_seed(params, ('random_seed',))

    def get_grid_space(self) -> list[dict]:
        return [
            {
                'recalibrate_iterations': False,
                'depth': [4, 6, 8, 10],
                'l2_leaf_reg': [1, 3, 5, 7, 9]
            },
            {
                'recalibrate_iterations': True,
                'bagging_temperature': [0.1, 0.5, 1, 2],
            },
            {
                'recalibrate_iterations': False,
                'random_strength': [0, 0.5, 1, 2, 5]
            }
        ]

    def get_bayesian_space(self) -> dict:
        return {
            'depth': hp.quniform('depth', 4, 10, 1),
            'l2_leaf_reg': hp.uniform('l2_leaf_reg', 0, 10),
            'bagging_temperature': hp.uniform('bagging_temperature', 0.1, 2.0),
            'colsample_bylevel': hp.uniform('colsample_bylevel', 0.5, 1.0),
            'random_strength': hp.uniform('random_strength', 0, 10),
            'min_data_in_leaf': hp.quniform('min_data_in_leaf', 1, 100, 1),
            'max_bin': hp.quniform('max_bin', 100, 500, 1)
        }

    def fit(self, X, y, iterations, params=None):
        params = {**self._seeded(params), 'iterations': iterations}

        self.model = self._get_model_class()(
            **params,
            silent=True
        )

        self.model.fit(self._cast_categories(X), y, cat_features=self._category_columns(X) or None, silent=True)
        self._fitted_iterations = int(iterations)

    def train_until_optimal(self, train_X, validation_X, train_y, validation_y, params=None):
        self._fitted_iterations = None
        params, metric = split_eval_metric(params)
        params = {**with_default_seed(params, ('random_seed',)), 'iterations': self.get_max_rounds(params), 'early_stopping_rounds': self.early_stopping_rounds}
        if metric is not None and not any(key in params for key in ('eval_metric',)):
            name = self._eval_metric_name(metric, train_y)
            if name is not None:
                params['eval_metric'] = name
        self.model = self._get_model_class()(
            **params,
            silent=True
        )
        self.model.fit(self._cast_categories(train_X), train_y, cat_features=self._category_columns(train_X) or None,
                       eval_set=[(self._cast_categories(validation_X), validation_y)], silent=True)

    def predict(self, X: Any) -> np.ndarray:
        return self.model.predict(self._cast_categories(X))

    def get_best_iteration(self) -> int:
        if self._fitted_iterations is not None:
            return self._fitted_iterations
        best_index = self.model.get_best_iteration()
        return self.model.tree_count_ if best_index is None else best_index + 1

    def get_loss(self) -> dict[str, dict[str, list[float]]]:
        if self.model is None:
            raise ValueError("No model has been fitted")

        # show_loss plots the first metric of the first dataset: put the one early stopping watched there
        watched = str(self.model.get_params().get('eval_metric')).split(':')[0]
        history = self.model.evals_result_
        return {
            dataset: dict(sorted(history[dataset].items(), key=lambda item: item[0].split(':')[0] != watched))
            for dataset in sorted(history, key=lambda name: name != 'validation')
        }

    def get_feature_importance(self, features) -> DataFrame:
        if self.model is None:
            raise ValueError("No model has been fitted")

        return self._importance_frame(self.model.feature_importances_, features)
