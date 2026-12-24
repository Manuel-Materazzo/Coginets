import copy
import warnings
from abc import abstractmethod
from typing import Any

import numpy as np
from hyperopt import hp
from pandas import CategoricalDtype, DataFrame
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.metrics import log_loss, mean_squared_error
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.enums.accuracy_metric import AccuracyMetric
from src.enums.objective import Objective
from src.enums.optimization_direction import OptimizationDirection, get_metric_direction
from src.models.eval_metric import add_eval_metric, split_eval_metric, with_default_seed
from src.models.model_wrapper import ModelWrapper
from src.utils.metrics import needs_probabilities, score


class ScaledPipeline(Pipeline):
    """
    Standardization followed by an estimator. Parameter names that aren't the pipeline's own go to the estimator, so
    a search can set 'alpha' rather than 'ridge__alpha'.
    """

    def set_params(self, **params) -> 'ScaledPipeline':
        own = self.get_params(deep=True)
        last = self.steps[-1][0]
        return super().set_params(**{key if key in own else f'{last}__{key}': value for key, value in params.items()})


class _NeighboursCappedAtRows:
    """
    Lowers n_neighbors to the number of training rows at fit, so small folds still train.
    """

    def fit(self, X, y):
        self.n_neighbors = min(self.n_neighbors, len(X))
        return super().fit(X, y)


class CappedKNeighborsRegressor(_NeighboursCappedAtRows, KNeighborsRegressor):
    pass


class CappedKNeighborsClassifier(_NeighboursCappedAtRows, KNeighborsClassifier):
    pass


class SklearnBaseWrapper(ModelWrapper):
    """
    A scikit-learn estimator trained in one go: early stopping has nothing to pick, so the round count is 1 after
    train_until_optimal, and the requested count after fit. The validation curve has a single point.
    """

    # standardize the inputs before the estimator (linear models, neighbours, neural networks)
    _scaled: bool = False
    # 'trees' (impurity importances), 'coefficients' (mean absolute coefficient) or 'permutation'
    _importance_kind: str = 'permutation'
    # constructor arguments that differ from the library defaults, before the user's params
    _fixed_params: dict = {}

    _loss_history: dict | None = None
    _best_iteration: int = 1

    def __init__(self, early_stopping_rounds: int = 100, max_rounds: int | None = None,
                 permutation_importance_repeats: int = 10):
        super().__init__(early_stopping_rounds=early_stopping_rounds, max_rounds=max_rounds)
        self.permutation_importance_repeats = permutation_importance_repeats
        # permutation importances are expensive: computed on demand from the stored (X, y) and then cached
        self.importances = None
        self._importance_data = None

    def __getstate__(self) -> dict:
        # keep datasets out of pickled model artifacts
        return {**self.__dict__, '_importance_data': None}

    @abstractmethod
    def _get_model_class(self) -> type:
        """Returns the scikit-learn estimator class."""

    def _iteration_params(self, iterations: int) -> dict:
        """
        Constructor arguments that make the estimator train for the given number of rounds; none by default.
        """
        return {}

    def _estimator_params(self, params: dict | None) -> dict:
        """
        The constructor arguments from the params: seeded, without the eval metric, and without the framework's
        learning rate and seed when the estimator has no such argument.
        """
        params, _ = split_eval_metric(params)
        params = {**self._fixed_params, **with_default_seed(params)}
        accepted = self._get_model_class()().get_params()
        for key in ('learning_rate', self._seed_name):
            if key not in accepted:
                params.pop(key, None)
        return params

    def get_base_model(self, iterations: int, params: dict | None = None) -> Any:
        estimator = self._get_model_class()(**{**self._estimator_params(params), **self._iteration_params(iterations)})
        return self._scale(estimator) if self._scaled else estimator

    @staticmethod
    def _scale(estimator: Any, scaler: StandardScaler | None = None) -> ScaledPipeline:
        return ScaledPipeline([('scaler', scaler if scaler is not None else StandardScaler()),
                               (type(estimator).__name__.lower(), estimator)])

    def with_eval_metric(self, params: dict | None, metric: AccuracyMetric) -> dict:
        """
        The validation curve reports the metric (every trainer metric is supported).
        """
        return add_eval_metric(params, metric)

    def fit(self, X, y, iterations, params=None):
        self._check_numeric(X)
        self.model = self.get_base_model(iterations, params)
        with warnings.catch_warnings():
            # a fixed number of rounds is asked for, not convergence
            warnings.simplefilter('ignore', ConvergenceWarning)
            self.model.fit(X, y)
        self._loss_history = None
        self._fitted_iterations = int(iterations)
        self._store_importance_data(X, y)

    def train_until_optimal(self, train_X, validation_X, train_y, validation_y, params=None):
        self._check_numeric(train_X, validation_X)
        self._fitted_iterations = None
        _, metric = split_eval_metric(params)
        self.model = self.get_base_model(1, params)
        self.model.fit(train_X, train_y)
        self._best_iteration = 1
        if validation_X is not None and validation_y is not None:
            value = self._score(self.model, validation_X, validation_y, metric)
            self._loss_history = {'validation_0': {self._metric_name(metric): [value]}}
            self._store_importance_data(validation_X, validation_y)
        else:
            self._loss_history = None
            self._store_importance_data(train_X, train_y)

    def _check_numeric(self, *frames: Any) -> None:
        """
        :raises ValueError: for category columns, which these models can't split on (integer categories would pass as
            plain numbers): encode them in the pipeline.
        """
        for X in frames:
            if isinstance(X, DataFrame):
                categories = [str(column) for column in X.columns if isinstance(X[column].dtype, CategoricalDtype)]
                if categories:
                    raise ValueError(f"{type(self).__name__} can't take category columns, encode them as numbers in "
                                     f"the pipeline: {', '.join(categories)}")

    def _is_classifier(self) -> bool:
        return self.get_objective() == Objective.CLASSIFICATION

    @staticmethod
    def _metric_name(metric: Any) -> str:
        if metric is None:
            return 'loss'
        return getattr(metric, 'value', None) or metric.name

    @staticmethod
    def _higher_is_better(metric: Any) -> bool:
        return metric is not None and get_metric_direction(metric) == OptimizationDirection.MAXIMIZE

    def _score(self, model: Any, X: Any, y: Any, metric: Any) -> float:
        """
        The metric (or, without one, the log loss or squared error) of a model on the given rows.
        """
        if self._is_classifier() and (metric is None or needs_probabilities(metric)):
            probabilities = model.predict_proba(X)
            if metric is None:
                return float(log_loss(y, probabilities, labels=model.classes_))
            return float(score(metric, y, self._positive_class_proba(probabilities)))
        predictions = model.predict(X)
        if metric is None:
            return float(mean_squared_error(y, predictions))
        return float(score(metric, y, predictions))

    def _store_importance_data(self, X: Any, y: Any) -> None:
        self.importances = None
        self._importance_data = (X, y) if self._importance_kind == 'permutation' else None

    def _estimator(self) -> Any:
        return self.model.steps[-1][1] if isinstance(self.model, Pipeline) else self.model

    def predict(self, X: Any) -> np.ndarray:
        self._check_numeric(X)
        return np.asarray(self.model.predict(X))

    def predict_proba(self, X: Any) -> np.ndarray:
        if not self._is_classifier():
            raise NotImplementedError("predict_proba is not supported on regression models")
        self._check_numeric(X)
        return self._positive_class_proba(self.model.predict_proba(X))

    def get_best_iteration(self) -> int:
        if self._fitted_iterations is not None:
            return self._fitted_iterations
        return self._best_iteration

    def get_loss(self) -> dict[str, dict[str, list[float]]]:
        if self.model is None:
            raise ValueError("No model has been fitted")
        if self._loss_history is None:
            raise ValueError("No validation history: the model was fitted without validation rows")
        return self._loss_history

    def get_feature_importance(self, features) -> DataFrame:
        if self.model is None:
            raise ValueError("No model has been fitted")
        match self._importance_kind:
            case 'trees':
                importances = self._estimator().feature_importances_
            case 'coefficients':
                importances = np.abs(np.atleast_2d(self._estimator().coef_)).mean(axis=0)
            case _:
                if self.importances is None:
                    if self._importance_data is None:
                        raise ValueError("No data to compute importances from: fit the model again")
                    X, y = self._importance_data
                    self.importances = permutation_importance(self.model, X, y, random_state=0,
                                                              n_repeats=self.permutation_importance_repeats)
                # a negative permutation importance means "no contribution", which has no meaningful percentage
                importances = np.clip(self.importances.importances_mean, 0, None)
        return self._importance_frame(importances, features)


class IterativeSklearnBaseWrapper(SklearnBaseWrapper):
    """
    A scikit-learn estimator that grows in rounds (trees, epochs). Early stopping grows it in stages of _stage rounds
    on the training rows, scores each stage on the validation rows, and stops once early_stopping_rounds rounds have
    passed without improvement; the model kept is the one at the best stage.
    """

    _stage: int = 1
    _default_max_rounds: int = 1000

    def get_max_rounds(self, params: dict | None) -> int:
        return self.max_rounds if self.max_rounds is not None else self._default_max_rounds

    @abstractmethod
    def _start_growing(self, train_X: Any, train_y: Any, params: dict) -> Any:
        """Returns the state of a model about to grow on the training rows."""

    @abstractmethod
    def _grow(self, state: Any, rounds: int) -> Any:
        """Grows the model to the given number of rounds in total; returns a model that predicts raw rows."""

    def _keep(self, state: Any, model: Any) -> Any:
        """Returns what _finish needs to rebuild the model as it is now, the best so far."""
        return None

    @abstractmethod
    def _finish(self, state: Any, kept: Any, rounds: int) -> Any:
        """Returns the final model, at the best number of rounds."""

    def train_until_optimal(self, train_X, validation_X, train_y, validation_y, params=None):
        if validation_X is None or validation_y is None:
            raise ValueError(f"{type(self).__name__} needs validation rows to pick its number of rounds")
        self._check_numeric(train_X, validation_X)
        self._fitted_iterations = None
        params, metric = split_eval_metric(params)
        higher_is_better = self._higher_is_better(metric)
        patience = max(self.early_stopping_rounds, 1)
        max_rounds = self.get_max_rounds(params)

        state = self._start_growing(train_X, train_y, params)
        history, best_rounds, kept, rounds = [], 0, None, 0
        while rounds < max_rounds:
            rounds = min(rounds + self._stage, max_rounds)
            model = self._grow(state, rounds)
            value = self._score(model, validation_X, validation_y, metric)
            if not history or (value > max(history) if higher_is_better else value < min(history)):
                best_rounds, kept = rounds, self._keep(state, model)
            history.append(value)
            if rounds - best_rounds >= patience:
                break

        self.model = self._finish(state, kept, best_rounds)
        self._best_iteration = best_rounds
        self._loss_history = {'validation_0': {self._metric_name(metric): history}}
        self._store_importance_data(validation_X, validation_y)


class ForestBaseWrapper(IterativeSklearnBaseWrapper):
    """
    Random forests and extra trees: a round is a tree, grown in warm-started stages of 25.
    """

    _stage = 25
    _default_max_rounds = 1000
    _importance_kind = 'trees'

    def _iteration_params(self, iterations: int) -> dict:
        return {'n_estimators': max(int(iterations), 1)}

    def _start_growing(self, train_X, train_y, params):
        model = self._get_model_class()(**{**self._estimator_params(params), 'warm_start': True})
        return model, train_X, train_y

    def _grow(self, state, rounds):
        model, X, y = state
        model.set_params(n_estimators=rounds)
        model.fit(X, y)
        return model

    def _finish(self, state, kept, rounds):
        model = state[0]
        # the first trees are the model the best stage scored
        model.estimators_ = model.estimators_[:rounds]
        model.set_params(n_estimators=rounds, warm_start=False)
        return model

    def get_starter_params(self) -> dict:
        return {'min_samples_leaf': 1, 'n_jobs': -1, 'random_state': 0}

    def get_grid_space(self) -> list[dict]:
        return [
            {'recalibrate_iterations': True, 'max_depth': [None, 6, 10, 14, 20]},
            {'recalibrate_iterations': True, 'min_samples_leaf': [1, 2, 5, 10, 20]},
            {'recalibrate_iterations': True, 'max_features': [1.0, 0.3, 0.5, 0.7]},
        ]

    def get_bayesian_space(self) -> dict:
        return {
            'max_depth': hp.quniform('max_depth', 4, 20, 1),
            'min_samples_leaf': hp.quniform('min_samples_leaf', 1, 20, 1),
            'max_features': hp.uniform('max_features', 0.3, 1.0),
        }


class MLPBaseWrapper(IterativeSklearnBaseWrapper):
    """
    Multi-layer perceptrons on standardized inputs: a round is an epoch. The framework's learning rate is the initial
    one, and hidden_units with n_layers build the layer sizes unless hidden_layer_sizes is given.
    """

    _scaled = True
    _stage = 1
    _default_max_rounds = 500
    _default_learning_rate = 0.001

    def __init__(self, early_stopping_rounds: int = 20, max_rounds: int | None = None,
                 permutation_importance_repeats: int = 10):
        super().__init__(early_stopping_rounds=early_stopping_rounds, max_rounds=max_rounds,
                         permutation_importance_repeats=permutation_importance_repeats)

    def _estimator_params(self, params: dict | None) -> dict:
        params = dict(params or {})
        if isinstance(params.get('learning_rate'), (int, float)):
            params['learning_rate_init'] = params.pop('learning_rate')
        units, layers = params.pop('hidden_units', None), params.pop('n_layers', None)
        if 'hidden_layer_sizes' not in params and (units is not None or layers is not None):
            params['hidden_layer_sizes'] = (int(units or 100),) * int(layers or 1)
        return super()._estimator_params(params)

    def _iteration_params(self, iterations: int) -> dict:
        # exactly that many epochs: never stop for lack of improvement first
        iterations = max(int(iterations), 1)
        return {'max_iter': iterations, 'n_iter_no_change': iterations}

    def _start_growing(self, train_X, train_y, params):
        scaler = StandardScaler().fit(train_X)
        model = self._get_model_class()(**self._estimator_params(params))
        return model, scaler, scaler.transform(train_X), np.asarray(train_y)

    def _grow(self, state, rounds):
        model, scaler, X, y = state
        if self._is_classifier():
            model.partial_fit(X, y, classes=np.unique(y))
        else:
            model.partial_fit(X, y)
        return self._scale(model, scaler)

    def _keep(self, state, model):
        return copy.deepcopy(state[0])

    def _finish(self, state, kept, rounds):
        return self._scale(kept, state[1])

    def with_learning_rate(self, params: dict, learning_rate: float) -> dict:
        return {**(params or {}), 'learning_rate': learning_rate}

    def get_starter_params(self) -> dict:
        return {'hidden_units': 128, 'n_layers': 2, 'alpha': 1e-4, 'learning_rate': 0.001, 'random_state': 0}

    def get_grid_space(self) -> list[dict]:
        return [
            {'recalibrate_iterations': True, 'alpha': [1e-4, 1e-5, 1e-3, 1e-2, 1e-1]},
            {'recalibrate_iterations': True, 'hidden_layer_sizes': [(128, 128), (64,), (128,), (64, 64), (256, 128)]},
        ]

    def get_bayesian_space(self) -> dict:
        return {
            'hidden_units': hp.quniform('hidden_units', 32, 256, 32),
            'n_layers': hp.quniform('n_layers', 1, 3, 1),
            'alpha': hp.loguniform('alpha', np.log(1e-5), np.log(1e-1)),
        }
