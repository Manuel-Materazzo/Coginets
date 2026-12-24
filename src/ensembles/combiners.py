"""
Combiners turn the members' predictions (one column per member) into one prediction. They are fitted on out of fold
predictions, and know nothing of the members, so they can combine any predictions: of an ensemble, or of saved runs.
"""
from abc import ABC, abstractmethod
from functools import partial
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import optuna
import seaborn as sns
from pandas import DataFrame, Index, Series
from sklearn.linear_model import LogisticRegression, Ridge

from src.enums.accuracy_metric import AccuracyMetric
from src.enums.objective import Objective
from src.enums.optimization_direction import OptimizationDirection, get_metric_direction
from src.utils.logger import log
from src.utils.metrics import Metric, score, to_metric_output


class Combiner(ABC):
    """
    Combines the members' predictions: values for regression, positive class probabilities for binary
    classification.
    """

    @abstractmethod
    def fit(self, predictions: DataFrame, y: Series, metric: Metric, objective: Objective,
            classes: np.ndarray | None) -> 'Combiner':
        """
        Fits the combiner on out of fold predictions.
        :param predictions: one column per member, with the same row order as y.
        :param classes: sorted class labels (classification only).
        :return: self.
        """

    @abstractmethod
    def combine(self, predictions: DataFrame) -> np.ndarray:
        """
        Combines predictions with the same columns as the fitted ones.
        :raises RuntimeError: if the combiner is not fitted.
        """

    @abstractmethod
    def fresh(self) -> 'Combiner':
        """
        Returns an unfitted copy with the same settings.
        """

    @abstractmethod
    def is_fitted(self) -> bool:
        """
        Whether fit was called.
        """

    @abstractmethod
    def show(self) -> None:
        """
        Logs and plots what the fitted combiner learned.
        """

    def _check_fitted(self) -> None:
        if not self.is_fitted():
            raise RuntimeError(f"{type(self).__name__} is not fitted, use fit() first")


class WeightedCombiner(Combiner):
    """
    A weighted average, with weights (summing to 1) that score best on the out of fold predictions. The search is
    seeded, starts from the equal weights and from each member alone, and runs `trials` trials.
    """

    def __init__(self, trials: int = 1000, distributed: bool = False, seed: int = 0):
        """
        :param distributed: run the weight search in parallel processes with optuna_distributed.
            Parallel trials finish in any order, so the weights are no longer reproducible.
            optuna_distributed does not support this on Windows without a Dask client.
        """
        self.trials = trials
        self.distributed = distributed
        self.seed = seed

    def fit(self, predictions: DataFrame, y: Series, metric: Metric, objective: Objective,
            classes: np.ndarray | None) -> 'WeightedCombiner':
        self._metric, self._objective_type, self._classes = metric, objective, classes
        columns = predictions.columns
        if len(columns) == 1:
            self.weights_ = Series(1.0, index=columns)
            return self
        predictions_array = [predictions[column].values for column in columns]
        weights = np.array(self._optuna_weight_study(y, predictions_array), dtype=float)
        self.weights_ = Series(weights / weights.sum(), index=columns)
        return self

    def combine(self, predictions: DataFrame) -> np.ndarray:
        self._check_fitted()
        return np.average(predictions[self.weights_.index].to_numpy(), axis=1, weights=self.weights_)

    def fresh(self) -> 'WeightedCombiner':
        return WeightedCombiner(trials=self.trials, distributed=self.distributed, seed=self.seed)

    def is_fitted(self) -> bool:
        return hasattr(self, 'weights_')

    def show(self) -> None:
        _show_weights(self)

    def _optuna_weight_study(self, real_values: Series, predictions_array: list) -> list:
        optuna.logging.set_verbosity(optuna.logging.ERROR)
        sampler = optuna.samplers.CmaEsSampler(seed=self.seed)
        direction = 'minimize' if get_metric_direction(self._metric) == OptimizationDirection.MINIMIZE \
            else 'maximize'
        study = optuna.create_study(sampler=sampler, study_name="OptWeights", direction=direction)
        if self.distributed:
            import optuna_distributed
            optuna_distributed.config.disable_logging()
            study = optuna_distributed.from_study(study)
        members = range(len(predictions_array))
        study.enqueue_trial({f"weight{n}": 1.0 for n in members})
        for best in members:
            study.enqueue_trial({f"weight{n}": 1.0 if n == best else 1e-14 for n in members})
        objective = partial(self._objective, real_values=real_values, predictions_array=predictions_array)
        study.optimize(objective, n_trials=self.trials, n_jobs=-1 if self.distributed else 1)
        return [study.best_params[f"weight{n}"] for n in members]

    def _objective(self, trial: Any, real_values: Series, predictions_array: list) -> float:
        weights = [trial.suggest_float(f"weight{n}", 1e-14, 1) for n in range(len(predictions_array))]
        predictions = np.average(np.array(predictions_array).T, axis=1, weights=weights)
        return score(self._metric, real_values,
                     to_metric_output(predictions, self._metric, self._objective_type, self._classes))


def _show_weights(combiner: Combiner) -> None:
    if not combiner.is_fitted():
        log.warning("Weights are still not optimized: validate the ensemble first")
        return
    log.table(combiner.weights_.rename('weight').to_frame())
    plt.pie(combiner.weights_, labels=combiner.weights_.index, autopct="%.0f%%")
    plt.title('Ensemble weights')
    plt.show()


class HillClimbingCombiner(Combiner):
    """
    Caruana's ensemble selection: starts from the best single member, then repeatedly adds the member (again, if it
    is already in) whose inclusion improves the metric of the average most, and stops when no addition improves it.
    A member's weight is the share of the picks it got, so members that never help get 0.
    """

    def __init__(self, max_iterations: int = 100):
        """
        :param max_iterations: most additions after the first member.
        """
        self.max_iterations = max_iterations

    def fit(self, predictions: DataFrame, y: Series, metric: Metric, objective: Objective,
            classes: np.ndarray | None) -> 'HillClimbingCombiner':
        values = predictions.to_numpy(dtype=float)
        higher_is_better = get_metric_direction(metric) == OptimizationDirection.MAXIMIZE

        def evaluate(counts: np.ndarray) -> float:
            average = values @ counts / counts.sum()
            return score(metric, y, to_metric_output(average, metric, objective, classes))

        def better(a: float, b: float) -> bool:
            return a > b if higher_is_better else a < b

        singles = [evaluate(np.eye(len(predictions.columns))[member]) for member in range(len(predictions.columns))]
        first = int(np.argmax(singles) if higher_is_better else np.argmin(singles))
        counts = np.zeros(len(predictions.columns))
        counts[first] = 1
        current = singles[first]
        for _ in range(self.max_iterations):
            candidates = [evaluate(counts + np.eye(len(counts))[member]) for member in range(len(counts))]
            best = int(np.argmax(candidates) if higher_is_better else np.argmin(candidates))
            if not better(candidates[best], current):
                break
            counts[best] += 1
            current = candidates[best]
        self.weights_ = Series(counts / counts.sum(), index=predictions.columns)
        return self

    def combine(self, predictions: DataFrame) -> np.ndarray:
        self._check_fitted()
        return np.average(predictions[self.weights_.index].to_numpy(), axis=1, weights=self.weights_)

    def fresh(self) -> 'HillClimbingCombiner':
        return HillClimbingCombiner(max_iterations=self.max_iterations)

    def is_fitted(self) -> bool:
        return hasattr(self, 'weights_')

    def show(self) -> None:
        _show_weights(self)


class RankAverageCombiner(Combiner):
    """
    For AUC, which only orders the rows: each member's prediction becomes its percentile among that member's out of
    fold predictions (the share of them it reaches or exceeds), and the percentiles are averaged. Because the
    reference is fixed at fit, a row gets the same value alone as in a batch. The result ranks rows; it is not a
    calibrated probability.
    """

    def __init__(self, weights: list[float] | None = None):
        """
        :param weights: one per member, in the order of the prediction columns; None for equal weights.
        """
        self.weights = weights

    def fit(self, predictions: DataFrame, y: Series, metric: Metric, objective: Objective,
            classes: np.ndarray | None) -> 'RankAverageCombiner':
        if metric != AccuracyMetric.AUC:
            raise ValueError(f"Rank averaging only suits AUC, which judges the order of the rows, not {metric}")
        if self.weights is not None and len(self.weights) != len(predictions.columns):
            raise ValueError(f"{len(self.weights)} weights for {len(predictions.columns)} members")
        self.reference_ = {column: np.sort(predictions[column].to_numpy(dtype=float))
                           for column in predictions.columns}
        return self

    def combine(self, predictions: DataFrame) -> np.ndarray:
        self._check_fitted()
        percentiles = np.column_stack([
            np.searchsorted(reference, predictions[column].to_numpy(dtype=float), side='right') / len(reference)
            for column, reference in self.reference_.items()])
        return np.average(percentiles, axis=1, weights=self.weights)

    def fresh(self) -> 'RankAverageCombiner':
        return RankAverageCombiner(weights=self.weights)

    def is_fitted(self) -> bool:
        return hasattr(self, 'reference_')

    def show(self) -> None:
        if not self.is_fitted():
            log.warning("Rank average not fitted: validate the ensemble first")
            return
        weights = self.weights if self.weights is not None else [1.0] * len(self.reference_)
        weights = Series(weights, index=list(self.reference_), dtype=float)
        log.table((weights / weights.sum()).rename('weight').to_frame())


class StackingCombiner(Combiner):
    """
    A meta-learner fitted on the out of fold predictions: Ridge for regression, LogisticRegression for binary
    classification.
    """

    def __init__(self, max_iter: int | None = None):
        """
        :param max_iter: maximum iterations of the meta-learner, None for its default (1000 for the logistic
            regression).
        """
        self.max_iter = max_iter

    def fit(self, predictions: DataFrame, y: Series, metric: Metric, objective: Objective,
            classes: np.ndarray | None) -> 'StackingCombiner':
        self._objective_type = objective
        if objective == Objective.CLASSIFICATION:
            meta_learner = LogisticRegression(random_state=0, max_iter=self.max_iter or 1000)
        else:
            meta_learner = Ridge(alpha=0.1, random_state=0, max_iter=self.max_iter)
        self.meta_learner_ = meta_learner.fit(predictions, y)
        self.columns_ = list(predictions.columns)
        return self

    def combine(self, predictions: DataFrame) -> np.ndarray:
        self._check_fitted()
        if self._objective_type == Objective.CLASSIFICATION:
            return self.meta_learner_.predict_proba(predictions[self.columns_])[:, 1]
        return self.meta_learner_.predict(predictions[self.columns_])

    def fresh(self) -> 'StackingCombiner':
        return StackingCombiner(max_iter=self.max_iter)

    def is_fitted(self) -> bool:
        return hasattr(self, 'meta_learner_')

    def show(self) -> None:
        if not self.is_fitted():
            log.warning("Meta learner not trained: validate the ensemble first")
            return
        importance = DataFrame({'feature': self.columns_, 'importance': np.ravel(self.meta_learner_.coef_)}) \
            .sort_values(by='importance', ascending=False)
        log.table(importance)
        plt.figure(figsize=(12, 8))
        plt.xlabel('Coefficient')
        plt.ylabel('Model')
        sns.barplot(data=importance, x='importance', y='feature')
        plt.show()


def cross_fitted_score(combiner: Combiner, predictions: DataFrame, y: Series, folds: list[Index], metric: Metric,
                       objective: Objective, classes: np.ndarray | None) -> float:
    """
    Scores each fold with a fresh copy of the combiner fitted on the predictions of the other folds, and averages
    the fold scores, like the members' ones.
    :param folds: the row labels of every validation fold.
    """
    scores = []
    for fold in folds:
        held_out = y.index.isin(fold)
        fitted = combiner.fresh().fit(predictions[~held_out], y[~held_out], metric, objective, classes)
        combined = fitted.combine(predictions[held_out])
        scores.append(score(metric, y[held_out], to_metric_output(combined, metric, objective, classes)))
    return float(np.mean(scores))
