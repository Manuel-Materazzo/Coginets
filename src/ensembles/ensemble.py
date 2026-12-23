import copy
from typing import TypedDict

import numpy as np
from pandas import DataFrame, Index, Series

from src.ensembles.combiners import Combiner, cross_fitted_score
from src.enums.accuracy_metric import AccuracyMetric
from src.enums.objective import Objective
from src.enums.optimization_direction import OptimizationDirection, get_metric_direction
from src.hyperparameter_optimizers.hp_optimizer import HyperparameterOptimizer
from src.models.model_inference_wrapper import ModelInferenceWrapper
from src.models.model_wrapper import ModelWrapper
from src.trainers.trainer import Trainer
from src.utils.data_utils import data_fingerprint
from src.utils.logger import log
from src.utils.metrics import to_metric_output

EnsembleMember = TypedDict('EnsembleMember',
                           {'trainer': Trainer, 'params': dict | None, 'optimizer': HyperparameterOptimizer | None})

LeaderboardEntry = TypedDict('LeaderboardEntry',
                             {'model_name': str, 'member': int, 'accuracy': float, 'iterations': int})


class Ensemble(ModelInferenceWrapper):
    """
    Members plus a combiner, for regression and binary classification.

    All members must share the same pipeline object: predict receives data transformed once, by that pipeline,
    and feeds it to every model.

    All members must use the same validation folds. The ensemble is scored by cross-fitting its combiner over
    those folds (see validate_models_and_show_leaderboard).

    The metric is the one of the first member's trainer. For binary classification the members are combined
    through their positive class probabilities, and predict returns labels (threshold 0.5),
    or probabilities when the metric is AUC.
    """

    def __init__(self, members: list[EnsembleMember], combiner: Combiner):
        """
        :param combiner: fitted on the members' out of fold predictions by validate_models_and_show_leaderboard.
        """
        if len(members) == 0:
            raise ValueError("An ensemble needs at least one member")
        if any(member['trainer'].pipeline is not members[0]['trainer'].pipeline for member in members):
            raise ValueError("All ensemble members must share the same pipeline object: create one pipeline "
                             "and pass it to every trainer")
        if len({member['trainer'].model_wrapper.get_objective() for member in members}) > 1:
            raise ValueError("All ensemble members must have the same objective")

        self.members = members
        self.combiner = combiner
        self.accuracy_metric: AccuracyMetric = members[0]['trainer'].metric
        self.objective: Objective = members[0]['trainer'].model_wrapper.get_objective()
        self.classes: np.ndarray | None = None
        self.leaderboard: DataFrame | None = None
        self.iterations: list[int] = []
        self.oof_predictions: DataFrame | None = None
        self.models: list[ModelWrapper] = []
        # cross-fitted score of the combination, set by validate_models_and_show_leaderboard
        self.score: float | None = None
        self._validation_folds: list[Index] = []
        self._data_fingerprint: tuple | None = None

    def get_direction(self) -> OptimizationDirection:
        """
        Returns whether the ensemble metric has to be minimized or maximized.
        """
        return get_metric_direction(self.accuracy_metric)

    def validate_models_and_show_leaderboard(self, X: DataFrame, y: Series) -> float:
        """
        Trains each model of the ensemble and optimizes params if needed.
        Computes an individual model leaderboard, fits the combiner on all out of fold predictions,
        and returns the cross-fitted score of the ensemble: for each fold, a combiner fitted on the out of fold
        predictions of the other folds scores that fold; the fold scores are averaged, like the members' ones.
        The score is also stored in self.score. It is still optimistic when members were tuned on these folds.

        The members' results are reused as long as the method is called with the same data.
        :param X:
        :param y: must have a unique index.
        :return: the cross-fitted ensemble score, in the ensemble metric.
        :raises ValueError: if the members don't use the same validation folds, or the folds don't cover
            every row exactly once.
        """
        fingerprint = data_fingerprint(X, y)
        if self.leaderboard is None or fingerprint != self._data_fingerprint:
            self._validate_members(X, y)
            self._data_fingerprint = fingerprint

        # prints the leaderboard
        log.section("Leaderboard")
        log.table(self.leaderboard)
        log.end_section()

        # do the callback, in order to execute whatever post-processing is needed by child classes
        self.post_validation_callback(X, y, self.oof_predictions)

        self.score = self._cross_fitted_score(y)
        # the leaderboard is sorted best first
        log.result("Best single member", self.leaderboard['accuracy'].iloc[0])
        log.result("Mean of members", np.mean(self.leaderboard['accuracy']))
        log.result("Ensemble (cross-fitted) {}".format(self.accuracy_metric.value), self.score)

        return self.score

    def _cross_fitted_score(self, y: Series) -> float:
        """
        Scores each fold with a combiner fitted on the out of fold predictions of the other folds.
        """
        return cross_fitted_score(self.combiner, self.oof_predictions, y, self._validation_folds,
                                  self.accuracy_metric, self.objective, self.classes)

    def _get_validation_folds(self, X: DataFrame, y: Series) -> list[Index]:
        """
        Returns the row labels of every validation fold, after checking that all members use the same ones
        and that they cover every row exactly once.
        """
        reference: list[Index] = []
        for i, member in enumerate(self.members):
            trainer = member['trainer']
            name = trainer.get_model_name()
            if not hasattr(trainer, '_get_splits'):
                raise ValueError(f"{name} has no validation folds: ensembles need cross-validation trainers")
            folds = [val_y.index for _, _, _, val_y in trainer._get_splits(X, y)]
            rows = [row for fold in folds for row in fold]
            if len(rows) != len(y) or set(rows) != set(y.index):
                raise ValueError(f"The validation folds of member {i} ({name}) don't cover every row exactly once: "
                                 "ensembles need such cross-validation trainers, and cached trainers need "
                                 "the data they were created with")
            if i == 0:
                reference = folds
            elif {frozenset(fold) for fold in folds} != {frozenset(fold) for fold in reference}:
                raise ValueError(f"Member {i} ({name}) doesn't use the same validation folds as member 0: "
                                 "give all members the same splits (number of folds, grouping columns, "
                                 "splitter and seed)")
        return reference

    def _validate_members(self, X: DataFrame, y: Series):
        """
        Cross-validates every member, filling the leaderboard, the iterations and the out of fold predictions.
        """
        if not y.index.is_unique:
            raise ValueError("The index of y must be unique, to align the out of fold predictions with it")
        is_classification = self.objective == Objective.CLASSIFICATION
        if is_classification:
            classes = np.unique(y)
            if len(classes) > 2:
                raise NotImplementedError("Multiclass classification is not supported by ensembles, "
                                          "only regression and binary classification")
            self.classes = classes

        self.leaderboard = None
        self.score = None
        # checked before any tuning or training, to fail early
        self._validation_folds = self._get_validation_folds(X, y)
        leaderboard_list: list[LeaderboardEntry] = []
        iterations_list: list[int] = []
        oof_predictions = DataFrame(index=y.index)

        for i, member in enumerate(self.members):
            trainer = member['trainer']
            params = member['params']
            optimizer = member['optimizer']

            if self.accuracy_metric != trainer.metric:
                log.warning("Accuracy metric is different across trainers")

            with log.group(trainer.get_model_name()):

                # if we have an optimizer set and no params are provided, calculate optimal params
                if optimizer is not None and params is None:
                    log.info("No hyperparams provided, auto-optimizing...")
                    params = optimizer.tune(X, y, 0.03)
                    # save optimized params for later (full training)
                    member['params'] = params
                    log.success("Optimal hyperparams found")

                # train model
                accuracy, iterations, comparisons = trainer.validate_model(X, y, log_level=0, params=params,
                                                                           output_prediction_comparison=True)
                log.result("Accuracy", accuracy)
                log.result("Iterations", iterations)

            leaderboard_list.append(LeaderboardEntry(model_name=trainer.get_model_name(), member=i,
                                                     accuracy=accuracy, iterations=iterations))
            iterations_list.append(iterations)

            column = 'probabilities' if is_classification else 'predictions'
            member_predictions = comparisons[column].reindex(y.index)
            if member_predictions.isna().any():
                raise ValueError(f"{trainer.get_model_name()} has no out of fold prediction for some rows: "
                                 "ensembles need cross-validation trainers")
            oof_predictions[self._member_column(i)] = member_predictions

        self.oof_predictions = oof_predictions
        self.iterations = iterations_list
        self.leaderboard = DataFrame.from_records(leaderboard_list).sort_values(
            'accuracy', ascending=self.get_direction() == OptimizationDirection.MINIMIZE)

    def train(self, X: DataFrame, y: Series) -> ModelInferenceWrapper:
        """
        Trains each model of the ensemble on the whole data.
        :param X:
        :param y:
        :return:
        """

        if self.leaderboard is None:
            log.info("Evaluating and optimizing models...")
            self.validate_models_and_show_leaderboard(X, y)

        self.models = []
        models: list[ModelWrapper] = []
        for member, iterations in zip(self.members, self.iterations):
            trainer = member['trainer']

            log.info("Training {}...".format(trainer.get_model_name()))

            model, _ = trainer.train_model(X, y, iterations=iterations, params=member['params'])
            # the trainer keeps reusing its own wrapper
            models.append(copy.deepcopy(model))
        self.models = models

        return self

    def predict(self, X: DataFrame) -> np.ndarray:
        """
        Predicts the target for the given input data.
        :param X: data already transformed by the members' pipeline.
        :return: values for regression; for binary classification labels, or probabilities if the metric judges
            probabilities (AUC, log loss).
        """
        return self._to_metric_output(self._combine_models(X))

    def predict_proba(self, X: DataFrame) -> np.ndarray:
        """
        Predicts the positive class probability for the given input data (binary classification only).
        :param X: data already transformed by the members' pipeline.
        :return:
        """
        if self.objective != Objective.CLASSIFICATION:
            raise NotImplementedError("predict_proba is only available for classification")
        return self._combine_models(X)

    def _combine_models(self, X: DataFrame) -> np.ndarray:
        if len(self.models) == 0:
            raise RuntimeError("No models trained, use train() first")
        if not self._is_combiner_fitted():
            raise RuntimeError("The ensemble was not validated, use validate_models_and_show_leaderboard() first")

        predict = 'predict_proba' if self.objective == Objective.CLASSIFICATION else 'predict'
        predictions = DataFrame({self._member_column(i): getattr(model, predict)(X)
                                 for i, model in enumerate(self.models)})
        return self._combine(predictions)

    def _to_metric_output(self, predictions: np.ndarray) -> np.ndarray:
        """
        Turns combined probabilities into labels when the metric needs labels; other predictions are unchanged.
        """
        return to_metric_output(predictions, self.accuracy_metric, self.objective, self.classes)

    def _member_column(self, index: int) -> str:
        return f"{self.members[index]['trainer'].get_model_name()}_{index}"

    def show_weights(self) -> None:
        """
        Shows what the combiner learned: the weights, or the meta-learner's coefficients.
        """
        self.combiner.show()

    def _is_combiner_fitted(self) -> bool:
        return self.combiner.is_fitted()

    def _combine(self, predictions: DataFrame) -> np.ndarray:
        """
        Combines the members' predictions (one column per member) into a single array.
        :param predictions: values for regression, positive class probabilities for classification.
        """
        return self.combiner.combine(predictions)

    def _fit_and_combine(self, fit_predictions: DataFrame, fit_y: Series, predictions: DataFrame) -> np.ndarray:
        """
        Fits a fresh combiner on some out of fold predictions and combines other ones with it,
        leaving the ensemble's own combiner untouched.
        """
        return self.combiner.fresh().fit(fit_predictions, fit_y, self.accuracy_metric, self.objective,
                                         self.classes).combine(predictions)

    def post_validation_callback(self, X: DataFrame, y: Series, oof_predictions: DataFrame):
        """
        Fits the combiner on the out of fold predictions, when done validating. Do not call manually.
        """
        self.combiner.fit(oof_predictions, y, self.accuracy_metric, self.objective, self.classes)
