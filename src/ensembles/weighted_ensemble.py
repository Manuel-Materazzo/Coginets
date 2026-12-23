import optuna
import numpy as np
import matplotlib.pyplot as plt
from functools import partial
from typing import Any
from pandas import DataFrame, Series

from src.ensembles.ensemble import EnsembleMember, Ensemble
from src.enums.optimization_direction import OptimizationDirection
from src.utils.logger import log


class WeightedEnsemble(Ensemble):
    """
    Combines the members with a weighted average, with weights (summing to 1) optimized on their out of fold
    predictions. The search is seeded and runs self.trials trials, once on all rows and once per fold
    for the cross-fitted score.
    All members must share the same pipeline object (see Ensemble).
    """

    def __init__(self, members: list[EnsembleMember], distributed: bool = False):
        """
        :param distributed: run the weight search in parallel processes with optuna_distributed.
            Parallel trials finish in any order, so the weights are no longer reproducible.
            optuna_distributed does not support this on Windows without a Dask client.
        """
        super().__init__(members)
        self.distributed = distributed
        self.trials = 1000

    def post_validation_callback(self, X: DataFrame, y: Series, oof_predictions: DataFrame):
        """
        Callback to optimize weights when done training. Do not call manually.
        :param oof_predictions:
        :param X:
        :param y:
        :return:
        """
        log.info("Optimizing ensemble weights...")
        self._optimize_weights(oof_predictions, y)

    def show_weights(self):
        """
        Shows ensemble weights
        :return:
        """

        if self.weights is None:
            log.warning("Weights are still not optimized. This probably means the validation was skipped or the callback is set incorrectly.")
            return

        # Pie chart
        plt.pie(self.weights, labels=self.weights.index, autopct="%.0f%%")
        plt.title('Ensemble weights')
        plt.show()

    def _optimize_weights(self, oof_predictions: DataFrame, y: Series):
        """
        Stores the ensemble weights that score best on the out of fold predictions.
        :param oof_predictions: one column per member, with the same row order as y.
        :param y:
        :return:
        """
        self.weights: Series = self._search_weights(oof_predictions, y)

    def _search_weights(self, predictions: DataFrame, y: Series) -> Series:
        """
        Returns the best weights found for these predictions, normalized to sum to 1.
        """
        model_names = predictions.columns
        if len(model_names) == 1:
            return Series(1.0, index=model_names)

        predictions_array = [predictions[col].values for col in model_names]
        weights = np.array(self._optuna_weight_study(y, predictions_array), dtype=float)
        return Series(weights / weights.sum(), index=model_names)

    def _optuna_weight_study(self, real_values: Series, predictions_array: list) -> list:
        """
        Uses Optuna to optimize the weights of the ensemble and returns them.
        :param real_values:
        :param predictions_array:
        :return:
        """
        # set log level
        optuna.logging.set_verbosity(optuna.logging.ERROR)
        # create a study
        sampler = optuna.samplers.CmaEsSampler(seed=0)
        direction = 'minimize' if self.get_direction() == OptimizationDirection.MINIMIZE else 'maximize'
        study = optuna.create_study(sampler=sampler, study_name="OptWeights", direction=direction)
        if self.distributed:
            import optuna_distributed
            optuna_distributed.config.disable_logging()
            study = optuna_distributed.from_study(study)
        # start from the equal weights and from each member alone
        members = range(len(predictions_array))
        study.enqueue_trial({f"weight{n}": 1.0 for n in members})
        for best in members:
            study.enqueue_trial({f"weight{n}": 1.0 if n == best else 1e-14 for n in members})
        # define an objective and start the study
        objective_partial = partial(self._objective, real_values=real_values, predictions_array=predictions_array)
        study.optimize(objective_partial, n_trials=self.trials,
                       n_jobs=-1 if self.distributed else 1)
        # get weights
        return [study.best_params[f"weight{n}"] for n in range(len(predictions_array))]

    def _objective(self, trial: Any, real_values: Series, predictions_array: list) -> float:
        """
        Optimization objective for optuna.
        :param trial:
        :param real_values:
        :param predictions_array:
        :return:
        """
        # Define the weights for the predictions from each model
        weights = [trial.suggest_float(f"weight{n}", 1e-14, 1) for n in range(len(predictions_array))]

        # Calculate the weighted prediction
        predictions = np.average(np.array(predictions_array).T, axis=1, weights=weights)

        # Calculate the score for the weighted prediction
        return self.members[0]['trainer'].calculate_accuracy(self._to_metric_output(predictions), real_values)

    def _is_combiner_fitted(self) -> bool:
        return self.weights is not None

    def _combine(self, predictions: DataFrame) -> np.ndarray:
        return np.average(predictions.to_numpy(), axis=1, weights=self.weights)

    def _fit_and_combine(self, fit_predictions: DataFrame, fit_y: Series, predictions: DataFrame) -> np.ndarray:
        weights = self._search_weights(fit_predictions, fit_y)
        return np.average(predictions.to_numpy(), axis=1, weights=weights)
