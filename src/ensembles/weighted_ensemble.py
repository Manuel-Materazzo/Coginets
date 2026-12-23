from pandas import DataFrame, Series

from src.ensembles.combiners import WeightedCombiner
from src.ensembles.ensemble import Ensemble, EnsembleMember
from src.utils.logger import log


class WeightedEnsemble(Ensemble):
    """
    Combines the members with a weighted average, with weights (summing to 1) optimized on their out of fold
    predictions (see WeightedCombiner). The search is seeded and runs self.trials trials, once on all rows and once
    per fold for the cross-fitted score.
    All members must share the same pipeline object (see Ensemble).
    """

    def __init__(self, members: list[EnsembleMember], distributed: bool = False):
        """
        :param distributed: run the weight search in parallel processes with optuna_distributed.
            Parallel trials finish in any order, so the weights are no longer reproducible.
            optuna_distributed does not support this on Windows without a Dask client.
        """
        super().__init__(members, WeightedCombiner(distributed=distributed))

    @property
    def trials(self) -> int:
        return self.combiner.trials

    @trials.setter
    def trials(self, value: int) -> None:
        self.combiner.trials = value

    @property
    def distributed(self) -> bool:
        return self.combiner.distributed

    @distributed.setter
    def distributed(self, value: bool) -> None:
        self.combiner.distributed = value

    @property
    def weights(self) -> Series | None:
        """
        The fitted weights, one per member column, or None before validation.
        """
        return getattr(self.combiner, 'weights_', None)

    def post_validation_callback(self, X: DataFrame, y: Series, oof_predictions: DataFrame):
        log.info("Optimizing ensemble weights...")
        super().post_validation_callback(X, y, oof_predictions)
