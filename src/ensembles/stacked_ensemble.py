from pandas import DataFrame, Series
from sklearn.linear_model import LogisticRegression, Ridge

from src.ensembles.combiners import StackingCombiner
from src.ensembles.ensemble import Ensemble, EnsembleMember
from src.utils.logger import log


class StackedEnsemble(Ensemble):
    """
    Combines the members with a meta-learner fitted on their out of fold predictions:
    Ridge for regression, LogisticRegression for binary classification (see StackingCombiner).
    All members must share the same pipeline object (see Ensemble).
    """

    def __init__(self, members: list[EnsembleMember]):
        super().__init__(members, StackingCombiner())

    @property
    def trials(self) -> int | None:
        """
        Maximum iterations of the meta-learner, None for the default.
        """
        return self.combiner.max_iter

    @trials.setter
    def trials(self, value: int | None) -> None:
        self.combiner.max_iter = value

    @property
    def meta_learner(self) -> Ridge | LogisticRegression | None:
        """
        The fitted meta-learner, or None before validation.
        """
        return getattr(self.combiner, 'meta_learner_', None)

    def post_validation_callback(self, X: DataFrame, y: Series, oof_predictions: DataFrame):
        log.section("OOF Comparisons")
        log.table(oof_predictions)
        log.end_section()
        super().post_validation_callback(X, y, oof_predictions)
