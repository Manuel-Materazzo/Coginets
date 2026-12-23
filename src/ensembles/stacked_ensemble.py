import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from pandas import DataFrame, Series
from sklearn.linear_model import LogisticRegression, Ridge

from src.ensembles.ensemble import EnsembleMember, Ensemble
from src.enums.objective import Objective
from src.utils.logger import log


class StackedEnsemble(Ensemble):
    """
    Combines the members with a meta-learner fitted on their out of fold predictions:
    Ridge for regression, LogisticRegression for binary classification.
    All members must share the same pipeline object (see Ensemble).
    """

    def __init__(self, members: list[EnsembleMember]):
        super().__init__(members)
        self.meta_learner: Ridge | LogisticRegression | None = None
        # maximum iterations of the meta-learner, None for the default
        self.trials: int | None = None

    def post_validation_callback(self, X: DataFrame, y: Series, oof_predictions: DataFrame):
        """
        Callback to train meta learner when done training. Do not call manually.
        :param oof_predictions:
        :param X:
        :param y:
        :return:
        """
        log.section("OOF Comparisons")
        log.table(oof_predictions)
        log.end_section()
        self._train_meta_learner(oof_predictions, y)

    def show_weights(self):
        """
        Shows ensemble weights
        :return:
        """

        if self.meta_learner is None:
            log.warning("Meta learner not trained. This probably means the validation was skipped or the callback is set incorrectly.")
            return

        # X is metafearures dataframe
        feature_names = self.oof_predictions.columns
        feature_importances = np.ravel(self.meta_learner.coef_)

        importance_df = DataFrame({'feature': feature_names, 'importance': feature_importances}).sort_values(
            by='importance', ascending=False)

        log.table(importance_df)
        # plot it!
        plt.figure(figsize=(12, 8))
        plt.xlabel('Coefficient')
        plt.ylabel('Model')
        sns.barplot(data=importance_df, x='importance', y='feature')
        plt.show()

    def _train_meta_learner(self, oof_predictions: DataFrame, y: Series):
        """
        Trains a meta-learner on the ensemble models predictions (meta-features).
        :param oof_predictions:
        :param y:
        :return:
        """
        self.meta_learner = self._fit_meta_learner(oof_predictions, y)

    def _fit_meta_learner(self, predictions: DataFrame, y: Series) -> Ridge | LogisticRegression:
        if self.objective == Objective.CLASSIFICATION:
            meta_learner = LogisticRegression(random_state=0, max_iter=self.trials or 1000)
        else:
            meta_learner = Ridge(alpha=0.1, random_state=0, max_iter=self.trials)
        return meta_learner.fit(predictions, y)

    def _is_combiner_fitted(self) -> bool:
        return self.meta_learner is not None

    def _combine(self, predictions: DataFrame) -> np.ndarray:
        return self._apply_meta_learner(self.meta_learner, predictions)

    def _fit_and_combine(self, fit_predictions: DataFrame, fit_y: Series, predictions: DataFrame) -> np.ndarray:
        return self._apply_meta_learner(self._fit_meta_learner(fit_predictions, fit_y), predictions)

    def _apply_meta_learner(self, meta_learner: Ridge | LogisticRegression, predictions: DataFrame) -> np.ndarray:
        if self.objective == Objective.CLASSIFICATION:
            return meta_learner.predict_proba(predictions)[:, 1]
        return meta_learner.predict(predictions)
