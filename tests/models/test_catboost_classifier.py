from catboost import CatBoostClassifier

from src.enums.accuracy_metric import AccuracyMetric
from src.enums.objective import Objective
from src.models.catboost_classifier import CatBoostClassifierWrapper
from tests.data_load import load_classification_data
from tests.models.model_wrapper_base import ModelWrapperBase


class TestCatboostClassifier(ModelWrapperBase):

    contract_v2 = True

    eval_metric_cases = (
        (AccuracyMetric.AUC, 2, 'AUC'),
        (AccuracyMetric.AUC, 3, 'AUC:type=Mu'),
        (AccuracyMetric.Accuracy, 2, 'Accuracy'),
        (AccuracyMetric.Accuracy, 3, 'Accuracy'),
        (AccuracyMetric.QWK, 2, 'WKappa'),
        (AccuracyMetric.QWK, 3, 'WKappa'),
        (AccuracyMetric.LogLoss, 2, 'Logloss'),
        (AccuracyMetric.F1, 2, 'F1'),
    )

    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = load_classification_data()
        cls.model = CatBoostClassifierWrapper(early_stopping_rounds=1)
        cls.base_model = CatBoostClassifier
        cls.objective = Objective.CLASSIFICATION

    def _validation_curve(self):
        return next(iter(self.model.get_loss()['validation'].values())), False
