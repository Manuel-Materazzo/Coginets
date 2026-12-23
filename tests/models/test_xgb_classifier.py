from xgboost import XGBClassifier

from src.enums.accuracy_metric import AccuracyMetric
from src.enums.objective import Objective
from src.models.xgb_classifier import XGBClassifierWrapper
from tests.data_load import load_classification_data
from tests.models.model_wrapper_base import ModelWrapperBase


class TestXGBClassifier(ModelWrapperBase):

    contract_v2 = True

    eval_metric_cases = (
        (AccuracyMetric.AUC, 2, 'auc'),
        (AccuracyMetric.AUC, 3, 'auc'),
        (AccuracyMetric.Accuracy, 2, 'error'),
        (AccuracyMetric.Accuracy, 3, 'merror'),
        (AccuracyMetric.QWK, 2, 'logloss'),
        (AccuracyMetric.QWK, 3, 'mlogloss'),
        (AccuracyMetric.LogLoss, 2, 'logloss'),
        (AccuracyMetric.LogLoss, 3, 'mlogloss'),
    )

    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = load_classification_data()
        cls.model = XGBClassifierWrapper(early_stopping_rounds=1)
        cls.base_model = XGBClassifier
        cls.objective = Objective.CLASSIFICATION

    def _validation_curve(self):
        metric, values = next(iter(self.model.get_loss()['validation_0'].items()))
        return values, metric == 'auc'
