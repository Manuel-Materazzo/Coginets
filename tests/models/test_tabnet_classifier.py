from pytorch_tabnet.tab_model import TabNetClassifier
from src.enums.accuracy_metric import AccuracyMetric
from src.enums.objective import Objective
from src.models.tabnet_classifier import TabNetClassifierWrapper
from tests.data_load import load_classification_data
from tests.models.tabnet_wrapper_tests import TabNetWrapperTests
from tests.models.model_wrapper_base import ModelWrapperBase


class TestTabnetClassifier(TabNetWrapperTests, ModelWrapperBase):

    eval_metric_cases = (
        (AccuracyMetric.AUC, 2, 'auc'),
        (AccuracyMetric.AUC, 3, 'logloss'),
        (AccuracyMetric.Accuracy, 2, 'accuracy'),
        (AccuracyMetric.Accuracy, 3, 'accuracy'),
        (AccuracyMetric.QWK, 2, 'auc'),
        (AccuracyMetric.QWK, 3, 'logloss'),
    )

    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = load_classification_data()
        cls.model = TabNetClassifierWrapper(early_stopping_rounds=1)
        cls.base_model = TabNetClassifier
        cls.objective = Objective.CLASSIFICATION

    def _validation_curve(self):
        return next(iter(self.model.get_loss()['0'].values())), True
