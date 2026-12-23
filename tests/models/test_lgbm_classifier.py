from lightgbm import LGBMClassifier

from src.enums.accuracy_metric import AccuracyMetric
from src.enums.objective import Objective
from src.models.lgbm_classifier import LGBMClassifierWrapper
from tests.data_load import load_classification_data
from tests.models.model_wrapper_base import ModelWrapperBase


class TestLgbmCatboostClassifier(ModelWrapperBase):

    contract_v2 = True

    eval_metric_cases = (
        (AccuracyMetric.AUC, 2, 'auc'),
        (AccuracyMetric.AUC, 3, 'auc_mu'),
        (AccuracyMetric.Accuracy, 2, 'binary_error'),
        (AccuracyMetric.Accuracy, 3, 'multi_error'),
        (AccuracyMetric.QWK, 2, 'binary_logloss'),
        (AccuracyMetric.QWK, 3, 'multi_logloss'),
        (AccuracyMetric.LogLoss, 2, 'binary_logloss'),
    )

    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = load_classification_data()
        cls.model = LGBMClassifierWrapper(early_stopping_rounds=1)
        cls.base_model = LGBMClassifier
        cls.objective = Objective.CLASSIFICATION

    def _validation_curve(self):
        return next(iter(self.model.get_loss()['valid_0'].values())), False
