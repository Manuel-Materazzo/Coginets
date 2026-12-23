from sklearn.ensemble import HistGradientBoostingClassifier

from src.enums.accuracy_metric import AccuracyMetric
from src.enums.objective import Objective
from src.models.hgb_classifier import HGBClassifierWrapper
from tests.data_load import load_classification_data
from tests.models.hgb_wrapper_tests import HGBWrapperTests
from tests.models.model_wrapper_base import ModelWrapperBase


class TestHgbCatboostClassifier(HGBWrapperTests, ModelWrapperBase):

    eval_metric_cases = (
        (AccuracyMetric.AUC, 2, 'AUC'),
        (AccuracyMetric.AUC, 3, 'AUC'),
        (AccuracyMetric.Accuracy, 2, 'accuracy'),
        (AccuracyMetric.Accuracy, 3, 'accuracy'),
        (AccuracyMetric.QWK, 2, 'QWK'),
        (AccuracyMetric.QWK, 3, 'QWK'),
    )

    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = load_classification_data()
        cls.model = HGBClassifierWrapper(early_stopping_rounds=1, permutation_importance_repeats=2)
        cls.base_model = HistGradientBoostingClassifier
        cls.objective = Objective.CLASSIFICATION
