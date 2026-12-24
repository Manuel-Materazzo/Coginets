from sklearn.ensemble import RandomForestClassifier

from src.enums.accuracy_metric import AccuracyMetric
from src.enums.objective import Objective
from src.models.random_forest_classifier import RandomForestClassifierWrapper
from tests.data_load import load_classification_data
from tests.models.model_wrapper_base import ModelWrapperBase


class TestRandomForestClassifier(ModelWrapperBase):

    contract_v2 = True

    eval_metric_cases = (
        (AccuracyMetric.AUC, 2, 'AUC'),
        (AccuracyMetric.AUC, 3, 'AUC'),
        (AccuracyMetric.Accuracy, 3, 'accuracy'),
    )

    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = load_classification_data()
        cls.model = RandomForestClassifierWrapper(early_stopping_rounds=1)
        cls.base_model = RandomForestClassifier
        cls.objective = Objective.CLASSIFICATION
