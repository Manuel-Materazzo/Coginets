from sklearn.ensemble import ExtraTreesClassifier

from src.enums.accuracy_metric import AccuracyMetric
from src.enums.objective import Objective
from src.models.extra_trees_classifier import ExtraTreesClassifierWrapper
from tests.data_load import load_classification_data
from tests.models.model_wrapper_base import ModelWrapperBase


class TestExtraTreesClassifier(ModelWrapperBase):

    contract_v2 = True

    eval_metric_cases = (
        (AccuracyMetric.AUC, 2, 'AUC'),
        (AccuracyMetric.AUC, 3, 'AUC'),
        (AccuracyMetric.Accuracy, 3, 'accuracy'),
    )

    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = load_classification_data()
        cls.model = ExtraTreesClassifierWrapper(early_stopping_rounds=1)
        cls.base_model = ExtraTreesClassifier
        cls.objective = Objective.CLASSIFICATION
