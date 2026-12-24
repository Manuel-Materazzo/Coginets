from sklearn.pipeline import Pipeline

from src.enums.accuracy_metric import AccuracyMetric
from src.enums.objective import Objective
from src.models.linear_classifier import LinearClassifierWrapper
from tests.data_load import load_classification_data
from tests.models.model_wrapper_base import ModelWrapperBase


class TestLinearClassifier(ModelWrapperBase):

    contract_v2 = True

    eval_metric_cases = (
        (AccuracyMetric.AUC, 2, 'AUC'),
        (AccuracyMetric.AUC, 3, 'AUC'),
        (AccuracyMetric.Accuracy, 3, 'accuracy'),
    )

    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = load_classification_data()
        cls.model = LinearClassifierWrapper(early_stopping_rounds=1)
        cls.base_model = Pipeline
        cls.objective = Objective.CLASSIFICATION

    def _seed_of(self, model):
        return model.steps[-1][1].get_params()[self.seed_name]

    def _validation_curve(self):
        name, values = next(iter(self.model.get_loss()['validation_0'].items()))
        return values, name in ('AUC', 'accuracy')
