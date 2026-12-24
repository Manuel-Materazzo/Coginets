from sklearn.pipeline import Pipeline

from src.enums.accuracy_metric import AccuracyMetric
from src.enums.objective import Objective
from src.models.knn_classifier import KNNClassifierWrapper
from tests.data_load import load_classification_data
from tests.models.model_wrapper_base import ModelWrapperBase


class TestKNNClassifier(ModelWrapperBase):

    contract_v2 = True

    eval_metric_cases = (
        (AccuracyMetric.AUC, 2, 'AUC'),
        (AccuracyMetric.AUC, 3, 'AUC'),
        (AccuracyMetric.Accuracy, 3, 'accuracy'),
    )

    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = load_classification_data()
        cls.model = KNNClassifierWrapper(early_stopping_rounds=1, permutation_importance_repeats=2)
        cls.base_model = Pipeline
        cls.objective = Objective.CLASSIFICATION

    def _seed_of(self, model):
        return model.steps[-1][1].get_params()[self.seed_name]

    def test_user_seed_survives(self):
        self.skipTest("kNN has no seed")

    def _validation_curve(self):
        name, values = next(iter(self.model.get_loss()['validation_0'].items()))
        return values, name in ('AUC', 'accuracy')
