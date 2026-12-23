import unittest
import importlib
import pkgutil
from unittest import mock

import matplotlib.pyplot as plt

import src.models as models

from src.pipelines.housing_prices_competition_dt_pipeline import HousingPricesCompetitionDTPipeline
from src.trainers.cached_accurate_cross_trainer import CachedAccurateCrossTrainer
from tests.data_load import load_regression_data
from tests.dynamic_modules import get_local_classes


class EnsembleBase(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.ensemble = None

    def setUp(self):
        plt.switch_backend('Agg')
        show = mock.patch.object(plt, 'show')
        show.start()
        self.addCleanup(show.stop)

    def tearDown(self):
        plt.close('all')

    @classmethod
    def add_test_method(cls, name, func, **kwargs):
        def method(self):
            func(self, **kwargs)

        method.__name__ = name
        setattr(cls, name, method)

    def _build_ensemble(self, model_classes):
        X, y = load_regression_data()
        pipeline = HousingPricesCompetitionDTPipeline(X)
        members = []
        for model_class in model_classes:
            model = model_class(early_stopping_rounds=1)
            members.append({
                'trainer': CachedAccurateCrossTrainer(pipeline, model, X, y, n_splits=2),
                'params': model.get_starter_params(),
                'optimizer': None
            })
        ensemble = self.ensemble(members=members)
        ensemble.trials = 3  # lower max trials to speed up testing
        return ensemble, pipeline, X, y

    def _validate_and_show_weights(self, model_classes):
        if self.ensemble is not None:
            ensemble, _, X, y = self._build_ensemble(model_classes)
            accuracy = ensemble.validate_models_and_show_leaderboard(X, y)

            ensemble.show_weights()

            self.assertGreaterEqual(accuracy, 0)

    def _fit_and_predict(self, model_classes):
        if self.ensemble is not None:
            ensemble, pipeline, X, y = self._build_ensemble(model_classes)
            ensemble.train(X, y)
            predictions = ensemble.predict(pipeline.transform(X))
            self.assertEqual(predictions.shape, (len(X),))


models_modules = []

# Discover model modules dynamically
for _, model_module_name, _ in pkgutil.iter_modules(models.__path__):
    # import model module
    model_module = importlib.import_module(f'src.models.{model_module_name}')
    if model_module_name.endswith('_regressor'):
        models_modules.append(model_module)

# create consecutive pairs so each model is tested at least once, without full cartesian product
combinations = list(zip(models_modules, models_modules[1:] + [models_modules[0]]))

# create a test case for each model combination
for model_module_1, model_module_2 in combinations:

    # we iterate through the classes of the module, because someone could put more than one, for some godforsaken reason
    for model_name_1, model_obj_1 in get_local_classes(model_module_1):
        for model_name_2, model_obj_2 in get_local_classes(model_module_2):
            suffix = f'{model_name_1.lower()}_{model_name_2.lower()}'

            # add dynamic tests
            EnsembleBase.add_test_method(f'test_validate_and_show_weights_{suffix}',
                                         EnsembleBase._validate_and_show_weights,
                                         model_classes=(model_obj_1, model_obj_2))
            EnsembleBase.add_test_method(f'test_fit_and_predict_{suffix}',
                                         EnsembleBase._fit_and_predict,
                                         model_classes=(model_obj_1, model_obj_2))
