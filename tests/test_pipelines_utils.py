import unittest

from src.pipelines.dt_pipeline import load_pipeline, save_data_model
from src.pipelines.housing_prices_competition_dt_pipeline import HousingPricesCompetitionDTPipeline
from src.utils.paths import get_target_dir
from tests.data_load import load_regression_data


class TestPipelinesUtils(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = load_regression_data()

    def test_pipeline_find_ohe(self):
        pipeline = HousingPricesCompetitionDTPipeline(self.X)
        ohe = pipeline.find_one_hot_encoder(pipeline.pipeline)
        self.assertIsNone(ohe)

    def test_pipeline_save(self):
        pipeline = HousingPricesCompetitionDTPipeline(self.X)
        pipeline.save_pipeline()
        file_path = get_target_dir() / 'pipeline.pkl'
        self.assertTrue(file_path.exists())

    def test_data_model_save(self):
        save_data_model(self.X)
        file_path = get_target_dir() / 'data-model.json'
        self.assertTrue(file_path.exists())

    def test_pipeline_load(self):
        HousingPricesCompetitionDTPipeline(self.X).save_pipeline()
        pipeline = load_pipeline()
        self.assertIsInstance(pipeline, HousingPricesCompetitionDTPipeline)
