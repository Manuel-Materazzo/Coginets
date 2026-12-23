import io
import unittest
from contextlib import redirect_stdout

import numpy as np
import pandas as pd

from src.pipelines.housing_prices_competition_dt_pipeline import HousingPricesCompetitionDTPipeline


class TestHousingPipeline(unittest.TestCase):

    def setUp(self):
        self.X = pd.DataFrame({
            'PoolQC': ['Gd', 'Gd', 'Ex', np.nan],
            'MSZoning': ['RL', 'RL', 'RM', np.nan],
            'Fence': pd.Categorical(['MnPrv', None, 'GdWo', None]),
            'GarageYrBlt': [2000.0, 1990.0, np.nan, 1980.0],
            'LotArea': [1.0, np.nan, 3.0, 5.0],
        })
        with redirect_stdout(io.StringIO()):
            self.pipeline = HousingPricesCompetitionDTPipeline(self.X)
            self.result = self.pipeline.fit_transform(self.X)

    def test_absent_is_its_own_category(self):
        pool = self.result['cat__PoolQC']
        self.assertEqual(pool.iloc[0], pool.iloc[1])
        self.assertEqual(len({pool.iloc[0], pool.iloc[2], pool.iloc[3]}), 3)
        fence = self.result['cat__Fence']
        self.assertEqual(fence.iloc[1], fence.iloc[3])
        self.assertNotIn(fence.iloc[1], (fence.iloc[0], fence.iloc[2]))

    def test_other_categories_take_the_most_frequent_value(self):
        zoning = self.result['cat__MSZoning']
        self.assertEqual(zoning.iloc[3], zoning.iloc[0])

    def test_numbers_are_imputed_and_absent_garages_flagged(self):
        self.assertFalse(self.result.isna().any().any())
        self.assertEqual(self.result['num__GarageYrBlt'].iloc[2], 1990.0)
        self.assertEqual(self.result['missing__GarageYrBlt'].tolist(), [0.0, 0.0, 1.0, 0.0])
        self.assertNotIn('missing__LotArea', self.result.columns)

    def test_missing_value_unseen_in_training(self):
        rows = pd.DataFrame({'PoolQC': [np.nan], 'MSZoning': [np.nan], 'Fence': [np.nan], 'GarageYrBlt': [np.nan],
                             'LotArea': [np.nan]})

        result = self.pipeline.transform(rows)

        self.assertEqual(result['cat__PoolQC'].iloc[0], self.result['cat__PoolQC'].iloc[3])
        self.assertEqual(result['missing__GarageYrBlt'].iloc[0], 1.0)
        self.assertFalse(result.isna().any().any())
