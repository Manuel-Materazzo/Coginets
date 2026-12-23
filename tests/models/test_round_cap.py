import unittest

import pandas as pd
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split

from src.models.catboost_regressor import CatBoostRegressorWrapper
from src.models.hgb_regressor import HGBRegressorWrapper
from src.models.lgbm_regressor import LGBMRegressorWrapper
from src.models.tabnet_regressor import TabNetRegressorWrapper
from src.models.xgb_regressor import XGBRegressorWrapper

BOOSTING_WRAPPERS = (XGBRegressorWrapper, LGBMRegressorWrapper, CatBoostRegressorWrapper, HGBRegressorWrapper)


class TestRoundCap(unittest.TestCase):

    def test_default_patience_is_100(self):
        for wrapper in BOOSTING_WRAPPERS:
            with self.subTest(wrapper=wrapper.__name__):
                self.assertEqual(wrapper().early_stopping_rounds, 100)
        self.assertEqual(TabNetRegressorWrapper().early_stopping_rounds, 20)

    def test_cap_scales_with_learning_rate(self):
        wrapper = XGBRegressorWrapper()
        self.assertEqual(wrapper.get_max_rounds({'learning_rate': 0.03}), 6667)
        self.assertEqual(wrapper.get_max_rounds({'learning_rate': 0.01}), 20000)
        # XGBoost's default rate is 0.3: 667 rounds, raised to the 2000 floor
        self.assertEqual(wrapper.get_max_rounds({}), 2000)
        self.assertEqual(CatBoostRegressorWrapper().get_max_rounds(None), 6667)
        self.assertEqual(LGBMRegressorWrapper().get_max_rounds(None), 2000)
        self.assertEqual(HGBRegressorWrapper().get_max_rounds({'learning_rate': 0.05}), 4000)

    def test_explicit_cap_wins(self):
        self.assertEqual(XGBRegressorWrapper(max_rounds=50).get_max_rounds({'learning_rate': 0.001}), 50)

    def test_early_stopping_respects_cap(self):
        X, y = make_regression(n_samples=200, n_features=5, noise=1.0, random_state=0)
        X = pd.DataFrame(X, columns=[f'f{i}' for i in range(5)])
        data = train_test_split(X, pd.Series(y), random_state=0)
        for wrapper in BOOSTING_WRAPPERS:
            with self.subTest(wrapper=wrapper.__name__):
                model = wrapper(early_stopping_rounds=1000, max_rounds=5)
                model.train_until_optimal(*data, params=model.get_starter_params())
                self.assertLessEqual(model.get_best_iteration(), 5)
