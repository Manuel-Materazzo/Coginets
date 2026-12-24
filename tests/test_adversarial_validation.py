import unittest

import numpy as np
from pandas import DataFrame

from src.utils.adversarial_validation import adversarial_validation


def make_sets(shift: float = 0.0, rows: int = 300) -> tuple[DataFrame, DataFrame]:
    rng = np.random.default_rng(0)

    def table(offset: float) -> DataFrame:
        return DataFrame({'noise_a': rng.normal(size=rows), 'noise_b': rng.normal(size=rows),
                          'shifted': rng.normal(size=rows) + offset,
                          'color': rng.choice(['red', 'green', 'blue'], size=rows)})

    return table(0.0), table(shift)


class TestAdversarialValidation(unittest.TestCase):

    def test_same_distribution_auc_near_half(self):
        X, X_test = make_sets()

        result = adversarial_validation(X, X_test, n_splits=3)

        self.assertGreater(result.auc, 0.35)
        self.assertLess(result.auc, 0.65)

    def test_shifted_feature_detected(self):
        X, X_test = make_sets(shift=3.0)

        result = adversarial_validation(X, X_test, n_splits=3)

        self.assertGreater(result.auc, 0.9)
        self.assertIn('shifted', result.feature_importance['feature'].iloc[0])
        self.assertAlmostEqual(result.feature_importance['importance'].sum(), 100, places=4)

    def test_test_likeness_indexed_like_X(self):
        X, X_test = make_sets(shift=3.0)
        X.index = [f'row{i}' for i in range(len(X))]

        result = adversarial_validation(X, X_test, n_splits=3)

        self.assertEqual(list(result.test_likeness.index), list(X.index))
        self.assertTrue(result.test_likeness.between(0, 1).all())
        # the training rows that look most like the test set are those shifted towards it
        most_test_like = result.test_likeness.nlargest(30).index
        self.assertGreater(X.loc[most_test_like, 'shifted'].mean(), X['shifted'].mean())

    def test_overlapping_index_labels(self):
        X, X_test = make_sets(shift=3.0)
        self.assertEqual(list(X.index), list(X_test.index))

        result = adversarial_validation(X, X_test, n_splits=3)

        self.assertEqual(len(result.test_likeness), len(X))
        self.assertFalse(result.test_likeness.isna().any())

    def test_missing_test_columns_raise(self):
        X, X_test = make_sets()

        with self.assertRaisesRegex(ValueError, 'shifted'):
            adversarial_validation(X, X_test.drop(columns='shifted'), n_splits=3)
