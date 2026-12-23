import io
import unittest
from contextlib import redirect_stdout

import numpy as np
import pandas as pd

from src.utils.data_checks import check_train_test


class TestCheckTrainTest(unittest.TestCase):

    def check(self, X: pd.DataFrame, X_test: pd.DataFrame, **kwargs) -> tuple:
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            report = check_train_test(X, X_test, **kwargs)
        return report, buffer.getvalue()

    def test_planted_leak_is_reported(self):
        y = np.arange(10.0)
        X = pd.DataFrame({'a': y, 'leak': y + np.random.default_rng(0).normal(0, 0.1, 10)})

        report, output = self.check(X, X[['a']])

        self.assertEqual(report.train_only, ['leak'])
        self.assertIn('leak', output)
        self.assertIsNone(report.adversarial_auc)

    def test_schema_and_value_differences(self):
        X = pd.DataFrame({'n': [1, 2, 3], 'c': ['a', 'b', None], 'k': [1, 1, 1], 'v': [1, 2, 3],
                          'g': pd.Categorical(['x', 'y', 'x'])})
        X_test = pd.DataFrame({'n': [1.0, np.nan, 3.0], 'c': ['a', 'z', None], 'k': [1, 2, 3], 'v': [5, 5, 5],
                               'g': pd.Categorical(['x', 'w', None]), 'new': [0, 1, 2]})

        report, _ = self.check(X, X_test)

        self.assertEqual(report.test_only, ['new'])
        self.assertEqual(report.dtype_differences, {'n': ('int64', 'float64')})
        self.assertEqual(report.test_only_categories, {'c': ['z'], 'g': ['w']})
        self.assertEqual(report.constant_only_in_train, ['k'])
        self.assertEqual(report.constant_only_in_test, ['v'])

    def test_identical_sets_have_no_findings(self):
        X = pd.DataFrame({'a': [1.0, np.nan], 'b': ['x', None]})

        report, output = self.check(X, X.copy())

        self.assertEqual((report.train_only, report.test_only, report.dtype_differences,
                          report.test_only_categories), ([], [], {}, {}))
        self.assertIn('No differences', output)

    def test_adversarial_validation_finds_the_shifted_feature(self):
        rng = np.random.default_rng(0)

        def frame(shift: float) -> pd.DataFrame:
            text = pd.Series(rng.choice(['a', 'b'], 200), dtype=object)
            text.iloc[::9] = np.nan
            return pd.DataFrame({'noise': rng.normal(size=200), 'shifted': rng.normal(shift, 1, 200), 'text': text,
                                 'date': pd.to_datetime('2024-01-01') + pd.to_timedelta(rng.integers(0, 9, 200), 'D'),
                                 'flag': pd.array(rng.choice([True, False], 200), dtype='boolean')})

        report, _ = self.check(frame(0), frame(3), adversarial_validation=True, n_splits=3)
        same, _ = self.check(frame(0), frame(0), adversarial_validation=True, n_splits=3)

        self.assertGreater(report.adversarial_auc, 0.9)
        self.assertEqual(next(iter(report.adversarial_features)), 'shifted')
        self.assertLess(same.adversarial_auc, 0.65)

    def test_adversarial_validation_needs_enough_rows(self):
        X = pd.DataFrame({'a': [1.0, 2.0]})
        with self.assertRaisesRegex(ValueError, 'at least 5 rows'):
            self.check(X, X, adversarial_validation=True)
