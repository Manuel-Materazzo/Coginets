import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from pandas import Series

from src.ensembles.combiners import WeightedCombiner, cross_fitted_score
from src.enums.accuracy_metric import AccuracyMetric
from src.enums.objective import Objective
from src.models.lgbm_classifier import LGBMClassifierWrapper
from src.models.xgb_regressor import XGBRegressorWrapper
from src.trainers.accurate_cross_trainer import AccurateCrossTrainer
from src.utils.runs import Run, blend_runs, load_runs, make_submission, run_experiment, save_run
from tests.ensembles.test_ensemble_behaviour import NumericPipeline, make_data

PARAMS = {'learning_rate': 0.3, 'max_depth': 2}


class TestRuns(unittest.TestCase):

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.runs_dir = Path(directory.name)

    def _trainer(self, X, model=None, **kwargs):
        return AccurateCrossTrainer(NumericPipeline(X), model or XGBRegressorWrapper(early_stopping_rounds=3),
                                    n_splits=3, **kwargs)

    def test_save_load_round_trip(self):
        index = pd.Index([10, 11, 12, 13])
        run = Run(name='first', oof=Series([0.5, 1.5, 2.5, 3.5], index=index), folds=Series([0, 1, 0, 1], index=index),
                  test=None, score=0.25, metric='MAE', params={'depth': 3, 'model': XGBRegressorWrapper})

        save_run(run, self.runs_dir)
        loaded = load_runs(['first'], self.runs_dir)

        np.testing.assert_allclose(loaded.oof['first'], run.oof)
        self.assertEqual(list(loaded.oof.index), list(index))
        self.assertEqual(list(loaded.folds), [0, 1, 0, 1])
        self.assertEqual(loaded.scores['first'], 0.25)
        self.assertIsNone(loaded.test)
        params = json.loads((self.runs_dir / 'first' / 'run.json').read_text())['params']
        self.assertEqual(params['depth'], 3)
        self.assertEqual(params['model'], repr(XGBRegressorWrapper))

    def test_run_experiment_saves_test_predictions(self):
        X, y = make_data()
        X_test = X.head(10).set_axis(range(1000, 1010))

        model, run = run_experiment('xgb', self._trainer(X), X, y, X_test=X_test, params=PARAMS,
                                    runs_dir=self.runs_dir)

        test = pd.read_csv(self.runs_dir / 'xgb' / 'test.csv', index_col=0)
        np.testing.assert_allclose(test['prediction'], model.predict(X_test))
        self.assertEqual(list(test.index), list(X_test.index))
        self.assertEqual(len(run.oof), len(y))
        self.assertEqual(sorted(run.folds.unique()), [0, 1, 2])

    def test_run_experiment_classification_keeps_probabilities(self):
        X, y = make_data(classes=2)
        trainer = self._trainer(X, LGBMClassifierWrapper(early_stopping_rounds=3), metric=AccuracyMetric.Accuracy)

        _, run = run_experiment('lgbm', trainer, X, y, X_test=X.head(5), runs_dir=self.runs_dir)

        self.assertTrue(((run.oof > 0) & (run.oof < 1)).all())
        self.assertTrue(((run.test > 0) & (run.test < 1)).all())

    def test_run_experiment_multiclass_raises(self):
        X, y = make_data(classes=3)
        trainer = self._trainer(X, LGBMClassifierWrapper(early_stopping_rounds=3), metric=AccuracyMetric.Accuracy)

        with self.assertRaises(NotImplementedError):
            run_experiment('lgbm', trainer, X, y, runs_dir=self.runs_dir)

    def test_load_runs_mismatch_raises(self):
        index = pd.Index([0, 1, 2, 3])
        for name, oof_index, folds in (('a', index, [0, 1, 0, 1]), ('other_rows', pd.Index([0, 1, 2, 9]), [0, 1, 0, 1]),
                                       ('other_folds', index, [0, 0, 1, 1])):
            save_run(Run(name=name, oof=Series(0.0, index=oof_index), folds=Series(folds, index=oof_index), test=None,
                         score=0.0, metric='MAE', params={}), self.runs_dir)

        for other in ('other_rows', 'other_folds'):
            with self.subTest(other), self.assertRaises(ValueError):
                load_runs(['a', other], self.runs_dir)

    def test_load_runs_aligns_row_order(self):
        index = pd.Index([0, 1, 2, 3])
        save_run(Run('a', Series([0.0, 1.0, 2.0, 3.0], index=index), Series([0, 1, 0, 1], index=index), None, 0.0,
                     'MAE', {}), self.runs_dir)
        shuffled = pd.Index([3, 2, 1, 0])
        save_run(Run('b', Series([3.0, 2.0, 1.0, 0.0], index=shuffled), Series([1, 0, 1, 0], index=shuffled), None,
                     0.0, 'MAE', {}), self.runs_dir)

        loaded = load_runs(['a', 'b'], self.runs_dir)

        np.testing.assert_array_equal(loaded.oof['a'], loaded.oof['b'])

    def test_blend_runs_score_is_cross_fitted(self):
        X, y = make_data()
        X_test = X.head(10)
        for name, depth in (('shallow', 1), ('deep', 4)):
            run_experiment(name, self._trainer(X), X, y, X_test=X_test, params={**PARAMS, 'max_depth': depth},
                           runs_dir=self.runs_dir)
        run_set = load_runs(['shallow', 'deep'], self.runs_dir)
        folds = [run_set.oof.index[run_set.folds == fold] for fold in sorted(run_set.folds.unique())]

        test, score = blend_runs(run_set, y, WeightedCombiner(trials=20), AccuracyMetric.MAE, Objective.REGRESSION)

        expected = cross_fitted_score(WeightedCombiner(trials=20), run_set.oof, y.loc[run_set.oof.index], folds,
                                      AccuracyMetric.MAE, Objective.REGRESSION, None)
        self.assertAlmostEqual(score, expected)
        self.assertEqual(test.shape, (10,))

    def test_make_submission_columns(self):
        ids = Series([7, 3, 5], name='Id')
        path = self.runs_dir / 'submission.csv'

        submission = make_submission(np.array([0.1, 0.2, 0.3]), ids, 'SalePrice', path)

        self.assertEqual(list(submission.columns), ['Id', 'SalePrice'])
        self.assertEqual(list(submission['Id']), [7, 3, 5])
        written = pd.read_csv(path)
        self.assertEqual(list(written.columns), ['Id', 'SalePrice'])
        np.testing.assert_allclose(written['SalePrice'], [0.1, 0.2, 0.3])

    def test_comparison_has_fold_column(self):
        X, y = make_data()

        _, _, comparisons = self._trainer(X).validate_model(X, y, log_level=0, params=PARAMS,
                                                            output_prediction_comparison=True)

        self.assertEqual(set(comparisons['fold']), {0, 1, 2})
