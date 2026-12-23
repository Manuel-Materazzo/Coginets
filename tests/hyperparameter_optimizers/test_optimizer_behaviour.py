import importlib
import time
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
from hyperopt import hp
from optuna.trial import TrialState
from sklearn.datasets import make_classification

from src.enums.accuracy_metric import AccuracyMetric
from src.enums.optimization_direction import OptimizationDirection
from src.hyperparameter_optimizers import default_grid_optimizer
from src.hyperparameter_optimizers.custom_grid_optimizer import CustomGridOptimizer
from src.hyperparameter_optimizers.default_grid_optimizer import DefaultGridOptimizer
from src.hyperparameter_optimizers.hp_optimizer import describe_node
from src.hyperparameter_optimizers.hyperopt_bayesian_optimizer import HyperoptBayesianOptimizer
from src.hyperparameter_optimizers.optuna_optimizer import OptunaOptimizer
from src.models.lgbm_classifier import LGBMClassifierWrapper
from src.models.lgbm_regressor import LGBMRegressorWrapper
from src.models.tabnet_regressor import TabNetRegressorWrapper
from src.models.xgb_classifier import XGBClassifierWrapper
from src.models.xgb_regressor import XGBRegressorWrapper
from src.pipelines.housing_prices_competition_dt_pipeline import HousingPricesCompetitionDTPipeline
from src.trainers.accurate_cross_trainer import AccurateCrossTrainer
from src.trainers.simple_trainer import SimpleTrainer
from tests.ensembles.test_ensemble_behaviour import NumericPipeline, make_data

BAYESIAN_OPTIMIZERS = (OptunaOptimizer, HyperoptBayesianOptimizer)
MOCKED_OPTIMIZERS = BAYESIAN_OPTIMIZERS + (CustomGridOptimizer,)

XGB_RANGES = {'max_depth': (3, 10), 'min_child_weight': (1, 20), 'gamma': (0, 0.5), 'colsample_bytree': (0.5, 1),
              'subsample': (0.5, 1), 'reg_alpha': (0, 10), 'reg_lambda': (1e-3, 10)}
CATBOOST_RANGES = {'depth': (4, 10), 'l2_leaf_reg': (0, 10), 'bagging_temperature': (0.1, 2),
                   'colsample_bylevel': (0.5, 1), 'random_strength': (0, 10), 'min_data_in_leaf': (1, 100),
                   'max_bin': (100, 500)}
LGBM_RANGES = {'num_leaves': (8, 64), 'max_depth': (3, 12), 'min_child_samples': (5, 100), 'subsample': (0.5, 1),
               'colsample_bytree': (0.5, 1), 'reg_alpha': (1e-3, 10), 'reg_lambda': (1e-3, 10),
               'min_child_weight': (1e-3, 10), 'max_bin': (63, 511)}
HGB_RANGES = {'max_leaf_nodes': (31, 100), 'max_depth': (3, 10), 'min_samples_leaf': (20, 100),
              'l2_regularization': (0, 1), 'max_features': (0.5, 1), 'max_bins': (2, 255)}
TABNET_RANGES = {'n_d_n_a': (8, 16), 'n_steps': (3, 5), 'n_shared': (2, 5), 'mask_type': {'entmax', 'sparsemax'},
                 'lambda_sparse': (1e-3, 3e-3)}
DOCUMENTED_RANGES = {
    'xgb_regressor.XGBRegressorWrapper': XGB_RANGES,
    'xgb_classifier.XGBClassifierWrapper': XGB_RANGES,
    'catboost_regressor.CatBoostRegressorWrapper': CATBOOST_RANGES,
    'catboost_classifier.CatBoostClassifierWrapper': CATBOOST_RANGES,
    'lgbm_regressor.LGBMRegressorWrapper': LGBM_RANGES,
    'lgbm_classifier.LGBMClassifierWrapper': LGBM_RANGES,
    'hgb_regressor.HGBRegressorWrapper': HGB_RANGES,
    'hgb_classifier.HGBClassifierWrapper': HGB_RANGES,
    'tabnet_regressor.TabNetRegressorWrapper': TABNET_RANGES,
    'tabnet_classifier.TabNetClassifierWrapper': TABNET_RANGES,
}


def mocked_optimizer(optimizer_class, model, score=lambda params: 1.0, trials=3, **kwargs):
    """Optimizer whose trainer does not train: validate_model is a spy returning score(params)."""
    evaluated = []

    def validate_model(X, y, **call):
        # a copy: the grid optimizers keep updating their params dict in place
        evaluated.append(dict(call['params']))
        return score(call['params']), 3, None

    trainer = SimpleTrainer(pipeline=None, model_wrapper=model)
    trainer.validate_model = validate_model
    optimizer = optimizer_class(trainer, model, **kwargs)
    optimizer.trials = trials
    optimizer.evaluated_params = evaluated
    return optimizer


def model_with_space(space: dict) -> XGBRegressorWrapper:
    model = XGBRegressorWrapper()
    model.get_bayesian_space = lambda: space
    return model


class TestOptimizerBehaviour(unittest.TestCase):

    def test_starter_params_reach_the_objective_and_the_result(self):
        starter = XGBRegressorWrapper().get_starter_params()
        for optimizer_class in MOCKED_OPTIMIZERS:
            with self.subTest(optimizer_class.__name__):
                optimizer = mocked_optimizer(optimizer_class, XGBRegressorWrapper())
                tuned = optimizer.tune(None, None, 0.01)

                for params in optimizer.evaluated_params:
                    self.assertLessEqual(starter.keys(), params.keys())
                    self.assertEqual(starter['objective'], params['objective'])
                    self.assertEqual(starter['learning_rate'], params['learning_rate'])
                self.assertEqual(0.01, tuned['learning_rate'])
                self.assertEqual(starter['objective'], tuned['objective'])

    def test_each_tune_starts_from_the_starter_params(self):
        starter = XGBRegressorWrapper().get_starter_params()
        for optimizer_class in MOCKED_OPTIMIZERS:
            with self.subTest(optimizer_class.__name__):
                optimizer = mocked_optimizer(optimizer_class, XGBRegressorWrapper())
                first = optimizer.tune(None, None, 0.01)
                first_copy = dict(first)
                optimizer.evaluated_params.clear()

                second = optimizer.tune(None, None, 0.02)

                # with the same seed and scores, a fresh start repeats the first run
                self.assertEqual({**first_copy, 'learning_rate': 0.02}, second)
                self.assertEqual(starter['learning_rate'], optimizer.evaluated_params[0]['learning_rate'])
                self.assertEqual(first_copy, first)

    def test_custom_grid_second_tune_evaluates_the_starter_params_first(self):
        starter = XGBRegressorWrapper().get_starter_params()
        optimizer = mocked_optimizer(CustomGridOptimizer, XGBRegressorWrapper())
        optimizer.tune(None, None, 0.01)
        optimizer.evaluated_params.clear()

        optimizer.tune(None, None, 0.01)

        first_step = XGBRegressorWrapper().get_grid_space()[0]
        first_combination = {key: values[0] for key, values in first_step.items() if key != 'recalibrate_iterations'}
        self.assertEqual({**starter, **first_combination}, optimizer.evaluated_params[0])

    def test_final_learning_rate_uses_the_model_hook(self):
        for optimizer_class in MOCKED_OPTIMIZERS:
            with self.subTest(optimizer_class.__name__):
                tuned = mocked_optimizer(optimizer_class, TabNetRegressorWrapper()).tune(None, None, 0.01)

                self.assertEqual({'lr': 0.01}, tuned['optimizer_params'])
                self.assertNotIn('learning_rate', tuned)

    def test_bayesian_samples_stay_in_documented_ranges(self):
        for model_path, ranges in DOCUMENTED_RANGES.items():
            module_name, class_name = model_path.split('.')
            model_class = getattr(importlib.import_module(f'src.models.{module_name}'), class_name)
            for optimizer_class in BAYESIAN_OPTIMIZERS:
                with self.subTest(model=class_name, optimizer=optimizer_class.__name__):
                    optimizer = mocked_optimizer(optimizer_class, model_class(), trials=30)
                    tuned = optimizer.tune(None, None, 0.01)

                    for params in optimizer.evaluated_params + [tuned]:
                        for key, expected in ranges.items():
                            if isinstance(expected, set):
                                self.assertIn(params[key], expected, key)
                            else:
                                self.assertGreaterEqual(params[key], expected[0], key)
                                self.assertLessEqual(params[key], expected[1], key)

    def test_bayesian_space_types_and_labels(self):
        space = {
            'choice_key': hp.choice('choice_label', ['a', 'b']),
            'quniform_key': hp.quniform('quniform_label', 2, 8, 2),
            'uniformint_key': hp.uniformint('uniformint_label', 1, 4),
            'randint_key': hp.randint('randint_label', 3),
            'randint_range_key': hp.randint('randint_range_label', 5, 8),
        }
        for optimizer_class in BAYESIAN_OPTIMIZERS:
            with self.subTest(optimizer_class.__name__):
                optimizer = mocked_optimizer(optimizer_class, model_with_space(space), trials=20)
                tuned = optimizer.tune(None, None, 0.01)

                for params in optimizer.evaluated_params + [tuned]:
                    self.assertIn(params['choice_key'], ['a', 'b'])
                    self.assertIn(params['quniform_key'], [2, 4, 6, 8])
                    self.assertIn(params['uniformint_key'], [1, 2, 3, 4])
                    self.assertIn(params['randint_key'], [0, 1, 2])
                    self.assertIn(params['randint_range_key'], [5, 6, 7])
                    for key in ('quniform_key', 'uniformint_key', 'randint_key'):
                        self.assertIsInstance(params[key], (int, np.integer), key)
                    self.assertFalse([key for key in params if key.endswith('_label')])

    def test_optuna_rejects_unsupported_space_types(self):
        unsupported = {
            'normal': hp.normal('x', 0, 1),
            'qloguniform': hp.qloguniform('x', 0, 2, 1),
            'categorical': hp.pchoice('x', [(0.2, 'a'), (0.8, 'b')]),
            'nested': hp.choice('x', [{'depth': hp.uniform('depth', 1, 2)}, None]),
        }
        for name, expression in unsupported.items():
            with self.subTest(name):
                optimizer = mocked_optimizer(OptunaOptimizer, model_with_space({'x': expression}))
                with self.assertRaises(NotImplementedError):
                    optimizer.tune(None, None, 0.01)

    def test_same_seed_gives_same_result(self):
        def score(params):
            return params['gamma'] + params['subsample']

        for optimizer_class in BAYESIAN_OPTIMIZERS:
            with self.subTest(optimizer_class.__name__):
                results = [mocked_optimizer(optimizer_class, XGBRegressorWrapper(), score=score, trials=15,
                                            seed=seed).tune(None, None, 0.01) for seed in (7, 7, 8)]

                self.assertEqual(results[0], results[1])
                self.assertNotEqual(results[0], results[2])

    def test_optuna_is_distributed_only_on_request(self):
        with patch('optuna_distributed.from_study', side_effect=lambda study: study) as from_study:
            mocked_optimizer(OptunaOptimizer, XGBRegressorWrapper()).tune(None, None, 0.01)
            from_study.assert_not_called()

            mocked_optimizer(OptunaOptimizer, XGBRegressorWrapper(), distributed=True).tune(None, None, 0.01)
            from_study.assert_called_once()

    def test_custom_grid_early_stops_every_combination(self):
        model = XGBRegressorWrapper()
        model.get_grid_space = lambda: [{'recalibrate_iterations': False, 'max_depth': [3, 4], 'gamma': [0, 1]},
                                        {'recalibrate_iterations': True, 'reg_alpha': [0, 1, 2]}]
        trainer = SimpleTrainer(pipeline=None, model_wrapper=model)
        trainer.validate_model = MagicMock(return_value=(1.0, 3, None))

        CustomGridOptimizer(trainer, model).tune(None, None, 0.01)

        calls = trainer.validate_model.call_args_list
        self.assertEqual(2 * 2 + 3, len(calls))
        for call in calls:
            self.assertIsNone(call.kwargs['iterations'])
            self.assertNotIn('recalibrate_iterations', call.kwargs['params'])

    def test_custom_grid_maximizes_negative_scores(self):
        model = XGBRegressorWrapper()
        model.get_grid_space = lambda: [{'recalibrate_iterations': False, 'max_depth': [3, 4, 5]}]
        scores = {3: -0.5, 4: -0.1, 5: float('nan')}
        optimizer = mocked_optimizer(CustomGridOptimizer, model, score=lambda params: scores.get(params['max_depth'], 0),
                                     direction=OptimizationDirection.MAXIMIZE)

        self.assertEqual(4, optimizer.tune(None, None, 0.01)['max_depth'])

    def test_direction_defaults_to_the_one_of_the_metric(self):
        expected = {AccuracyMetric.MAE: OptimizationDirection.MINIMIZE,
                    AccuracyMetric.MSE: OptimizationDirection.MINIMIZE,
                    AccuracyMetric.RMSE: OptimizationDirection.MINIMIZE,
                    AccuracyMetric.AUC: OptimizationDirection.MAXIMIZE,
                    AccuracyMetric.Accuracy: OptimizationDirection.MAXIMIZE,
                    AccuracyMetric.QWK: OptimizationDirection.MAXIMIZE}
        for optimizer_class in MOCKED_OPTIMIZERS + (DefaultGridOptimizer,):
            for metric, direction in expected.items():
                with self.subTest(optimizer=optimizer_class.__name__, metric=metric.name):
                    regression = metric in (AccuracyMetric.MAE, AccuracyMetric.MSE, AccuracyMetric.RMSE)
                    model = XGBRegressorWrapper() if regression else XGBClassifierWrapper()
                    trainer = SimpleTrainer(pipeline=None, model_wrapper=model, metric=metric)

                    self.assertEqual(direction, optimizer_class(trainer, model).direction)

    def test_classifier_without_direction_maximizes_auc(self):
        def score(params):
            return 0.9 if params['max_depth'] == 5 else 0.6

        model = XGBClassifierWrapper()
        model.get_grid_space = lambda: [{'recalibrate_iterations': False, 'max_depth': [1, 5]}]
        optimizer = mocked_optimizer(CustomGridOptimizer, model, score=score)

        self.assertEqual(5, optimizer.tune(None, None, 0.01)['max_depth'])
        for optimizer_class in BAYESIAN_OPTIMIZERS:
            with self.subTest(optimizer_class.__name__):
                model = XGBClassifierWrapper()
                model.get_bayesian_space = lambda: {'max_depth': hp.choice('max_depth', [1, 5])}
                optimizer = mocked_optimizer(optimizer_class, model, score=score, trials=20)

                self.assertEqual(5, optimizer.tune(None, None, 0.01)['max_depth'])

    def test_explicit_direction_wins_over_the_metric(self):
        model = XGBClassifierWrapper()
        model.get_grid_space = lambda: [{'recalibrate_iterations': False, 'max_depth': [1, 5]}]
        optimizer = mocked_optimizer(CustomGridOptimizer, model, score=lambda params: params['max_depth'],
                                     direction=OptimizationDirection.MINIMIZE)

        self.assertEqual(1, optimizer.tune(None, None, 0.01)['max_depth'])

    def test_unknown_metric_direction_asks_for_an_explicit_one(self):
        model = XGBRegressorWrapper()
        trainer = SimpleTrainer(pipeline=None, model_wrapper=model)
        trainer.metric = 'custom'

        with self.assertRaisesRegex(ValueError, 'explicit direction'):
            CustomGridOptimizer(trainer, model)
        optimizer = CustomGridOptimizer(trainer, model, OptimizationDirection.MAXIMIZE, 3)
        self.assertEqual((OptimizationDirection.MAXIMIZE, 3), (optimizer.direction, optimizer.seed))

    def test_custom_grid_keeps_current_params_without_valid_scores(self):
        starter = XGBRegressorWrapper().get_starter_params()
        for direction in OptimizationDirection:
            with self.subTest(direction.name):
                optimizer = mocked_optimizer(CustomGridOptimizer, XGBRegressorWrapper(),
                                             score=lambda params: float('nan'), direction=direction)

                self.assertEqual({**starter, 'learning_rate': 0.01}, optimizer.tune(None, None, 0.01))


class TestDefaultGridSearch(unittest.TestCase):

    def test_uses_the_trainer_folds_and_logs_positive_errors(self):
        X = pd.DataFrame({'group': np.repeat(range(12), 5), 'value': np.arange(60.0)})
        y = pd.Series(np.arange(60.0))
        model = XGBRegressorWrapper()
        model.get_grid_space = lambda: [{'recalibrate_iterations': False, 'max_depth': [3]}]
        trainer = SimpleTrainer(HousingPricesCompetitionDTPipeline(X), model, grouping_columns=['group'], n_splits=3)
        trainer.validate_model = MagicMock(return_value=(1.0, 3, None))

        with patch.object(default_grid_optimizer, 'GridSearchCV') as grid_search, \
                patch.object(default_grid_optimizer.log, 'result') as log_result:
            grid_search.return_value.best_params_ = {'model__max_depth': 3}
            grid_search.return_value.best_score_ = -2.5
            DefaultGridOptimizer(trainer, model).tune(X, y, 0.01, log_level=1)

        folds = grid_search.call_args.kwargs['cv']
        self.assertEqual(1, grid_search.call_args.kwargs['n_jobs'])
        self.assertEqual(3, len(folds))
        for train_index, val_index in folds:
            self.assertFalse(set(X['group'].iloc[train_index]) & set(X['group'].iloc[val_index]))
        log_result.assert_any_call("Best accuracy", 2.5)

    def test_recalibrates_the_rounds_once_before_every_step(self):
        model = XGBRegressorWrapper()
        model.get_grid_space = lambda: [{'recalibrate_iterations': False, 'max_depth': [3]},
                                        {'recalibrate_iterations': True, 'gamma': [0]},
                                        {'recalibrate_iterations': False, 'reg_alpha': [1]}]
        trainer = SimpleTrainer(pipeline=None, model_wrapper=model)
        trainer.validate_model = MagicMock(side_effect=[(1.0, rounds, None) for rounds in (3, 5, 7)])
        trainer.get_pipeline = MagicMock()

        with patch.object(default_grid_optimizer, 'GridSearchCV') as grid_search, \
                patch.object(model, 'get_base_model') as get_base_model, \
                patch.object(trainer, 'get_kfold_type'):
            grid_search.return_value.best_params_ = {}
            grid_search.return_value.best_score_ = -1.0
            DefaultGridOptimizer(trainer, model).tune(None, None, 0.01)

        self.assertEqual(3, trainer.validate_model.call_count)
        self.assertEqual([3, 5, 7], [call.args[0] for call in get_base_model.call_args_list])

    def test_multiclass_auc(self):
        data, target = make_classification(n_samples=90, n_classes=3, n_informative=4, random_state=0)
        X = pd.DataFrame(data, columns=[f'f{i}' for i in range(data.shape[1])])
        y = pd.Series(target)
        model = XGBClassifierWrapper()
        model.get_grid_space = lambda: [{'recalibrate_iterations': False, 'max_depth': [3]}]
        trainer = SimpleTrainer(HousingPricesCompetitionDTPipeline(X), model, metric=AccuracyMetric.AUC, n_splits=3)

        with patch.object(default_grid_optimizer.log, 'result') as log_result:
            DefaultGridOptimizer(trainer, model).tune(X, y, 0.1, log_level=1)

        score = dict(call.args for call in log_result.call_args_list)["Best accuracy"]
        self.assertGreater(score, 0.5)


if __name__ == '__main__':
    unittest.main()


class FoldReportingTrainer(SimpleTrainer):
    """
    Trains nothing: every validation reports five folds whose score is params['max_depth'], after a pause.
    """

    def __init__(self, model, pause: float = 0.0):
        super().__init__(pipeline=None, model_wrapper=model, metric=AccuracyMetric.MAE)
        self.pause = pause

    def validate_model(self, X, y, log_level=1, iterations=None, params=None, output_prediction_comparison=False,
                       on_fold=None, **kwargs):
        time.sleep(self.pause)
        value = float(params['max_depth'])
        for fold in range(5):
            if on_fold is not None:
                on_fold(fold, value)
        return value, 3, None


class TestTuningControls(unittest.TestCase):

    def test_optuna_prunes_bad_trials(self):
        model = XGBRegressorWrapper()
        optimizer = OptunaOptimizer(FoldReportingTrainer(model), model, n_trials=30)

        optimizer.tune(None, None, 0.01)

        states = {trial.state for trial in optimizer.study.trials}
        self.assertIn(TrialState.PRUNED, states)

    def test_optuna_without_pruning_prunes_nothing(self):
        model = XGBRegressorWrapper()
        optimizer = OptunaOptimizer(FoldReportingTrainer(model), model, n_trials=30, pruning=False)

        optimizer.tune(None, None, 0.01)

        self.assertNotIn(TrialState.PRUNED, {trial.state for trial in optimizer.study.trials})

    def test_optuna_first_trial_is_starter(self):
        model = XGBRegressorWrapper()
        optimizer = OptunaOptimizer(FoldReportingTrainer(model), model, n_trials=1)

        optimizer.tune(None, None, 0.01)

        first = optimizer.study.trials[0].params
        self.assertEqual(first['max_depth'], 5)
        self.assertEqual(first['min_child_weight'], 1)
        self.assertEqual(first['gamma'], 0)
        self.assertEqual(first['subsample'], 0.8)
        self.assertEqual(first['colsample_bytree'], 0.8)

    def test_hyperopt_first_trial_is_starter(self):
        model = XGBRegressorWrapper()
        optimizer = HyperoptBayesianOptimizer(FoldReportingTrainer(model), model, n_trials=1)
        evaluated = []
        original = optimizer.trainer.validate_model
        optimizer.trainer.validate_model = lambda *args, **kwargs: evaluated.append(kwargs['params']) or original(
            *args, **kwargs)

        optimizer.tune(None, None, 0.01)

        self.assertEqual(evaluated[0]['max_depth'], 5)
        self.assertEqual(evaluated[0]['subsample'], 0.8)

    def test_starter_values_outside_the_space_are_left_out(self):
        model = XGBRegressorWrapper()
        model.get_starter_params = lambda: {'max_depth': 50, 'subsample': 0.8, 'objective': 'reg:squarederror'}
        optimizer = OptunaOptimizer(FoldReportingTrainer(model), model)

        self.assertEqual(optimizer._starter_values(), {'subsample': 0.8})

    def test_timeout_stops_tuning(self):
        model = XGBRegressorWrapper()
        for optimizer_class in BAYESIAN_OPTIMIZERS:
            with self.subTest(optimizer_class.__name__):
                optimizer = optimizer_class(FoldReportingTrainer(model, pause=0.05), model, n_trials=1000,
                                            timeout=0.5)
                evaluated = []
                original = optimizer.trainer.validate_model
                optimizer.trainer.validate_model = lambda *a, **k: evaluated.append(1) or original(*a, **k)

                optimizer.tune(None, None, 0.01)

                self.assertLess(len(evaluated), 1000)

    def test_lgbm_spaces_are_log_scale(self):
        for model in (LGBMRegressorWrapper(), LGBMClassifierWrapper()):
            space = model.get_bayesian_space()
            for key in ('reg_alpha', 'reg_lambda'):
                with self.subTest(model=type(model).__name__, key=key):
                    self.assertEqual(describe_node(space[key])[1], 'loguniform')

    def test_on_fold_reports_running_mean(self):
        X, y = make_data()
        trainer = AccurateCrossTrainer(NumericPipeline(X), XGBRegressorWrapper(early_stopping_rounds=3), n_splits=3)
        reports = []

        accuracy, _, _ = trainer.validate_model(X, y, log_level=0, params={'learning_rate': 0.3},
                                                on_fold=lambda fold, value: reports.append((fold, value)))

        self.assertEqual([fold for fold, _ in reports], [0, 1, 2])
        self.assertAlmostEqual(reports[-1][1], accuracy)
