import numpy as np
import torch
from hyperopt.pyll import stochastic
from sklearn.base import clone
from sklearn.model_selection import train_test_split


class TabNetWrapperTests:
    """
    TabNet specific tests, mixed into the TabNet wrapper test classes.
    """

    contract_v2 = True
    seed_name = 'seed'

    def _seed_of(self, model):
        return model.seed

    def test_with_learning_rate(self):
        params = {**self.model.get_starter_params(), 'learning_rate': 0.5}

        updated = self.model.with_learning_rate(params, 0.123)

        self.assertEqual(updated['optimizer_params'], {'lr': 0.123})
        self.assertNotIn('learning_rate', updated)
        self.assertEqual(params['optimizer_params'], {'lr': 2e-2})
        X, y = self._synthetic_data()
        self.model.fit(X, y, iterations=1, params=updated)

    def test_fit_without_validation_data(self):
        X, y = self._synthetic_data()

        self.model.fit(X, y, iterations=3)

        self.assertEqual(len(self.model.model.history.history['loss']), 3)
        self.assertEqual(self.model.model.seed, 0)
        self.assertIsInstance(self.model.predict(X), np.ndarray)
        with self.assertRaises(ValueError):
            self.model.get_loss()

    def test_last_batch_of_a_single_row(self):
        X, y = self._synthetic_data()
        rows = np.arange(1025) % len(X)
        X, y = X.iloc[rows], y.iloc[rows]

        self.model.fit(X, y, iterations=1)
        self.model.get_base_model(1, self.model.get_starter_params()).fit(X, y)

    def test_without_early_stopping(self):
        X, y = self._synthetic_data()
        model = type(self.model)(early_stopping_rounds=0)
        model.model = model._get_model_class()(**model._model_params(None))

        with self.assertWarnsRegex(UserWarning, 'No early stopping'):
            model._train(X, y, max_epochs=3, eval_set=[(X.to_numpy(), model._prepare_target(y))],
                         eval_name=['valid'], eval_metric=model._get_eval_metric(y))

        self.assertEqual(3, model.get_best_iteration())

    def test_init_leaves_the_global_torch_seed_alone(self):
        torch.manual_seed(123)

        type(self.model)()

        self.assertEqual(torch.initial_seed(), 123)

    def test_search_spaces(self):
        self.assertNotIn('cat_emb_dim', self.model.get_starter_params())
        self.assertNotIn('cat_emb_dim', self.model.get_bayesian_space())
        self.assertFalse(any('cat_emb_dim' in step for step in self.model.get_grid_space()))
        space = self.model.get_bayesian_space()['lambda_sparse']
        rng = np.random.default_rng(0)
        for _ in range(20):
            self.assertTrue(1e-3 <= stochastic.sample(space, rng=rng) <= 3e-3)

    def test_base_model_accepts_pandas_and_numpy(self):
        X, y = self._synthetic_data()
        train_X, val_X, train_y, val_y = train_test_split(X, y, random_state=0)

        for data in ((train_X, val_X, train_y, val_y),
                     (train_X.to_numpy(), val_X.to_numpy(), train_y.to_numpy(), val_y.to_numpy())):
            base_model = self.model.get_base_model(3, self.model.get_starter_params())
            base_model.fit(data[0], data[2], eval_set=[(data[1], data[3])])

            self._assert_trained(base_model, epochs=3)
            self.assertEqual(len(base_model.predict(data[1])), len(val_X))

    def test_base_model_trains_the_given_iterations_like_in_a_grid_search(self):
        # fewer rows than batch_size, and fit(X, y) only, as GridSearchCV does
        X, y = self._synthetic_data()
        base_model = clone(self.model.get_base_model(7, self.model.get_starter_params()))

        self.assertEqual(base_model.get_params()['max_epochs'], 7)
        self.assertFalse(base_model.get_params()['drop_last'])
        base_model.fit(X, y)

        self._assert_trained(base_model, epochs=7)

    def _assert_trained(self, base_model, epochs):
        losses = base_model.history.history['loss']
        self.assertEqual(len(losses), epochs)
        self.assertTrue(all(loss != 0 for loss in losses))
