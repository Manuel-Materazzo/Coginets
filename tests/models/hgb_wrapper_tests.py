import pickle
from unittest.mock import patch

from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split


class HGBWrapperTests:
    """
    HGB specific tests, mixed into the HGB wrapper test classes.
    """

    contract_v2 = True

    def test_fit_trains_exactly_the_given_iterations_on_all_rows(self):
        X, y = self._synthetic_data()

        self.model.fit(X, y, iterations=12)

        self.assertEqual(self.model.model.n_iter_, 12)
        self.assertFalse(self.model.model.early_stopping)
        # without early stopping no rows are held out, so there is no validation history
        with self.assertRaises(ValueError):
            self.model.get_loss()

    def test_base_model_uses_iterations(self):
        base_model = self.model.get_base_model(12, {})

        self.assertEqual(base_model.max_iter, 12)
        self.assertFalse(base_model.early_stopping)

    def test_loss_key(self):
        X, y = self._synthetic_data()

        self.model.train_until_optimal(*train_test_split(X, y, random_state=0))

        self.assertEqual(list(self.model.get_loss()['validation_0']), ['loss'])

    def test_importance_is_computed_lazily_on_validation_data(self):
        X, y = self._synthetic_data()
        train_X, val_X, train_y, val_y = train_test_split(X, y, random_state=0)

        with patch('src.models.hgb_base.permutation_importance', wraps=permutation_importance) as spy:
            self.model.train_until_optimal(train_X, val_X, train_y, val_y)
            spy.assert_not_called()
            self.model.get_feature_importance(list(X.columns))
            self.model.get_feature_importance(list(X.columns))

        spy.assert_called_once()
        self.assertIs(spy.call_args.args[1], val_X)

    def test_pickle_leaves_out_the_data(self):
        X, y = self._synthetic_data()
        self.model.fit(X, y, iterations=3)

        restored = pickle.loads(pickle.dumps(self.model))

        self.assertIsNone(restored._importance_data)
        self.assertEqual(restored.predict(X).shape, (len(X),))
        with self.assertRaises(ValueError):
            restored.get_feature_importance(list(X.columns))
