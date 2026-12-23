import io
import logging
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
from nltk.corpus import stopwords

from src.utils import data_utils, text_transformation_utils
from src.utils.json_utils import map_column, map_dtype
from src.utils.data_utils import load_data, load_train_test
from src.utils.logger import Logger
from src.utils.split_utils import ShuffledGroupKFold
from src.utils.text_transformation_utils import calculate_ari_score, calculate_clri_score, calculate_eflaw_score, \
    clean_text
from src.utils.time_transformation_utils import generate_daily_features, generate_yearly_features


def has_stopwords_corpus() -> bool:
    try:
        stopwords.words('english')
        return True
    except LookupError:
        return False


class TestJsonUtils(unittest.TestCase):

    def test_map_integer_dtype(self):
        self.assertEqual(map_dtype(pd.Series([1, 2, 3]).dtype), 'int')

    def test_map_float_dtype(self):
        self.assertEqual(map_dtype(pd.Series([1.0, 2.0]).dtype), 'float')

    def test_map_string_dtype(self):
        self.assertEqual(map_dtype(pd.Series(['a', 'b']).dtype), 'str')

    def test_map_bool_dtype(self):
        self.assertEqual(map_dtype(pd.Series([True, False]).dtype), 'bool')
        self.assertEqual(map_dtype(pd.Series([True, None], dtype='boolean').dtype), 'bool')

    def test_map_datetime_dtype(self):
        self.assertEqual(map_dtype(pd.to_datetime(pd.Series(['2024-01-01'])).dtype), 'datetime')
        self.assertEqual(map_dtype(pd.to_datetime(pd.Series(['2024-01-01']), utc=True).dtype), 'datetime')

    def test_map_unknown_dtype(self):
        self.assertEqual(map_dtype(pd.to_timedelta(pd.Series([1, 2])).dtype), 'str')


    def test_map_column_by_content(self):
        self.assertEqual(map_column(pd.Series([True, np.nan, False], dtype=object)), 'bool')
        self.assertEqual(map_column(pd.Series([1, None, 2], dtype='category')), 'int')
        self.assertEqual(map_column(pd.Series([1.5, None], dtype='category')), 'float')
        self.assertEqual(map_column(pd.Series(['a', None], dtype='category')), 'str')
        self.assertEqual(map_column(pd.Series(['True', np.nan])), 'str')
        self.assertEqual(map_column(pd.Series([None, None], dtype=object)), 'str')


class TestDataUtils(unittest.TestCase):

    def test_load_regression_data(self):
        X, y = load_data('regression_unit_test.csv', 'SalePrice')
        self.assertIsNotNone(X)
        self.assertIsNotNone(y)
        self.assertNotIn('SalePrice', X.columns)
        self.assertEqual(len(X), len(y))

    def test_load_classification_data(self):
        X, y = load_data('classification_unit_test.csv', 'SalePrice')
        self.assertIsNotNone(X)
        self.assertIsNotNone(y)


class TestLoadDataColumns(unittest.TestCase):

    def load(self, csv: str, target: str, **kwargs):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, 'data.csv').write_text(csv)
            with patch.object(data_utils, '_RESOURCES_DIR', Path(directory)):
                return load_data('data.csv', target, **kwargs)

    def logged(self, csv: str, **kwargs) -> str:
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            self.load(csv, 'target', **kwargs)
        return buffer.getvalue()

    def test_plus_is_spelled_out_so_signed_names_stay_distinct(self):
        X, y = self.load('bg-1:00,bg-0:00,bg+1:00,a + b\n1,2,3,4\n', 'bgplus1_00')
        self.assertEqual(list(X.columns), ['bg_1_00', 'bg_0_00', 'a_plus_b'])

    def test_drop_columns_are_not_features(self):
        X, y = self.load('Id,a,target\n1,2,3\n', 'target', drop_columns=['Id'])
        self.assertEqual(list(X.columns), ['a'])

    def test_unknown_column_to_drop_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Columns to drop not found.*id'):
            self.load('a,target\n1,2\n', 'target', drop_columns=['id'])

    def test_target_cannot_be_dropped(self):
        with self.assertRaisesRegex(ValueError, "target column 'target'"):
            self.load('a,target\n1,2\n', 'target', drop_columns=['target'])

    def test_rows_without_target_are_counted(self):
        self.assertIn('Dropped 2 of 3 rows', self.logged('a,target\n1,2\n3,\n4,\n'))
        self.assertNotIn('Dropped', self.logged('a,target\n1,2\n'))

    def test_duplicate_features_are_reported_after_dropping_ids(self):
        csv = 'Id,a,target\n1,5,1\n2,5,2\n3,6,3\n'
        self.assertIn('1 rows', self.logged(csv, drop_columns=['Id']))
        self.assertNotIn('same features', self.logged(csv))

    def test_train_only_columns_are_dropped_and_reported(self):
        rng = np.random.default_rng(0)
        target = rng.normal(size=20)
        train = pd.DataFrame({'Id': range(20), 'a': rng.normal(size=20), 'leak': target + rng.normal(0, 0.01, 20),
                              'b': rng.normal(size=20), 'target': target})
        test = pd.DataFrame({'b': [1.0, 2.0], 'extra': [0, 0], 'a': [3.0, 4.0], 'Id': [20, 21]})
        buffer = io.StringIO()
        with tempfile.TemporaryDirectory() as directory:
            train.to_csv(Path(directory, 'train.csv'), index=False)
            test.to_csv(Path(directory, 'test.csv'), index=False)
            with patch.object(data_utils, '_RESOURCES_DIR', Path(directory)), redirect_stdout(buffer):
                X, y, X_test, test_dropped = load_train_test('train.csv', 'test.csv', 'target', drop_columns=['Id'])

        self.assertEqual(list(X.columns), ['a', 'b'])
        self.assertEqual(list(X_test.columns), ['a', 'b'])
        self.assertEqual(test_dropped['Id'].tolist(), [20, 21])
        self.assertEqual(len(y), 20)
        self.assertIn('leak', buffer.getvalue())
        self.assertIn('extra', buffer.getvalue())

    def test_leading_and_trailing_underscores_are_stripped(self):
        X, y = self.load(' Id,a b (%),target\n1,2,3\n', 'target')
        self.assertEqual(list(X.columns), ['Id', 'a_b'])

    def test_colliding_names_are_listed(self):
        with self.assertRaisesRegex(ValueError, r"\['a b', 'a-b'\] -> 'a_b'"):
            self.load('a b,a-b,target\n1,2,3\n', 'target')

    def test_name_without_usable_characters_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "%"):
            self.load('%,target\n1,2\n', 'target')

    def test_missing_target_names_column_and_file(self):
        with self.assertRaisesRegex(ValueError, "'price' not found in .*data.csv.*Available columns: a, b"):
            self.load('a,b\n1,2\n', 'price')


class TestTextTransformationUtils(unittest.TestCase):

    def setUp(self):
        text_transformation_utils._english_stopwords.cache_clear()
        self.addCleanup(text_transformation_utils._english_stopwords.cache_clear)

    def clean(self, text: str) -> str:
        with patch.object(text_transformation_utils, 'stopwords', MagicMock()) as corpus:
            corpus.words.return_value = ['the']
            return clean_text(text)

    def test_urls_are_removed(self):
        text = 'see https://example.com/x and http://a.b/c or www.site.org now'
        self.assertEqual(self.clean(text), 'see and or now')

    def test_consecutive_isolated_letters_are_removed(self):
        self.assertEqual(self.clean('word a b c d word'), 'word word')

    def test_stopwords_are_removed_across_newlines(self):
        self.assertEqual(self.clean('the cat\nthe\nhat'), 'cat hat')

    def test_missing_corpus_has_a_clear_error(self):
        with patch.object(text_transformation_utils, 'stopwords', MagicMock()) as corpus:
            corpus.words.side_effect = LookupError('not found')
            with self.assertRaisesRegex(LookupError, 'nltk.downloader stopwords'):
                clean_text('hello')

    @unittest.skipUnless(has_stopwords_corpus(), 'NLTK stopwords corpus not downloaded')
    def test_clean_text_with_real_corpus(self):
        self.assertEqual(clean_text('This is the house'), 'house')

    def test_eflaw_counts_words_and_mini_words_per_sentence(self):
        # 6 words, 5 of them with at most 3 letters, 2 sentences
        self.assertAlmostEqual(calculate_eflaw_score('The cat sat. A dog barked.'), (6 + 5) / 2)

    def test_trailing_punctuation_adds_no_words_or_sentences(self):
        self.assertAlmostEqual(calculate_eflaw_score('Hello.'), 1.0)
        self.assertAlmostEqual(calculate_ari_score('Hello.'), 4.71 * 6 + 0.5 - 21.43)
        self.assertAlmostEqual(calculate_clri_score('Hello.'), 0.0588 * 600 - 0.296 * 100 - 15.8)

    def test_ari_scores_the_raw_text(self):
        text = 'It is the end.'
        self.assertAlmostEqual(calculate_ari_score(text), 4.71 * len(text) / 4 + 0.5 * 4 - 21.43)

    def test_text_without_words_scores_zero(self):
        for score in (calculate_ari_score, calculate_eflaw_score, calculate_clri_score):
            for text in ('', '  ', '...'):
                self.assertEqual(score(text), 0.0)


class TestLogger(unittest.TestCase):

    def output(self, logger: Logger) -> str:
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            logger.header('header')
            with logger.group('group'):
                logger.info('info')
                logger.result('label', 1)
                logger.warning('warning')
                logger.error('error')
        return buffer.getvalue()

    def test_quiet_keeps_warnings_and_errors_and_restores_the_level(self):
        logger = Logger()
        with logger.quiet():
            quiet = self.output(logger)
        self.assertEqual(len(quiet.splitlines()), 2)
        self.assertIn('warning', quiet)
        self.assertIn('error', quiet)
        self.assertIn('info', self.output(logger))

    def test_set_level_can_silence_everything(self):
        logger = Logger()
        logger.set_level(logging.CRITICAL)
        self.assertEqual(self.output(logger), '')

    def test_no_color_codes_when_not_a_terminal(self):
        with redirect_stdout(io.StringIO()):
            logger = Logger()
        self.assertNotIn('\033', self.output(logger))


class TestTimeTransformationUtils(unittest.TestCase):

    def test_generate_yearly_features_from_datetimes(self):
        df = pd.DataFrame({'date': pd.to_datetime(['2024-01-01', '2024-12-31'])})
        result = generate_yearly_features(df, 'date')
        self.assertEqual(result['dayofyear'].tolist(), [1, 366])
        self.assertEqual(result['dayofweek'].tolist(), [0, 1])
        self.assertEqual(result['month'].tolist(), [1, 12])
        np.testing.assert_allclose(result['sin_day'], np.sin(2 * np.pi * np.array([1, 366]) / 365.25))

    def test_generate_yearly_features_parses_with_date_format(self):
        df = pd.DataFrame({'date': ['15/03/2024']})
        result = generate_yearly_features(df, 'date', date_format='%d/%m/%Y')
        self.assertEqual(result[['dayofyear', 'dayofweek', 'month']].iloc[0].tolist(), [75, 4, 3])

    def test_generate_yearly_features_from_day_counts(self):
        result = generate_yearly_features(pd.DataFrame({'day': [0, 40, 372]}), 'day')
        self.assertEqual(result['dayofyear'].tolist(), [0, 40, 7])
        self.assertEqual(result['dayofweek'].tolist(), [0, 5, 1])
        self.assertEqual(result['month'].tolist(), [0, 1, 0])
        np.testing.assert_allclose(result['cos_day'], np.cos(2 * np.pi * np.array([0, 40, 7]) / 365.25))

    def test_generate_yearly_features_rejects_unparsed_strings(self):
        with self.assertRaisesRegex(TypeError, 'date_format'):
            generate_yearly_features(pd.DataFrame({'date': ['2024-01-01']}), 'date')

    def test_generate_daily_features(self):
        df = pd.DataFrame({
            'timestamp': pd.to_datetime(['2024-01-01 10:30:00', '2024-01-01 14:45:00'])
        })
        result = generate_daily_features(df, 'timestamp')
        self.assertIn('hour', result.columns)
        self.assertIn('minute', result.columns)
        self.assertIn('hour_sin', result.columns)
        self.assertIn('hour_cos', result.columns)
        self.assertIn('minute_sin', result.columns)
        self.assertIn('minute_cos', result.columns)

    def test_generate_daily_features_with_seconds(self):
        df = pd.DataFrame({
            'timestamp': pd.to_datetime(['2024-01-01 10:30:15'])
        })
        result = generate_daily_features(df, 'timestamp', seconds=True)
        self.assertIn('seconds', result.columns)
        self.assertIn('seconds_sin', result.columns)
        self.assertIn('seconds_cos', result.columns)


class TestShuffledGroupKFold(unittest.TestCase):

    def test_shuffled_group_kfold(self):
        rng = np.random.default_rng(0)
        groups = rng.integers(0, 40, size=300)
        X = np.zeros((300, 1))
        largest = np.bincount(groups).max()

        splits = {seed: list(ShuffledGroupKFold(n_splits=5, random_state=seed).split(X, groups=groups))
                  for seed in (0, 1)}

        for train, val in splits[0]:
            self.assertEqual(len(set(groups[train]) & set(groups[val])), 0)
        sizes = [len(val) for _, val in splits[0]]
        self.assertLessEqual(max(sizes) - min(sizes), largest)
        self.assertEqual(sorted(np.concatenate([val for _, val in splits[0]])), list(range(300)))
        self.assertNotEqual({frozenset(val) for _, val in splits[0]}, {frozenset(val) for _, val in splits[1]})
        self.assertEqual(ShuffledGroupKFold(n_splits=5).get_n_splits(), 5)

    def test_shuffled_group_kfold_needs_groups(self):
        with self.assertRaises(ValueError):
            list(ShuffledGroupKFold().split(np.zeros((10, 1))))
