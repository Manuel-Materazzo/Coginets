import json
import logging
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.testclient import TestClient

import src.api
from src.api import create_app, create_pydantic_data_model
from src.models.xgb_regressor import XGBRegressorWrapper
from src.pipelines.dt_pipeline import save_data_model
from src.pipelines.housing_prices_competition_dt_pipeline import HousingPricesCompetitionDTPipeline
from src.preprocessors.empty_data_preprocessor import EmptyDataPreprocessor
from src.trainers.accurate_cross_trainer import AccurateCrossTrainer
from src.trainers.trainer import save_model
from src.utils.manifest import ARTIFACT_FILES, OPTIONAL_ARTIFACT_FILES, REQUIRED_ARTIFACT_FILES, \
    ArtifactMismatchError, save_manifest, verify_manifest
from src.utils.paths import get_target_dir
from tests.data_load import load_regression_data


def _save_bundle(X: pd.DataFrame, y: pd.Series, target_dir: Path) -> tuple:
    with mock.patch.dict(os.environ, {'COGINETS_TARGET_DIR': str(target_dir)}):
        save_data_model(X)
        preprocessor = EmptyDataPreprocessor()
        preprocessor.save_preprocessor()
        pipeline = HousingPricesCompetitionDTPipeline(X)
        model = XGBRegressorWrapper()
        model.fit(pipeline.fit_transform(X), y, iterations=10)
        pipeline.save_pipeline()
        save_model(model)
        save_manifest()
    return pipeline, model


def _save_raw_bundle(X: pd.DataFrame, y: pd.Series, target_dir: Path):
    """
    Saves a fold-averaged final model, which takes raw rows, and no pipeline.
    """
    with mock.patch.dict(os.environ, {'COGINETS_TARGET_DIR': str(target_dir)}):
        save_data_model(X)
        EmptyDataPreprocessor().save_preprocessor()
        trainer = AccurateCrossTrainer(HousingPricesCompetitionDTPipeline(X), XGBRegressorWrapper(early_stopping_rounds=3),
                                       n_splits=2)
        model = trainer.final_model(X, y, params={'learning_rate': 0.3})
        save_model(model)
        save_manifest()
    return model


class TestRawRowApi(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        X, y = load_regression_data()
        cls.X = X
        cls.target_dir = get_target_dir() / 'api-raw'
        shutil.rmtree(cls.target_dir, ignore_errors=True)

        cls.model = _save_raw_bundle(X, y, cls.target_dir)
        cls.client = TestClient(create_app(cls.target_dir))

    def _rows(self, count: int) -> list[dict]:
        return json.loads(self.X.head(count).to_json(orient='records'))

    def test_raw_model_predicts(self):
        response = self.client.post('/predict', json=self._rows(5))

        self.assertEqual(response.status_code, 200, response.text)
        np.testing.assert_allclose(response.json(), self.model.predict(self.X.head(5)), rtol=1e-6)

    def test_single_row_matches_batch(self):
        batch = self.client.post('/predict', json=self._rows(5)).json()
        for k, row in enumerate(self._rows(5)):
            with self.subTest(row=k):
                single = self.client.post('/predict', json=[row])

                self.assertEqual(single.status_code, 200, single.text)
                self.assertAlmostEqual(single.json()[0], batch[k], places=4)

    def test_raw_bundle_has_no_pipeline_in_manifest(self):
        manifest = verify_manifest(self.target_dir)

        self.assertNotIn('pipeline.pkl', manifest['artifacts'])
        self.assertEqual(set(manifest['artifacts']), set(REQUIRED_ARTIFACT_FILES))


class TestLegacyEnsembleBundles(unittest.TestCase):
    """
    Ensembles pickled before ADR 0012 (by the code of e8f81c7), with the pipeline in a file of their own.
    """

    def test_legacy_ensembles_still_serve(self):
        for kind in ('weighted', 'stacked'):
            with self.subTest(kind=kind):
                target_dir = Path(__file__).parent / 'fixtures' / 'legacy_ensembles' / kind
                expected = json.loads((target_dir / 'expected.json').read_text())

                response = TestClient(create_app(target_dir)).post('/predict', json=expected['rows'])

                self.assertEqual(response.status_code, 200, response.text)
                np.testing.assert_allclose(response.json(), expected['predictions'], rtol=1e-6)


class TestApi(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        X, y = load_regression_data()
        cls.X = X
        cls.target_dir = get_target_dir() / 'api'

        cls.pipeline, cls.model = _save_bundle(X, y, cls.target_dir)
        cls.client = TestClient(create_app(cls.target_dir))

    def _rows(self, count: int) -> list[dict]:
        return json.loads(self.X.head(count).to_json(orient='records'))

    def _expected(self, frame: pd.DataFrame) -> np.ndarray:
        return self.model.predict(self.pipeline.transform(frame))

    def _copy_bundle(self) -> Path:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        return Path(shutil.copytree(self.target_dir, Path(directory.name) / 'target'))

    def test_predict(self):
        response = self.client.post('/predict', json=self._rows(5))

        self.assertEqual(response.status_code, 200, response.text)
        np.testing.assert_allclose(response.json(), self._expected(self.X.head(5)), rtol=1e-6)

    def test_predict_with_null_and_omitted_fields(self):
        row = self._rows(1)[0]
        row['LotArea'] = None
        row['MSZoning'] = None
        del row['GrLivArea']
        expected = self.X.head(1).copy()
        expected[['LotArea', 'GrLivArea']] = np.nan
        expected['MSZoning'] = np.nan

        response = self.client.post('/predict', json=[row])

        self.assertEqual(response.status_code, 200, response.text)
        np.testing.assert_allclose(response.json(), self._expected(expected), rtol=1e-6)

    def test_predict_with_every_field_null(self):
        response = self.client.post('/predict', json=[{name: None for name in self.X.columns}])

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(len(response.json()), 1)

    def test_oversize_batch_is_rejected(self):
        with mock.patch.dict(os.environ, {'COGINETS_MAX_BATCH': '2'}):
            client = TestClient(create_app(self.target_dir))

        self.assertEqual(client.post('/predict', json=self._rows(2)).status_code, 200)
        self.assertEqual(client.post('/predict', json=self._rows(3)).status_code, 422)

    def test_default_batch_limit(self):
        self.assertEqual(self.client.post('/predict', json=[{}] * 1001).status_code, 422)

    def test_invalid_requests_are_rejected(self):
        self.assertEqual(self.client.post('/predict', json=[]).status_code, 422)
        self.assertEqual(self.client.post('/predict', json=[{'LotArea': 'large'}]).status_code, 422)

    def test_unknown_field_is_rejected(self):
        row = self._rows(1)[0]
        row['lotarea'] = row.pop('LotArea')

        response = self.client.post('/predict', json=[row])

        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()['detail'][0]['loc'], ['body', 0, 'lotarea'])

    def test_predict_with_nullable_bool_and_int_category_columns(self):
        X, y = load_regression_data()
        flag = (y > y.median()).astype(object)
        flag.iloc[::7] = np.nan
        X = pd.DataFrame({'flag': flag, 'grade': X['OverallQual'].astype('category'), 'area': X['LotArea']})
        target_dir = get_target_dir() / 'api-bool'
        pipeline, model = _save_bundle(X, y, target_dir)
        client = TestClient(create_app(target_dir))
        training_rows = pd.DataFrame({'flag': pd.Series([True, False, np.nan], dtype=object),
                                      'grade': pd.Categorical([7, 5, np.nan], categories=X['grade'].cat.categories),
                                      'area': [9000, 9000, 9000]})
        expected = model.predict(pipeline.transform(training_rows))
        payload = [{'flag': True, 'grade': 7, 'area': 9000}, {'flag': False, 'grade': 5, 'area': 9000},
                   {'flag': None, 'grade': None, 'area': 9000}]

        together = client.post('/predict', json=payload)
        alone = [client.post('/predict', json=[row]).json()[0] for row in payload]

        self.assertEqual(together.status_code, 200, together.text)
        np.testing.assert_allclose(together.json(), expected, rtol=1e-6)
        np.testing.assert_allclose(alone, expected, rtol=1e-6)
        self.assertNotAlmostEqual(expected[0], expected[1], delta=1000)

    def test_missing_text_reaches_the_preprocessor_as_nan(self):
        with mock.patch.object(EmptyDataPreprocessor, 'preprocess_data') as preprocess:
            self.client.post('/predict', json=[{}])

        frame = preprocess.call_args.args[0]
        self.assertTrue(np.isnan(frame['MSZoning'].iloc[0]))

    def test_input_the_model_rejects_is_a_client_error(self):
        with self.assertLogs('src.api', logging.WARNING):
            response = self.client.post('/predict', json=[{'LotFrontage': 'inf'}])

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json(), {'detail': 'Invalid input data'})

    def test_unexpected_error_is_logged_and_not_leaked(self):
        failure = RuntimeError('secret internals')
        with mock.patch.object(HousingPricesCompetitionDTPipeline, 'transform', side_effect=failure), \
                self.assertLogs('src.api', logging.ERROR) as logs:
            response = self.client.post('/predict', json=self._rows(1))

        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json(), {'detail': 'Prediction failed'})
        self.assertIn('secret internals', logs.output[0])

    def test_health_reports_the_manifest(self):
        health = self.client.get('/health').json()

        self.assertEqual(health['status'], 'ok')
        self.assertEqual(set(health['manifest']['artifacts']), set(ARTIFACT_FILES))
        self.assertEqual(set(ARTIFACT_FILES), set(REQUIRED_ARTIFACT_FILES) | set(OPTIONAL_ARTIFACT_FILES))
        self.assertEqual(health['manifest']['versions']['pandas'], pd.__version__)
        for library in ('torch', 'pytorch-tabnet'):
            self.assertIsNotNone(health['manifest']['versions'][library])

    def test_changed_artifact_is_refused(self):
        target_dir = self._copy_bundle()
        with open(target_dir / 'model.pkl', 'ab') as file:
            file.write(b'tampered')

        with mock.patch('pickle.load') as load, self.assertRaisesRegex(ArtifactMismatchError, 'model.pkl'):
            create_app(target_dir)
        load.assert_not_called()

    def test_legacy_bundle_without_pipeline_refused(self):
        target_dir = self._copy_bundle()
        (target_dir / 'pipeline.pkl').unlink()
        with mock.patch.dict(os.environ, {'COGINETS_TARGET_DIR': str(target_dir)}):
            save_manifest()

        with self.assertRaisesRegex(FileNotFoundError, 'pipeline.pkl'):
            create_app(target_dir)

    def test_unlisted_pipeline_refused(self):
        target_dir = self._copy_bundle()
        manifest = json.loads((target_dir / 'manifest.json').read_text())
        del manifest['artifacts']['pipeline.pkl']
        (target_dir / 'manifest.json').write_text(json.dumps(manifest))

        with mock.patch('pickle.load', wraps=__import__('pickle').load), \
                self.assertRaisesRegex(ArtifactMismatchError, 'pipeline.pkl'):
            create_app(target_dir)

    def test_version_mismatch_warns(self):
        target_dir = self._copy_bundle()
        manifest = json.loads((target_dir / 'manifest.json').read_text())
        manifest['versions']['xgboost'] = '0.0.1'
        (target_dir / 'manifest.json').write_text(json.dumps(manifest))

        with self.assertLogs('src.utils.manifest', logging.WARNING) as logs:
            create_app(target_dir)

        self.assertEqual(len(logs.output), 1)
        self.assertIn('xgboost 0.0.1', logs.output[0])

    def test_missing_manifest_warns_and_starts(self):
        target_dir = self._copy_bundle()
        (target_dir / 'manifest.json').unlink()

        with self.assertLogs('src.utils.manifest', logging.WARNING):
            client = TestClient(create_app(target_dir))

        self.assertEqual(client.get('/health').json(), {'status': 'ok', 'manifest': None})

    def test_cors_origins_come_from_the_environment(self):
        with mock.patch.dict(os.environ, {'COGINETS_CORS_ORIGINS': 'https://a.example, https://b.example'}):
            client = TestClient(create_app(self.target_dir))

        allowed = client.get('/health', headers={'Origin': 'https://b.example'})
        other = client.get('/health', headers={'Origin': 'https://c.example'})

        self.assertEqual(allowed.headers['access-control-allow-origin'], 'https://b.example')
        self.assertNotIn('access-control-allow-credentials', allowed.headers)
        self.assertNotIn('access-control-allow-origin', other.headers)

    def test_module_app_is_built_on_first_access(self):
        self.assertNotIn('app', vars(src.api))
        self.addCleanup(vars(src.api).pop, 'app', None)

        with mock.patch.dict(os.environ, {'COGINETS_TARGET_DIR': str(self.target_dir)}):
            app = src.api.app

        self.assertIsInstance(app, FastAPI)
        self.assertIs(src.api.app, app)

    def test_unknown_type_in_data_model(self):
        with self.assertRaisesRegex(ValueError, "Unknown type 'os.system'"):
            create_pydantic_data_model({'fields': {'a': 'os.system'}})

    def test_bool_and_datetime_fields(self):
        model = create_pydantic_data_model({'fields': {'flag': 'bool', 'day': 'datetime'}})

        row = model(flag='true', day='2024-01-02T00:00:00')

        self.assertIs(row.flag, True)
        self.assertEqual(row.day.day, 2)
        self.assertEqual(model().model_dump(), {'flag': None, 'day': None})
