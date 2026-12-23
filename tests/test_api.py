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
from src.trainers.trainer import save_model
from src.utils.manifest import ARTIFACT_FILES, ArtifactMismatchError, save_manifest
from src.utils.paths import get_target_dir
from tests.data_load import load_regression_data


class TestApi(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        X, y = load_regression_data()
        cls.X = X
        cls.target_dir = get_target_dir() / 'api'

        with mock.patch.dict(os.environ, {'COGINETS_TARGET_DIR': str(cls.target_dir)}):
            save_data_model(X)
            preprocessor = EmptyDataPreprocessor()
            preprocessor.save_preprocessor()
            cls.pipeline = HousingPricesCompetitionDTPipeline(X)
            cls.model = XGBRegressorWrapper()
            cls.model.fit(cls.pipeline.fit_transform(X), y, iterations=10)
            cls.pipeline.save_pipeline()
            save_model(cls.model)
            save_manifest()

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
        self.assertEqual(health['manifest']['versions']['pandas'], pd.__version__)

    def test_changed_artifact_is_refused(self):
        target_dir = self._copy_bundle()
        with open(target_dir / 'model.pkl', 'ab') as file:
            file.write(b'tampered')

        with mock.patch('pickle.load') as load, self.assertRaisesRegex(ArtifactMismatchError, 'model.pkl'):
            create_app(target_dir)
        load.assert_not_called()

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
