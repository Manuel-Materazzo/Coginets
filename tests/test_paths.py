import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from src.pipelines.dt_pipeline import save_data_model
from src.pipelines.housing_prices_competition_dt_pipeline import HousingPricesCompetitionDTPipeline
from src.preprocessors.empty_data_preprocessor import EmptyDataPreprocessor
from src.trainers.trainer import load_model, save_model
from src.utils.paths import get_target_dir

_REPO_TARGET_DIR = Path(__file__).resolve().parent.parent / 'target'


def _snapshot(directory: Path) -> dict | None:
    if not directory.exists():
        return None
    return {path.name: (path.stat().st_mtime_ns, path.stat().st_size) for path in directory.iterdir()}


class TestTargetDir(unittest.TestCase):

    def test_defaults_to_repo_target(self):
        with mock.patch.dict(os.environ):
            os.environ.pop('COGINETS_TARGET_DIR', None)
            self.assertEqual(get_target_dir(), _REPO_TARGET_DIR)

    def test_env_var_is_read_at_call_time(self):
        with mock.patch.dict(os.environ, {'COGINETS_TARGET_DIR': 'first'}):
            self.assertEqual(get_target_dir(), Path('first'))
            os.environ['COGINETS_TARGET_DIR'] = 'second'
            self.assertEqual(get_target_dir(), Path('second'))

    def test_unittest_runner_is_redirected_without_conftest(self):
        environment = {key: value for key, value in os.environ.items() if key != 'COGINETS_TARGET_DIR'}
        code = 'import tests; from src.utils.paths import get_target_dir; print(get_target_dir())'

        output = subprocess.run([sys.executable, '-c', code], cwd=_REPO_TARGET_DIR.parent, env=environment,
                                capture_output=True, text=True, check=True).stdout

        target_dir = Path(output.strip())
        self.assertNotEqual(_REPO_TARGET_DIR, target_dir)
        self.assertFalse(target_dir.exists())

    def test_saves_do_not_touch_repo_target(self):
        X = pd.DataFrame({'a': [1, 2], 'b': ['x', 'y']})
        before = _snapshot(_REPO_TARGET_DIR)

        with tempfile.TemporaryDirectory() as directory:
            target_dir = Path(directory) / 'nested'
            with mock.patch.dict(os.environ, {'COGINETS_TARGET_DIR': str(target_dir)}):
                save_model('model')
                HousingPricesCompetitionDTPipeline(X).save_pipeline()
                EmptyDataPreprocessor().save_preprocessor()
                save_data_model(X)
                self.assertEqual(load_model(), 'model')

            self.assertEqual({path.name for path in target_dir.iterdir()},
                             {'model.pkl', 'pipeline.pkl', 'preprocessor.pkl', 'data-model.json'})

        self.assertEqual(_snapshot(_REPO_TARGET_DIR), before)
