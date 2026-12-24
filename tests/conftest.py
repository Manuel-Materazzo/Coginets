import os
import re

import pytest

# Under pytest-xdist each worker gets its share of the cores: the libraries default to all of them, which would
# oversubscribe the machine many times over. Set before any test module imports numpy or the model libraries.
if os.environ.get('PYTEST_XDIST_WORKER'):
    _threads = str(max(1, (os.cpu_count() or 1) // int(os.environ.get('PYTEST_XDIST_WORKER_COUNT', '1'))))
    for _variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'LOKY_MAX_CPU_COUNT'):
        os.environ.setdefault(_variable, _threads)

# Generated combinations that repeat what another one checks, for every model but the reference one (XGBoost):
# the custom grid walks the same grid space as the default grid, Hyperopt samples the same space as Optuna, and the
# cached cross trainer validates like the cross trainer.
_REDUNDANT = {
    'TestCustomGridOptimizer': re.compile(r'test_tune_(?!xgb)'),
    'TestHyperoptBayesianOptimizer': re.compile(r'test_tune_(?!xgb)'),
    'TestCachedAccurateCrossTrainer': re.compile(r'test_(validate|train)_(?!xgb|grouped)'),
}


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption('--run-slow', action='store_true',
                     help="also run the generated combinations that repeat what another one checks")


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line('markers', "slow: a redundant generated combination, run with --run-slow")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        pattern = _REDUNDANT.get(item.cls.__name__ if item.cls else '')
        if pattern is not None and pattern.match(item.name):
            item.add_marker(pytest.mark.slow)
    if config.getoption('--run-slow'):
        return
    deselected = [item for item in items if item.get_closest_marker('slow')]
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = [item for item in items if not item.get_closest_marker('slow')]


@pytest.fixture(scope="session", autouse=True)
def isolated_target_dir(tmp_path_factory: pytest.TempPathFactory):
    """Redirects all artifact saves/loads to a temp dir so tests never touch <repo>/target."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("COGINETS_TARGET_DIR", str(tmp_path_factory.mktemp("target")))
        yield
