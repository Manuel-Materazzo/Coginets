import pytest


@pytest.fixture(scope="session", autouse=True)
def isolated_target_dir(tmp_path_factory: pytest.TempPathFactory):
    """Redirects all artifact saves/loads to a temp dir so tests never touch <repo>/target."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("COGINETS_TARGET_DIR", str(tmp_path_factory.mktemp("target")))
        yield
