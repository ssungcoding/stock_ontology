from dataclasses import replace

import pytest

from src.core.config import load_settings
from src.pipelines.backfill import run_backfill
from src.web import state
from src.web.routes import ops


@pytest.fixture(scope="session")
def sample_lake(tmp_path_factory):
    root = tmp_path_factory.mktemp("web-data")
    settings = replace(load_settings(), data_dir=root)
    run_backfill(settings, mode="fixture")
    assert not (root / "state").exists()
    return replace(settings, data_dir=root / "fixture")


@pytest.fixture
def web_data(sample_lake, monkeypatch):
    """Exercise the web API without reading or writing the user's accounts or live lake."""
    for module in (state, ops):
        monkeypatch.setattr(module, "load_settings", lambda **kwargs: sample_lake)
