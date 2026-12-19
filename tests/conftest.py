from __future__ import annotations

import pytest

from omi_alterego.config import Settings
from omi_alterego.db import Database


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(_env_file=None, database_path=str(tmp_path / "ae.db"))


@pytest.fixture
async def db(settings) -> Database:
    database = Database(settings.database_path)
    await database.init()
    return database


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    """Tests must not depend on a developer's real ALTEREGO_* variables."""
    import os

    for key in list(os.environ):
        if key.startswith("ALTEREGO_"):
            monkeypatch.delenv(key)
