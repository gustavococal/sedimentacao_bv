"""Shared test set-up: no test may read or change the data in the app folder."""

import pytest


@pytest.fixture(autouse=True)
def private_data_folder(tmp_path_factory, monkeypatch):
    """Point tanques.json and resultados/ at a fresh temporary folder for every test.

    Without this, main() would move the real results/ and tank_report/ folders
    and write analyses into the real resultados/ folder.
    """
    folder = tmp_path_factory.mktemp("dados")
    monkeypatch.setenv("TANK_SEDIMENT_DATA", str(folder))
    return folder
