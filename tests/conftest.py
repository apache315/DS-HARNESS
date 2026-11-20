"""Isolamento comune: i test non leggono il `.env` vero dell'utente."""

import pytest

import cli


@pytest.fixture(autouse=True)
def no_user_dotenv(request, monkeypatch):
    # `main()` legge le righe KDD_* di `.env`: un fornitore scelto dalla pagina cambierebbe i test.
    if "load_env" not in request.node.name:  # il test di `load_env` usa un file suo
        monkeypatch.setattr(cli, "load_env", lambda path: [])
