import threading

import dify_plugin  # noqa: F401  (first, because the SDK patches the network modules)
import pytest

from models import api
from tests.stand_in import StandIn


@pytest.fixture
def stand_in(monkeypatch):
    server = StandIn(("127.0.0.1", 0))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(api, "BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    server.waits = []
    monkeypatch.setattr(api.time, "sleep", server.waits.append)
    api._model.cache_clear()
    yield server
    server.shutdown()
    server.server_close()
