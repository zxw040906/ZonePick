"""Small server regression tests independent of the local Pilot corpus."""
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import threading
from urllib.error import HTTPError
from urllib.request import build_opener, ProxyHandler, Request

import numpy as np
import pytest

from zonepick.web.server import build_handler
from zonepick.web.workbench import child


@contextmanager
def server(handler):
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as host:
        worker = threading.Thread(target=host.serve_forever, daemon=True)
        worker.start()
        try:
            yield f"http://127.0.0.1:{host.server_port}", build_opener(ProxyHandler({}))
        finally:
            host.shutdown()
            worker.join()


def test_routes_range_and_static_allowlist(tmp_path):
    class Preview:
        def audio(self, *_):
            return bytes(range(48))

    with server(build_handler(tmp_path, workbench=Preview())) as (url, client):
        for route in ("", "/scene", "/experiments", "/training", "/datasets", "/system"):
            with client.open(url + route) as page:
                assert b"/static/app.js" in page.read()
        with client.open(url + "/legacy") as page:
            assert b"/api/scenarios" in page.read()
        with client.open(url + "/api/v2/health") as response:
            assert json.load(response)["version"] == 2
        audio = url + "/api/v2/audio?mic=8&kind=mixture&channel=M0"
        with client.open(Request(audio, headers={"Range": "bytes=1-3"})) as response:
            assert response.status == 206
            assert response.headers["Content-Range"] == "bytes 1-3/48"
            np.testing.assert_array_equal(list(response.read()), [1, 2, 3])
        with pytest.raises(HTTPError) as error:
            client.open(Request(audio, headers={"Range": "bytes=90-"}))
        assert error.value.code == 416
        with pytest.raises(HTTPError) as error:
            client.open(url + "/static/%2E%2E/server.py")
        assert error.value.code == 404


def test_public_files_cannot_escape_workbench_root(tmp_path):
    root = tmp_path / "allowed"
    root.mkdir()
    secret = tmp_path / "secret.json"
    secret.write_text("{}")
    (root / "linked.json").symlink_to(secret)
    for name in ("..", "../secret.json", "linked.json", "/etc/passwd"):
        with pytest.raises(FileNotFoundError):
            child(root, name)
    assert child(root, "ordinary.json") == root / "ordinary.json"
