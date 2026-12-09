import errno
import hashlib
import json
from pathlib import Path

import pytest

from zonepick.application import launch
from zonepick.web.server import WORKBENCH_REVISION


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("running_commit, expected", [
    ("current", "已复用"),
    ("old", "版本不一致"),
    (None, "其他服务占用"),
])
def test_occupied_port_requires_matching_commit(tmp_path, monkeypatch, capsys, running_commit, expected):
    config = json.loads((ROOT / "configs/app.json").read_text())
    assert config["web"]["port"] == 8022
    # Legacy overlays can still contain this field. An occupied port must never fall back.
    config["web"]["fallback_port"] = 8001
    requested = []

    def bind(address, _handler):
        requested.append(address)
        raise OSError(errno.EADDRINUSE, "in use")

    monkeypatch.setattr(launch, "ThreadingHTTPServer", bind)
    monkeypatch.setattr(launch.subprocess, "check_output", lambda *a, **kw: "current\n")
    health = dict(service="ZonePick", identity=hashlib.sha256(str(tmp_path).encode()).hexdigest()[:16],
                  revision=WORKBENCH_REVISION, commit=running_commit, pid=123,
                  port=8022, cwd=str(tmp_path), config_sources=["running-config.json"])
    monkeypatch.setattr(launch, "_get", lambda url: health if running_commit else None)
    monkeypatch.setattr(launch, "_tensorboard", lambda *a: pytest.fail("reuse started TensorBoard"))
    args = (tmp_path, config, {}, tmp_path / "runs", ["caller-config.json"], lambda *a, **kw: None)
    if running_commit == "current":
        assert launch._serve(*args) == 0
        output = capsys.readouterr().out
        assert expected in output and "PID：123" in output and "running-config.json" in output
    else:
        with pytest.raises(ValueError, match=expected):
            launch._serve(*args)
    assert requested == [("127.0.0.1", 8022)]
