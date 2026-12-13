import hashlib
import io
import json

import h5py
import numpy as np
import pytest
import soundfile as sf

from test_training_console import fixture_workbench
from zonepick.algorithms import get_algorithm
from zonepick.web.workbench import AUDIO_GAIN


def test_scene_reads_existing_cache_and_preserves_raw_waveform(tmp_path):
    workbench = fixture_workbench(tmp_path)
    selection = ("pilot_v2", "val", "val-000000", 6, "identity", "")
    config, shard, row = workbench._scene(*selection[:3])
    # Build the previous version's cache path independently.
    key = json.dumps([3, config, selection[2], selection[3], selection[4],
                      get_algorithm(selection[4]).parameters(), None,
                      "8647add724f356e463d6616e3f099229279fdf3a563c0613ca1920aa78b53251",
                      shard.stat().st_mtime_ns, None], sort_keys=True)
    path = workbench.cache / (hashlib.sha256(key.encode()).hexdigest() + ".npy")
    path.parent.mkdir(parents=True)
    with h5py.File(shard, "r") as data:
        reference = data["reference"][row]
        original = data["mixture"][row, 0]
    estimate = reference.copy()
    estimate[0] = 200 * reference[0] + 3 * reference[1]
    assert np.max(np.abs(estimate[0])) > 1
    np.save(path, estimate)
    detail = workbench.scene(*selection)
    assert detail["estimate_available"]
    np.testing.assert_allclose(np.array(detail["coupling"])[0], [40000, 9, 0, 0], rtol=2e-6, atol=1e-12)
    raw = workbench.audio(*selection, "estimate", "FL", encoding="float32")
    signal, rate = sf.read(io.BytesIO(raw), dtype="float32")
    assert rate == 16000
    assert sf.info(io.BytesIO(raw)).subtype == "FLOAT"
    np.testing.assert_array_equal(signal, estimate[0])
    for encoding, gain in [("float32", 1), ("pcm16", AUDIO_GAIN)]:
        wav = workbench.audio(*selection, "mixture", "M0", encoding=encoding)
        read, _ = sf.read(io.BytesIO(wav), dtype="float32")
        np.testing.assert_allclose(read, original * gain, rtol=0, atol=1 / 32768)
    with pytest.raises(ValueError, match="未知试听编码"):
        workbench.audio(*selection, "reference", "FL", encoding="invalid")


def test_scene_preserves_fifth_speaker_and_unknown_coordinates(tmp_path):
    workbench = fixture_workbench(tmp_path)
    selection = ("pilot_v2", "val", "val-000000", 8, "identity", "")
    _, shard, row = workbench._scene(*selection[:3])
    speakers = [
        dict(zone="FL", position=[0.5, 0.9, 1.1], activity_intervals=[[0, 9]]),
        dict(zone="FR", position=[1.1, 0.9, 1.1], activity_intervals=[]),
        dict(zone="RL", position=[0.5, 1.8, 1.1], activity_intervals=[[5, 10]]),
        dict(zone="RR"),
        dict(zone=None, position=[0.8, 1.8, 1.1]),
    ]
    with h5py.File(shard, "r+") as data:
        metadata = json.loads(data["metadata"][row])
        data["metadata"][row] = json.dumps({**metadata, "sources": speakers})
    detail = workbench.scene(*selection)
    assert detail["speakers"][0]["active_intervals"] == [[0, 9]]
    assert detail["speakers"][1]["active_intervals"] == []
    assert detail["speakers"][3]["position"] is None
    assert detail["speakers"][4] == dict(zone=None, position=[.8, 1.8, 1.1], active_intervals=None)
    assert detail["coupling"] is None
    assert not workbench.cache.exists()
