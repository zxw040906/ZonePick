import json

import pytest

from test_training_console import fixture_workbench
from zonepick.datasets.generate import digest


def test_training_plan_checks_manifest_shards_and_existing_overlap(tmp_path):
    wb = fixture_workbench(tmp_path)
    dataset = wb.scenes / "pilot_v2"
    dataset_info = dataset / "dataset_info.json"
    manifest_path = dataset / "split_manifest.json"
    config = dict(dataset="pilot_v2", validation_samples=1)
    unknown = {row["key"]: row for row in wb.jobs.preview(config)["checks"]}
    assert unknown["split"]["state"] == unknown["overlap"]["state"] == "unknown"

    manifest = {"speakers": {"train": {"aishell3:test": []}}, "dataset_version": "pilot_v2"}
    manifest_path.write_text(json.dumps(manifest))
    info = json.loads(dataset_info.read_text())
    info["config"]["split_hash"] = digest(manifest)
    info["quality"].update(speaker_overlap=0, speech_path_overlap=0, noise_recording_overlap=0)
    dataset_info.write_text(json.dumps(info))
    plan = {row["key"]: row for row in wb.jobs.preview(config)["checks"]}
    assert plan["split"]["state"] == plan["shards"]["state"] == "verified"
    assert plan["overlap"]["state"] == "recorded"
    result = wb.datasets(details=True)["versions"][0]["inventory"]
    assert result["manifest"]["matches"] and result["manifest"]["corpora"] == ["aishell3"]
    assert result["master_channels"] == 10 and 6 in result["layouts"]

    shard = dataset / "val" / "000000.h5"
    moved = shard.with_suffix(".fixture")
    shard.rename(moved)
    with pytest.raises(ValueError, match="val 分片文件清单"):
        wb.jobs.preview(config)
    moved.rename(shard)

    manifest["speakers"]["val"] = {"aishell3:changed": []}
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="登记摘要不符"):
        wb.jobs.start(config)
    assert wb.jobs.list() == []

    info["config"]["split_hash"] = digest(manifest)
    info["quality"]["speaker_overlap"] = 1
    dataset_info.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="跨划分资源交集"):
        wb.jobs.preview(config)
