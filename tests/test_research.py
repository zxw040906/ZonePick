import json
from pathlib import Path

import pytest

from test_training_console import fixture_workbench, wait_for
from zonepick.experiments import read_archive

ROOT = Path(__file__).resolve().parents[1]


def test_formal_mapping_and_development_filter():
    from zonepick.workbench.jobs import Jobs

    jobs = Jobs(ROOT, ROOT / "runs")
    catalog = jobs.research()
    published = json.loads(catalog.seed.read_text())["records"]
    expected = [1, 4, 8, 9, 11, 12, 14, 16, 17]
    assert list(published)[:len(expected)] == [f"EXP-{i:04d}" for i in expected]
    numbers = [row["number"] for row in published.values()]
    assert numbers == [f"EXP-{i:04d}" for i in range(1, 12)]
    assert all(row["question"] for row in published.values())
    assert all(row["analysis"] and row["conclusion"] for row in published.values())
    assert all(read_archive(jobs.archive, key)["experiment"]["visibility"] == "research" for key in published)
    assert catalog.get("EXP-0005") is None
    assert catalog.get("EXP-0017")["number"] == "EXP-0009"


def test_published_mechanism_comparison_without_local_state(tmp_path):
    from zonepick.workbench.evaluation_profiles import Collections, collection_detail
    from zonepick.workbench.jobs import Jobs

    jobs = Jobs(ROOT, tmp_path)
    owner = next(row["experiment_id"] for row in jobs.research().entries() if row["number"] == "EXP-0011")
    assert jobs.research().get(owner)["status"] == "completed"
    comparisons = {(row["scope"]["start"], len(row["results"])): row
                   for row in Collections(jobs).list(owner)}
    assert set(comparisons) == {(0, 10), (32, 10), (32, 4)}
    for start, scene_count, active_regions in ((0, 32, 84), (32, 128, 389)):
        comparison = comparisons[start, 10]
        assert len(comparison["protocol"]["scene_ids"]) == scene_count
        result = collection_detail(jobs, owner, comparison["id"])
        assert len(result["results"]) == 10
        contrasts = result["contrasts"]["si_sdr_db"]
        assert set(contrasts) == {"B−A", "D−C", "C−A", "D−B", "(D−C)−(B−A)"}
        assert all(row["rows"] == active_regions for row in contrasts.values())
        assert len(result["comparisons"]["si_sdr_db"]) == 9
        assert sum(item["summary"]["rtf"] is not None for item in result["results"]) == 5

    result = collection_detail(jobs, owner, comparisons[32, 4]["id"])
    assert [item["result"]["output_mode"] for item in result["results"]] == [
        "deployment", "frozen", "fixed", "adaptive_m0",
    ]
    for item in result["results"][2:]:
        assert item["summary"]["rtf"] is None
        assert item["summary"]["postprocess_rtf"] > 0
        assert item["summary"]["pesq_wb_failed"] == 1

    from zonepick.calibration import profile_id, profiles

    matched = result["results"][2]["gain_profile"]
    identifier = profile_id(matched)
    local = tmp_path / ".calibration"
    local.mkdir()
    (local / f"{identifier}.json").write_text(json.dumps(matched))
    assert sum(profile == matched for profile in profiles(ROOT, tmp_path)) == 1


def test_lifecycle_tags_and_reserved_numbers(tmp_path):
    wb = fixture_workbench(tmp_path)
    catalog = wb.jobs.research()
    tag, = catalog.mutate(dict(action="tag", name="声学诊断"))["tags"]
    first = catalog.mutate(dict(action="create", fields={"title": "第一项", "tags": [tag]}))
    key = first["id"]
    assert wb.experiment(key)["runs"] == []
    with pytest.raises(ValueError, match="关联"):
        catalog.mutate(dict(action="tag", id=tag, name=""))
    changed = catalog.mutate(dict(action="edit", id=key, revision=1,
                                  fields={"title": "修改名称", "status": "completed", "tags": []}))
    assert changed["revision"] == 2 and catalog.get(key)["title"] == "修改名称"
    with pytest.raises(ValueError, match="刷新"):
        catalog.mutate(dict(action="edit", id=key, revision=1, fields={"title": "覆盖"}))
    catalog.mutate(dict(action="tag", id=tag, name="新名称"))
    catalog.mutate(dict(action="tag", id=tag, name=""))
    catalog.mutate(dict(action="trash", id=key, revision=2))
    assert not catalog.entries() and catalog.entries(trash=True)[0]["number"] == "EXP-0001"
    catalog.mutate(dict(action="restore", id=key, revision=3))
    assert catalog.get(key)["title"] == "修改名称"
    catalog.mutate(dict(action="trash", id=key, revision=4))
    catalog.mutate(dict(action="purge", id=key, revision=5, confirm="EXP-0001"))
    assert catalog.get(key, include_deleted=True) is None
    assert catalog.mutate(dict(action="create", fields={"title": "下一项"}))["number"] == "EXP-0002"


def test_plan_owns_cpu_training_and_classical_comparison(tmp_path):
    wb = fixture_workbench(tmp_path)
    jobs = wb.jobs
    owner = jobs.research().mutate({"action": "create", "fields": {"title": "四区对照"}})["id"]
    job = jobs.start(dict(dataset="pilot_v2", device="cpu", steps=2, experiment_id=owner))
    assert job["experiment_id"] == owner
    run_id = job["run_id"]
    def done(identifier):
        current = jobs.get(identifier)
        if current["status"] == "failed" or current.get("archive_failure"):
            pytest.fail(jobs.log(identifier)["text"] + str(current.get("archive_failure")))
        return current["status"] == "archived"

    wait_for(lambda: done(run_id))
    assert read_archive(wb.archive, owner)["runs"][0]["metadata"]["run_id"] == run_id
    cpu = jobs.evaluate_classical(owner, "pilot_v2", 8, 1)["run_id"]
    wait_for(lambda: done(cpu))
    assert len(read_archive(wb.archive, owner)["runs"]) == 2
    assert all(not entry["eligible"] for entry in wb.results.historical_checkpoints()
               if entry["id"].startswith(run_id))


def test_saved_audio_provenance_is_separate_from_note(tmp_path):
    wb = fixture_workbench(tmp_path)
    run = wb.jobs.start(dict(dataset="pilot_v2", steps=1))["run_id"]
    wait_for(lambda: wb.jobs.get(run)["status"] == "pending")
    saved = wb.results.save(run, title="备注测试", note="用户原文", category="neural", options=["audio"])
    assert wb.jobs.get(run)["archive_note"] == "用户原文"
    detail = wb.experiment(saved["experiment_id"])
    assert "用户原文" in detail["description"] and "试听场景" not in detail["description"]
    attachment = json.loads(wb.attachment(saved["experiment_id"], run, "audio.json").read_text())
    assert attachment["scene_id"] == "val-000000" and attachment["gain"] == .25
