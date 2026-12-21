"""训练任务、显式归档和存储边界的独立工作台验收。"""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import h5py
import numpy as np
import pytest

from zonepick.training.config import TrainingConfig, add_train_arguments
from zonepick.workbench import jobs
from zonepick.workbench.series import training_series
from zonepick.web.workbench import Workbench
from zonepick.experiments import read_archive

ROOT = Path(__file__).resolve().parents[1]


def fixture_workbench(root, *, samples=512):
    root.mkdir(exist_ok=True)
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "-c", "user.name=ZonePick Test", "-c", "user.email=test@example.com",
                    "commit", "-qm", "isolated fixture", "--allow-empty"], check=True)
    shutil.copytree(ROOT / "configs", root / "configs", ignore=shutil.ignore_patterns("local"))
    archive = root / "experiments"
    archive.mkdir()
    header = (ROOT / "experiments/INDEX.csv").read_text().splitlines()[0]
    (archive / "INDEX.csv").write_text(header + "\n")
    scenes = root / "data/scenes/pilot_v2"
    dataset = dict(dataset_version="pilot_v2", split_hash="a"*64, code_commit="b"*40,
                   development_validation=True, evaluation_protocol="physical-M0-reverberant-v1",
                   seed=42, sample_rate=16000, samples=samples, shard_size=4, domain="test-fixture",
                   counts={"train":4,"val":4,"test":4})
    data = np.random.default_rng(12).normal(0, .02, (4, 10, samples)).astype("float32")
    target = data[:, :4].copy()
    target[:, 2:] = 0
    for split in dataset["counts"]:
        (scenes / split).mkdir(parents=True)
        with h5py.File(scenes / split / "000000.h5", "w") as shard:
            shard["mixture"] = data
            shard["reference"] = target
            shard["metadata"] = [json.dumps(dict(scene_id=f"{split}-{i:06d}", snr_db=5,
                target_snr_db=5, language="zh", sources=[], occupied=["FL", "FR"])) for i in range(4)]
    (scenes / "dataset_info.json").write_text(json.dumps(dict(config=dataset, quality=dict(bytes=51200))))
    return Workbench(root, root / "runs", lambda: {})


def wait_for(callback, timeout=45):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        value = callback()
        if value:
            return value
        time.sleep(.03)
    pytest.fail("isolated worker did not reach expected state")


def test_configuration_cli_roundtrip_and_budget(tmp_path):
    config = TrainingConfig.parse(dict(dataset="pilot_v2", lr=0.002, seed=11, lr_decay=.97,
                                       epochs=1, steps=100, keep_every=4))
    parser = argparse.ArgumentParser()
    add_train_arguments(parser)
    assert vars(parser.parse_args(config.argv()[1:])) == asdict(config)
    wb = fixture_workbench(tmp_path)
    plan = wb.jobs.resolve(asdict(config))
    assert plan["planned_steps"] == 2 and plan["samples"] == 4 and plan["timezone"] == "Asia/Hong_Kong"
    assert "train-config" in plan["command"] and "--lr-decay 0.97" in plan["direct_command"]
    interrupted = wb.jobs.directory("interrupted-fixture")
    interrupted.mkdir(parents=True)
    jobs.dump(interrupted / "job.json", dict(kind="train", status="running", started_at=time.time(),
              pid=1, run_id=interrupted.name, project=str(tmp_path), nonce="test", process_started="wrong"))
    assert wb.jobs.get(interrupted.name)["status"] == "failed"
    with pytest.raises(ValueError, match="已核实"):
        wb.jobs.stop(interrupted.name)
    with pytest.raises(ValueError):
        wb.jobs.resolve(asdict(config) | dict(model_name="spatialnet_small", mic_count=4))
    with pytest.raises(ValueError):
        wb.jobs.resolve(asdict(config) | dict(dataset="../pilot_v2"))


def test_worker_stopped_before_first_update_can_be_retried(tmp_path, monkeypatch):
    from zonepick.training import train

    wb = fixture_workbench(tmp_path)
    directory = wb.jobs.directory("zero-updates")
    directory.mkdir(parents=True)
    jobs.dump(directory / "job.json", dict(run_id=directory.name, kind="train", status="running",
        project=str(tmp_path), nonce="test", resolved={"dataset": "pilot_v2"}))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train, "train", lambda *a, **kw: dict(start_step=1000, end_step=1000, stop_reason="signal"))
    monkeypatch.setattr(jobs.signal, "signal", lambda *_: None)
    jobs.worker(directory, "test")
    job = wb.jobs.get(directory.name)
    assert job["status"] == "cancelled"
    assert job["result"] == dict(start_step=1000, end_step=1000, stop_reason="signal", train_steps=0)
    assert not (directory / "publication").exists()


def test_gpu_mapping_busy_and_lock(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import torch
    from zonepick.workbench import devices

    wb = fixture_workbench(tmp_path)
    config = tmp_path / "configs/local/gpu.json"
    config.parent.mkdir()
    uuid = "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    bus = "00000000:81:00.0"
    config.write_text(json.dumps({"allowed": [{"uuid": uuid, "bus": bus}]}))
    free = f"0, RTX, {uuid}, {bus}, 1, 24576, 24575, 0"
    other = "1, RTX, GPU-ffffffff-bbbb-cccc-dddd-eeeeeeeeeeee, 00000000:C1:00.0, 1, 24576, 24575, 0"
    host = [f"{free}\n{other}"]
    monkeypatch.setattr(devices.subprocess, "check_output", lambda *a, **kw: host[0])
    gpu = devices.select(tmp_path, "cuda:0", require_idle=True)
    assert gpu["uuid"] == uuid and gpu["authorized"]
    assert len(wb.jobs.settings()["gpus"]) == 2
    with pytest.raises(ValueError, match="未授权"):
        wb.jobs.start(dict(dataset="pilot_v2", device="cuda:1", steps=1))

    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    props = SimpleNamespace(uuid=uuid[4:], pci_bus_id=0x81, pci_device_id=0, pci_domain_id=0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _index: props)
    devices.verify_mapping(gpu)
    props.pci_bus_id = 0xC1
    with pytest.raises(ValueError, match="逻辑 CUDA"):
        devices.verify_mapping(gpu)

    monkeypatch.setattr(wb.jobs, "_spawn", lambda _kind, plan, _fd: plan)
    cfg = dict(dataset="pilot_v2", device="cuda:0", steps=1)
    with jobs.lock(devices.lock_path(tmp_path, gpu), blocking=False):
        with pytest.raises(ValueError, match="单卡任务"):
            wb.jobs.start(cfg)
    assert wb.jobs.start(cfg)["physical_gpu"]["uuid"] == uuid
    assert wb.jobs.start(cfg)["resolved"]["device"] == "cuda:0"
    for row in (free.replace("81:00.0", "C1:00.0"), free.replace(", 1, 24576", ", 200, 24576")):
        host[0] = row
        with pytest.raises(ValueError):
            wb.jobs.start(cfg)
    host[0] = f"{free}\n{other}"
    config.write_text(json.dumps({"allowed": [{"uuid": uuid, "bus": bus},
                                              {"uuid": other.split(", ")[2], "bus": "00000000:C1:00.0"}]}))
    assert all(row["authorized"] and row["available"] for row in devices.inventory(tmp_path))
    with jobs.gpu_training(tmp_path, "cuda:0"):
        with pytest.raises(ValueError, match="单卡任务"):
            wb.jobs.start(cfg | {"device": "cuda:1"})
        with pytest.raises(ValueError, match="单卡任务"):
            with jobs.gpu_training(tmp_path, "cuda:1"):
                pytest.fail("second GPU acquired the project lock")
    plan = wb.jobs.start(cfg | {"device": "cuda:1"})
    assert plan["physical_gpu"]["index"] == 1 and plan["resolved"]["device"] == "cuda:0"
    props.uuid = plan["physical_gpu"]["uuid"][4:]
    devices.verify_mapping(plan["physical_gpu"])


def test_detached_cpu_stop_resume_and_idempotent_archive(tmp_path):
    wb = fixture_workbench(tmp_path)
    manager = wb.jobs
    payload = dict(dataset="pilot_v2", steps=50000, batch_size=1, validation_interval=10, validation_samples=1)
    run_id = manager.start(payload)["run_id"]
    # 新实例代表 Web 服务重启，读取磁盘状态及实际进程身份。
    restarted = Workbench(tmp_path, tmp_path / "runs", lambda: {})
    assert restarted.jobs.get(run_id)["status"] == "running"
    with pytest.raises(ValueError, match="配置"):
        manager.start(payload)
    def after_update():
        state = restarted.jobs.get(run_id)
        if state["status"] == "failed":
            pytest.fail(restarted.jobs.log(run_id)["text"])
        return state.get("progress", {}).get("step", 0) >= 1
    wait_for(after_update)
    restarted.jobs.stop(run_id)
    wait_for(lambda: restarted.jobs.get(run_id)["status"] == "pending")
    stopped = restarted.jobs.get(run_id)
    assert stopped["result"]["stop_reason"] == "signal" and stopped["result"]["train_steps"] > 0
    assert read_archive(wb.archive) == []
    assert sorted(p.name for p in (tmp_path / "checkpoints" / run_id).glob("*.pt")) == ["best.pt", "latest.pt"]
    next_id = manager.start(payload | dict(steps=3, resume=f"{run_id}.latest.pt",
                                          keep_recent=1, keep_every=1))["run_id"]
    wait_for(lambda: manager.get(next_id)["status"] in ("pending", "failed"))
    resumed = manager.get(next_id)
    assert resumed["status"] == "pending", manager.log(next_id)["text"]
    assert resumed["result"]["start_step"] == stopped["result"]["end_step"]
    params = dict(title="CPU 控制台回归", purpose="检查归档", category="neural", options=["best", "latest"])
    group, = training_series(manager)
    assert group["visibility"] == "development"
    assert [stage["run_id"] for stage in group["stages"]] == [run_id, next_id]
    assert group["step"] == resumed["result"]["end_step"]
    assert group["stages"][1]["parent_sha256"] == group["stages"][0]["latest"]["sha256"]
    boundary = [(row["step"], row["split"]) for row in group["history"]]
    assert len(boundary) == len(set(boundary))
    assert wb.results.preview(next_id, [])["series"]["parent_experiment"] is None
    with pytest.raises(ValueError, match="上一阶段"):
        wb.results.save(next_id, **params, join_series=True)
    with pytest.raises(ValueError, match="仍被"):
        wb.results.discard(run_id, confirm=True)
    pending_eval = manager.evaluate(run_id, 1)["run_id"]
    wait_for(lambda: manager.get(pending_eval)["status"] in ("pending", "failed"))
    assert manager.get(pending_eval)["status"] == "pending", manager.log(pending_eval)["text"]
    first = wb.results.save(run_id, **params)
    assert manager.get(pending_eval)["experiment_id"] == first["experiment_id"]
    original = read_archive(wb.archive, first["experiment_id"])["runs"][0]
    assert wb.results.preview(next_id, [])["series"]["parent_experiment"] == first["experiment_id"]
    save = wb.results.save(next_id, **params, join_series=True, note="续训阶段确认")
    assert save == first and wb.results.save(next_id, **params, join_series=True) == save
    assert len(read_archive(wb.archive)) == 1
    runs = wb.experiment(save["experiment_id"])["runs"]
    assert all(runs[0][key] == value for key, value in original.items())
    assert runs[1]["statistics.json"]["training_series_stage"] == 2
    assert "续训阶段确认" in runs[1]["stage_review"]
    archived_only = Workbench(tmp_path, tmp_path / "unmounted-runs", lambda: {})
    restored, = training_series(archived_only.jobs)
    assert [stage["run_id"] for stage in restored["stages"]] == [run_id, next_id]
    assert restored["history"] == group["history"]
    metadata = runs[1]["metadata"]
    checkpoint = manager.checkpoint(metadata["checkpoint"]["id"])
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == metadata["checkpoint"]["sha256"]
    assert all(not item["eligible"] for item in wb.results.historical_checkpoints() if item["id"].startswith("archived-"))
    continued = manager.start(payload | dict(steps=1, resume=f"{next_id}.latest.pt"))["run_id"]
    wait_for(lambda: manager.get(continued)["status"] in ("archived", "failed"))
    automatic = manager.get(continued)
    assert automatic["status"] == "archived", manager.log(continued)["text"]
    assert automatic["experiment_id"] == first["experiment_id"]
    assert (tmp_path/"checkpoints"/continued/"latest.pt").is_file()
    assert not (tmp_path/"checkpoints"/f"archived-{continued}").exists()
    original_stage = wb.experiment(first["experiment_id"])["runs"][-1]["metadata"]
    wb.results.add_attachments(continued, ["latest", "log"])
    assert (tmp_path/"checkpoints"/f"archived-{continued}"/"latest.pt").is_file()
    attached = wb.experiment(first["experiment_id"])["runs"][-1]
    assert attached["metadata"] == original_stage and "console.log" in attached["attachments"]
    protected = wb.results.reference_details()
    assert f"{continued}.latest.pt" in protected
    evaluation = manager.evaluate(continued, 1)["run_id"]
    wait_for(lambda: manager.get(evaluation)["status"] in ("archived", "failed"))
    assert manager.get(evaluation)["status"] == "archived", manager.log(evaluation)["text"]
    records = wb.evaluations(first["experiment_id"])["records"]
    assert len(records) == 2
    record = next(item for item in records if item["identity"]["stage"] == continued)
    assert record["run_id"] == evaluation and record["summary"]
    assert manager.evaluate(continued, 1)["status"] == "reused"
    assert len(read_archive(wb.archive)) == 1



def test_cache_preview_reuse_invalidation_and_path_protection(tmp_path):
    wb = fixture_workbench(tmp_path)
    args = ("pilot_v2", "val", "val-000000", 8, "identity")
    assert wb.scene(*args, render=True)["estimate_available"]
    cache, = wb.cache.glob("*.npy")
    stamp = cache.stat().st_mtime_ns
    wb.scene(*args, render=True)
    assert cache.stat().st_mtime_ns == stamp
    shard = wb.scenes / "pilot_v2/val/000000.h5"
    shard.touch()
    wb.scene(*args, render=True)
    assert len(list(wb.cache.glob("*.npy"))) == 2
    protected = tmp_path / "outside.npy"
    protected.write_bytes(b"preserve this")
    (wb.cache / ("a"*64 + ".npy")).symlink_to(protected)
    preview = wb.results.cleanup(days=0)
    assert len(preview["candidates"]) == 2 and cache.exists()
    with pytest.raises(ValueError, match="重新预览"):
        wb.results.cleanup(days=0, expected=[dict(name="../../outside.npy")])
    assert wb.results.cleanup(days=0, expected=preview["candidates"])["removed"] == 2
    assert protected.read_bytes() == b"preserve this"
    historical = tmp_path / "checkpoints" / "old-run"
    historical.mkdir(parents=True)
    stale = historical / "latest.pt"
    stale.write_bytes(b"isolated historical checkpoint")
    (historical / "escape.pt").symlink_to(protected)
    candidates = wb.results.historical_checkpoints()
    assert [row["id"] for row in candidates] == ["old-run.latest.pt"]
    # 浏览器 JSON 往返后纳秒时间戳仍能精确比对。
    assert wb.results.historical_checkpoints(json.loads(json.dumps(candidates)))["removed"] == 1
    assert protected.read_bytes() == b"preserve this"


def test_completed_training_publication_retry(tmp_path, monkeypatch):
    from zonepick.training.config import TrainingConfig
    from zonepick.training import publication
    from zonepick.training.train import train

    wb = fixture_workbench(tmp_path)
    manager = wb.jobs
    monkeypatch.chdir(tmp_path)
    payload = dict(dataset=str(wb.scenes / "pilot_v2"), steps=2, validation_samples=1)
    config = TrainingConfig.parse(payload)
    first = train(config.dataset, **config.kwargs())
    manager.record_cli_training(config, first)
    owner = wb.results.save(first["run_id"], title="测试", category="neural", options=[])
    config = TrainingConfig.parse(payload | dict(resume=first["checkpoint"], validate_initial=True))

    def unavailable(_directory):
        raise OSError("publication unavailable")

    with monkeypatch.context() as patch:
        patch.setattr("zonepick.training.train.publish", unavailable)
        result = train(config.dataset, **config.kwargs())
    manager.record_cli_training(config, result)
    run_id = result["run_id"]
    assert result["end_step"] == 4
    assert manager.get(run_id)["status"] == "publication_failed"
    assert all(not item["eligible"] for item in wb.results.historical_checkpoints()
               if item["id"].startswith(run_id))
    with pytest.raises(ValueError):
        wb.results.discard(run_id, confirm=True)
    history = manager.directory(run_id) / "training_history.csv"
    original = history.read_bytes()
    history.unlink()
    with pytest.raises(FileNotFoundError):
        manager.retry_publication(run_id)
    history.write_bytes(original)

    append = wb.results.__class__.auto_append
    def archive_failure(self, stage):
        raise OSError("archive unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(wb.results.__class__, "auto_append", archive_failure)
        job = manager.retry_publication(run_id)
        assert job["status"] == "pending" and job["archive_failure"] == "archive unavailable"
    assert wb.results.__class__.auto_append is append
    assert manager.retry_publication(run_id)["experiment_id"] == owner["experiment_id"]
    assert manager.retry_publication(run_id)["status"] == "archived"
    assert len(read_archive(wb.archive, owner["experiment_id"])["runs"]) == 2
    group, = training_series(manager)
    assert len([row for row in group["history"] if row["split"] == "val" and row["step"] == 2]) == 1
    assert publication.publish(manager.directory(run_id)).is_dir()


def test_group_warm_start_uses_pinned_source_and_new_optimizer(tmp_path):
    import torch

    from zonepick.evaluation.incremental import file_sha
    from zonepick.training.train import read_checkpoint
    from zonepick.workbench.groups import Groups

    wb = fixture_workbench(tmp_path)
    manager = wb.jobs
    owner = manager.research().mutate(dict(action="create", fields={"title": "预训练回归"}))["id"]
    payload = dict(dataset="pilot_v2", steps=1, batch_size=1, validation_samples=1)
    baseline = manager.start(payload)["run_id"]
    wait_for(lambda: manager.get(baseline)["status"] in {"pending", "failed"})
    initial = manager.get(baseline)
    assert initial["status"] == "pending", manager.log(baseline)["text"]
    source = initial["result"]["latest_checkpoint_id"]
    path = manager.checkpoint(source)
    digest = file_sha(path)
    config = payload | dict(warm_start=source, source_sha256=digest)
    groups = Groups(manager)
    group = groups.mutate(dict(action="create", experiment_id=owner, name="实验组 A", config=config))
    group = groups.mutate(dict(action="edit", experiment_id=owner, id=group["id"], name="更新显示名称"))
    clone = groups.mutate(dict(action="copy", experiment_id=owner, id=group["id"], name="实验组 B"))
    assert clone["id"] != group["id"] and clone["config"] == group["config"]
    assert manager.resolve(config)["pretrained_source"] == dict(id=source, sha256=digest, step=1)
    with pytest.raises(ValueError, match="SHA-256"):
        manager.resolve(config | dict(source_sha256="0" * 64))
    run = manager.start(config | dict(experiment_id=owner, group_id=group["id"]))["run_id"]
    wait_for(lambda: manager.get(run)["status"] in {"archived", "publication_failed", "failed"})
    child = manager.get(run)
    assert child["status"] == "archived", manager.log(run)["text"]
    assert child["result"]["start_step"] == 0 and child["result"]["group_id"] == group["id"]
    assert child["result"]["pretrained_source"]["sha256"] == digest
    archived, = read_archive(wb.archive, owner)["runs"]
    assert archived["statistics.json"]["group_id"] == group["id"]
    assert archived["statistics.json"]["pretrained_source"]["sha256"] == digest
    state = read_checkpoint(manager.checkpoint(child["result"]["latest_checkpoint_id"]))
    assert state["step"] == 1
    assert all(int(value["step"].item()) == 1 for value in state["optimizer"]["state"].values())
    assert torch.isfinite(next(iter(state["model"].values()))).all()
    assert file_sha(path) == digest and group["id"] in wb.results.reference_details()[source]
    assert len(training_series(manager)) == 2
    with pytest.raises(ValueError, match="锁定"):
        groups.mutate(dict(action="edit", experiment_id=owner, id=group["id"], name=group["name"],
                           config=config | dict(seed=5)))


def test_archived_run_recycle_bin_preserves_checkpoint_and_allows_restore(tmp_path):
    wb = fixture_workbench(tmp_path)
    run_id = "archived-wrong-run"
    directory = wb.jobs.directory(run_id)
    directory.mkdir(parents=True)
    weights = wb.results.checkpoint_dir(run_id)
    weights.mkdir(parents=True)
    checkpoint = weights / "latest.pt"
    checkpoint.write_bytes(b"test checkpoint")
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    identifier = f"{run_id}.latest.pt"
    cfg = asdict(TrainingConfig.parse({"dataset": "pilot_v2"}))
    jobs.dump(directory / "job.json", dict(kind="train", status="archived", config=cfg,
              run_id=run_id, date="2026-12-06", result=dict(end_step=4198,
              latest_checkpoint_id=identifier, latest_checkpoint_sha256=digest)))

    assert [row["id"] for row in wb.models()] == [identifier]
    with pytest.raises(ValueError, match="失效原因"):
        wb.results.set_run_invalidation(run_id, True, " ")
    state = wb.results.set_run_invalidation(run_id, True, "训练预算选错")
    assert state["status"] == "invalidated"
    assert wb.jobs.get(run_id)["status"] == "archived"
    assert wb.models() == []
    assert wb.checkpoints(include_id=identifier) == []
    assert all(item["id"] != identifier for item in wb.jobs.settings()["resumes"])
    recycled, = wb.models(include_invalidated=True)
    assert recycled["invalidation"] == state
    assert recycled["can_invalidate"]
    assert training_series(wb.jobs) == []
    with pytest.raises(ValueError, match="所属运行已失效"):
        wb.jobs.resolve(cfg | {"resume": identifier})
    assert checkpoint.read_bytes() == b"test checkpoint"

    assert wb.results.set_run_invalidation(run_id, False) is None
    assert wb.jobs.get(run_id)["last_invalidation"]["reason"] == "训练预算选错"
    assert [row["id"] for row in wb.models()] == [identifier]
    assert checkpoint.read_bytes() == b"test checkpoint"


def test_gpu_queue_persists_fifo_and_controls(tmp_path, monkeypatch):
    from zonepick.workbench import devices

    manager = fixture_workbench(tmp_path).jobs
    gpu = dict(index=1, uuid="GPU-test", bus="00000000:C1:00.0", available=False,
               authorized=True, free=0)
    monkeypatch.setattr(devices, "inventory", lambda _project: [gpu])
    monkeypatch.setattr(devices, "compute_pids", lambda _gpu: set())
    monkeypatch.setattr(manager.queue, "arm", lambda: None)
    config = dict(dataset="pilot_v2", device="cuda:1", steps=1)
    first = manager.start(config, enqueue=True)["run_id"]
    second = manager.start(config | {"seed": 43}, enqueue=True)["run_id"]
    with pytest.raises(ValueError, match="尚无"):
        manager.queue.set_concurrency(2)
    manager.queue.dispatch_once()
    assert manager.get(first)["status"] == "queued"
    assert "当前有负载" in manager.get(first)["waiting_reason"]
    assert "waiting_reason" not in manager.get(second)
    assert manager.queue.edit(first, "pause")["status"] == "paused"
    assert manager.queue.edit(first, "start")["status"] == "queued"
    assert manager.queue.edit(second, "cancel")["status"] == "cancelled"
    new = jobs.Jobs(tmp_path, manager.root)
    assert not new.queue.status()["armed"]
    assert new.get(first)["status"] == "queued"
    gpu.update(available=True, free=24000)
    launched = []

    def launch(directory, job, fds):
        launched.append((directory.name, job["resolved"]["device"], len(fds)))
        jobs.dump(directory / "job.json", job | {"status": "pending"})

    monkeypatch.setattr(new, "_launch", launch)
    new.queue.dispatch_once()
    assert launched == [(first, "cuda:0", 2)]
    assert new.get(second)["status"] == "cancelled"


def test_dual_reservation_is_atomic_and_rejects_foreign_gpu_processes(tmp_path, monkeypatch):
    from zonepick.workbench import devices, gpu_queue

    physical = [dict(index=index, uuid=f"GPU-{index}", bus=f"00000000:{bus}:00.0",
                     available=True, used=1, free=24126, authorized=True)
                for index, bus in enumerate(("81", "C1"))]
    monkeypatch.setattr(devices, "inventory", lambda _project: physical)
    usage = {}
    monkeypatch.setattr(devices, "compute_memory", lambda _gpu: usage)
    monkeypatch.setattr(jobs, "live", lambda _job, _path: True)
    monkeypatch.setattr(gpu_queue, "visible_pids", lambda pid: {pid})
    monkeypatch.setattr(gpu_queue, "estimate", lambda _project, _plan, _gpu: 10000)
    runs = [tmp_path / str(i) for i in range(3)]
    for run in runs:
        run.mkdir()
        jobs.dump(run / "job.json", {"pid": 42 + int(run.name)})

    def plan(index):
        return dict(config=dict(device=f"cuda:{index}"), physical_gpu=physical[index])

    import os
    from contextlib import contextmanager

    @contextmanager
    def launched(run):
        with gpu_queue.reserve(tmp_path, plan(1), 2, run) as fds:
            inherited = [os.dup(fd) for fd in fds]
        try:
            yield
        finally:
            for fd in inherited:
                os.close(fd)

    with launched(runs[0]):
        with pytest.raises(gpu_queue.Waiting, match="另一张物理 GPU"):
            with gpu_queue.reserve(tmp_path, plan(0), 2, runs[1]):
                pytest.fail("second GPU acquired")
        usage[99] = 100
        with pytest.raises(gpu_queue.Waiting, match="外部"):
            with gpu_queue.reserve(tmp_path, plan(1), 2, runs[1]):
                pytest.fail("foreign process bypassed")
        usage.clear()
        with pytest.raises(gpu_queue.Waiting, match="核实"):
            with gpu_queue.reserve(tmp_path, plan(1), 2, runs[1]):
                pytest.fail("unconfirmed owner admitted a second task")
        usage[42] = 2000
        physical[1].update(used=2001, free=22126)
        with launched(runs[1]):
            with pytest.raises(gpu_queue.Waiting, match="已满"):
                with gpu_queue.reserve(tmp_path, plan(1), 2, runs[2]):
                    pytest.fail("third worker bypassed capacity")
        physical[1].update(free=20000)
        with pytest.raises(gpu_queue.Waiting, match="显存不足"):
            with gpu_queue.reserve(tmp_path, plan(1), 2, runs[1]):
                pytest.fail("reservation exceeded free memory")


def test_storage_cache_policy_and_busy_guard(tmp_path):
    from zonepick.workbench.jobs import lock

    wb = fixture_workbench(tmp_path)
    wb.cache.mkdir(parents=True)
    paths = [wb.cache / (letter * 64 + ".npy") for letter in "abc"]
    for age, path in zip((9, 5, 1), paths):
        path.write_bytes(b"data")
        stamp = time.time() - age * 86400
        os.utime(path, (stamp, stamp))
    limit = paths[-1].stat().st_blocks * 512 / 2**30
    preview = wb.results.cleanup(days=7, gib=limit)
    assert [item["reason"] for item in preview["candidates"]] == ["达到保留天数", "超过容量上限"]
    with pytest.raises(ValueError, match="重新预览"):
        wb.results.cleanup(days=8, gib=limit, expected=preview["digest"])
    with lock(wb.jobs.root / ".evaluation-cache.lock", shared=True):
        with pytest.raises(ValueError, match="正在使用缓存"):
            wb.results.cleanup(days=7, gib=limit, expected=preview["digest"])
    assert all(p.exists() for p in paths)
    assert wb.results.cleanup(days=7, gib=limit, expected=preview["digest"])["removed"] == 2
    assert paths[-1].exists()
    assert not wb.results.cleanup()["candidates"]
