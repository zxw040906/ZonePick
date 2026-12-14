import pytest

from test_training_console import fixture_workbench, wait_for
from zonepick.web.workbench import Workbench
from zonepick.workbench.groups import Groups
from zonepick.workbench.workflows import Workflows


def workflow_fixture(wb, gates):
    owner = wb.jobs.research().mutate(dict(action="create", fields={"title": "隔离 CPU 对照"}))["id"]
    group = Groups(wb.jobs).mutate(dict(action="create", experiment_id=owner, name="CPU 组", role="baseline",
        config=dict(dataset="pilot_v2", device="cpu", model_name="neural_baseline_v0", steps=1, crop_seconds=.032,
                    batch_size=1, validation_samples=1, validation_interval=1)))
    service = Workflows(wb)
    flow = service.create(dict(id=owner, name="隔离流程", groups=[group["id"]], confirm=gates, role="latest",
        scope=dict(split="val", start=0, limit=1, metrics=[])))
    return service, owner, group, flow


def command(service, row, action, **options):
    return service.mutate(dict(id=row["experiment"], workflow=row["id"], revision=row["revision"], action=action, **options))


def await_stage(service, flow, status, stage, timeout=60):
    def check():
        row = service.get(flow["experiment"], flow["id"])
        if row["status"] == "failed" and (status, stage) != ("failed", row["stage"]):
            pytest.fail(row["error"])
        return row if (row["status"], row["stage"]) == (status, stage) else None

    return wait_for(check, timeout=timeout)


def test_workflow_recovers_launched_run_without_id_and_keeps_verified_revision(tmp_path):
    wb = fixture_workbench(tmp_path)
    service, owner, group, flow = workflow_fixture(wb, ["checkpoint", "evaluation", "analysis", "archive"])
    assert wb.jobs.list() == []
    submitted = wb.jobs.start(group["config"] | {"experiment_id": owner, "group_id": group["id"]},
                              enqueue=True, submission_key=service.key(flow, 0))
    # Model the exact persisted state after submission and before workflow link publication.
    flow.update(status="running", worker="lost-coordinator")
    service.save(flow)
    restarted = Workbench(tmp_path, tmp_path / "runs", lambda: {})
    service = Workflows(restarted)
    interrupted = service.get(owner, flow["id"])
    assert interrupted["status"] == "interrupted" and interrupted["child"] is None
    command(service, interrupted, "resume")
    with pytest.raises(ValueError, match="状态已变化"):
        command(service, interrupted, "resume")

    checkpoint = await_stage(service, flow, "waiting", "checkpoint")
    assert checkpoint["training"][0]["run_id"] == submitted["run_id"]
    assert [row["run_id"] for row in restarted.jobs.list()] == [submitted["run_id"]]

    train = restarted.jobs.get(submitted["run_id"])
    weight = restarted.jobs.checkpoint(train["result"]["latest_checkpoint_id"])
    held = weight.with_suffix(".test-fixture")
    weight.rename(held)
    try:
        command(service, checkpoint, "approve")
        failed = await_stage(service, flow, "failed", "checkpoint")
        assert "检查点" in failed["error"]
    finally:
        held.rename(weight)
    command(service, failed, "retry")
    evaluation = await_stage(service, flow, "waiting", "evaluation")
    assert evaluation["checkpoints"][0]["stage"] == submitted["run_id"]
    assert evaluation["evaluation_preview"]["controls"]["scene_ids"] == ["val-000000"]
    with pytest.raises(ValueError, match="预览"):
        command(service, evaluation, "approve", preview_digest="stale")
    command(service, evaluation, "approve", preview_digest=evaluation["evaluation_preview"]["digest"])
    analysis = await_stage(service, flow, "waiting", "analysis")
    assert analysis["evaluations"][0]["revision"] == 1
    command(service, analysis, "approve")
    archive = await_stage(service, flow, "waiting", "archive")
    assert archive["analysis"]["stats"][0]["scenes"] == 1
    assert not service.report_path(archive).exists()
    command(service, archive, "approve")
    await_stage(service, flow, "completed", "archive")
    report = service.report(owner, flow["id"])
    assert report["checkpoints"][0]["sha256"] == evaluation["checkpoints"][0]["sha256"]
    assert report["evaluations"] == archive["evaluations"]
    assert len(restarted.jobs.list()) == 2
    portable = Workflows(Workbench(tmp_path, tmp_path / "empty-runs", lambda: {}))
    assert portable.list(owner) == []
    assert portable.reports(owner) == [{"id": flow["id"], "date": report["date"]}]
    assert portable.report(owner, flow["id"]) == report
