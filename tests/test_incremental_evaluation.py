"""实验内评测、预测缓存、迁移和不可覆盖的修订。"""
import csv
import hashlib
from pathlib import Path

import h5py
import pytest
import torch

from test_training_console import fixture_workbench
from zonepick.datasets.generate import dump
from zonepick.evaluation.incremental import BASE_FIELDS, CLASSICAL
from zonepick.experiments import export_run, read_archive, seal_run
from zonepick.experiments.evaluations import EvaluationArchive, evaluation_id
from zonepick.training.model import build_model
from zonepick.workbench import evaluations

ROOT = Path(__file__).resolve().parents[1]


def stages(wb, *, spatial=False, mic=6, mismatched_weights=False):
    compatible = {"dataset_version": "pilot_v2", "split_hash": "a" * 64}
    model = {"name": "neural_baseline_v0", "mic_count": 8}
    torch.manual_seed(28)
    identifiers = []
    note = wb.project / "review.md"
    note.write_text("# CPU fixture\n")
    for step in (100, 400):
        run = f"stage-{step}"
        if spatial:
            model = dict(name="spatialnet_small", mic_count=8 if step == 100 else mic)
            from zonepick.training.config import SPATIALNET_RANDOM_INITIALIZATION

            conditions = dict(step=100, initialization=SPATIALNET_RANDOM_INITIALIZATION,
                              training_world_size=1, validation_indices=[0], scheduler=dict(gamma=.99))
        else:
            conditions = {}
        check = wb.project / "checkpoints" / run / "best.pt"
        check.parent.mkdir(parents=True)
        torch.save(dict(model=build_model(**(model | {"mic_count": 6 if model["mic_count"] == 8 else 8} if mismatched_weights else model)).state_dict(), model_config=model,
                        compatibility=compatible, **conditions), check)
        sha = hashlib.sha256(check.read_bytes()).hexdigest()
        latest = check.with_name("latest.pt")
        torch.save(dict(model=build_model(**model).state_dict(), model_config=model,
                        compatibility=compatible, **conditions), latest)
        latest_sha = hashlib.sha256(latest.read_bytes()).hexdigest()
        directory = wb.project / run
        directory.mkdir(parents=True, exist_ok=True)
        meta = dict(compatible, run_id=run, date="2026-12-02", code_commit="b"*40,
                    evaluation_protocol="neural-training-validation-v1", mic_counts=[model["mic_count"]],
                    algorithms={model["name"]: {}}, model=model,
                    checkpoint=dict(id=f"{run}.best.pt", sha256=sha), seed=42,
                    environment={"device":"cpu"}, training_steps=step, splits={"val":4,"test":4},
                    status="completed", development_validation=True)
        dump(directory / "metadata.json", meta)
        dump(directory / "config.json", compatible | (dict(validate_initial=step == 100) if spatial else {}))
        dump(directory / "statistics.json", dict(start_step=step-1, end_step=step,
            latest_checkpoint_id=f"{run}.latest.pt", latest_checkpoint_sha256=latest_sha))
        seal_run(directory)
        result = export_run(directory, wb.archive, "neural", "series", note,
                            identifiers[0] if identifiers else None)
        identifiers.append(result.name.split("_")[0])
    return identifiers[0]


@pytest.fixture
def trial(tmp_path):
    wb = fixture_workbench(tmp_path, samples=9600)
    return wb, stages(wb)


def plan(wb, experiment, stage=100, start=0, limit=1, split="val", metrics=(), force=False):
    return evaluations.build_plan(wb.jobs, experiment, f"stage-{stage}", "best", split, start, limit,
                                  list(metrics), force)


def test_distinct_weights_splits_scene_ranges_and_protocols(trial):
    wb, experiment = trial
    initial = plan(wb, experiment)["identity"]
    assert plan(wb, experiment, metrics=("stoi",))["identity"] == initial
    assert initial["channel_ids"] == [f"M{i}" for i in range(8)]
    different = [plan(wb, experiment, stage=400), plan(wb, experiment, start=1),
                 plan(wb, experiment, limit=2), plan(wb, experiment, split="test")]
    assert len({evaluation_id(initial), *(evaluation_id(p["identity"]) for p in different)}) == 5


@pytest.mark.parametrize("key", ("reference", "protocol", "classical_version", "neural_version"))
def test_protocol_or_implementation_change_invalidates_result_identity(trial, key):
    wb, experiment = trial
    original = plan(wb, experiment)["identity"]
    assert evaluation_id(original | {key: "changed"}) != evaluation_id(original)


def test_weights_and_data_hash_control_same_stage_reuse(trial):
    wb, experiment = trial
    original = plan(wb, experiment)["identity"]
    alternate = evaluations.build_plan(wb.jobs, experiment, "stage-100", "latest", "val", 0, 1, [])["identity"]
    assert alternate["stage"] == original["stage"]
    assert evaluation_id(alternate) != evaluation_id(original)
    path = wb.scenes/"pilot_v2/val/000000.h5"
    with h5py.File(path, "r+") as shard:
        shard["reference"][0,0,0] += 0.2
    changed = plan(wb, experiment)["identity"]
    assert changed["split_hash"] == original["split_hash"]
    assert changed["shard_sha256"] != original["shard_sha256"]
    assert evaluation_id(changed) != evaluation_id(original)


def test_incremental_cache_missing_predictions_and_classical_reuse(trial, monkeypatch):
    pytest.importorskip("pystoi")
    pesq = pytest.importorskip("pesq")
    wb, experiment = trial
    archive = EvaluationArchive(wb.archive, experiment)
    score = evaluations.score
    measured = []
    def observe(*args, **kwargs):
        result = score(*args, **kwargs)
        measured.append(result)
        return result
    monkeypatch.setattr(evaluations, "score", observe)
    basic = evaluations.perform(wb.jobs, plan(wb, experiment), "basic", workers=1)
    original = archive.rows(basic, "neural_baseline_v0")
    assert set(archive.describe(basic)["missing"]) == {"stoi", "pesq_wb"}
    assert len(list(wb.cache.glob("*.npy"))) == 4
    supplement = evaluations.perform(wb.jobs, plan(wb, experiment, metrics=("stoi",)), "add-stoi", workers=1)
    assert supplement["evaluation_id"] == basic["evaluation_id"] and supplement["revision"] == 2
    assert all(row["rtf"] is None for group in measured[-1].values() for row in group)
    result = archive.rows(supplement, "neural_baseline_v0")
    assert all(before[key] == after[key] for before, after in zip(original, result) for key in (*BASE_FIELDS, "rtf"))
    assert {row["stoi_status"] for row in result} == {"ok", "not_applicable"}
    assert archive.rows(basic, "neural_baseline_v0") == original
    repeated = evaluations.perform(wb.jobs, plan(wb, experiment, metrics=("stoi",)), "already", workers=1)
    assert repeated == supplement and len(measured) == 2
    second = evaluations.perform(wb.jobs, plan(wb, experiment, stage=400, metrics=("stoi",)), "child", workers=1)
    assert set(measured[-1]) == {"neural_baseline_v0"}
    assert all(second["parts"][name] == supplement["parts"][name] for name in CLASSICAL)
    assert second["evaluation_id"] != basic["evaluation_id"]
    wb.results.cleanup(days=0, expected=wb.results.cleanup(days=0)["candidates"])
    assert not list(wb.cache.glob("*.npy"))
    def fail_pesq(*args):
        raise RuntimeError("isolated metric failure")
    monkeypatch.setattr(pesq, "pesq", fail_pesq)
    fifth = evaluations.perform(wb.jobs, plan(wb, experiment, metrics=("pesq_wb",)), "add-pesq", workers=1)
    assert all(row["rtf"] is not None for group in measured[-1].values() for row in group)
    assert set(archive.describe(fifth)["metrics"]) == {"stoi", "pesq_wb"}
    assert {row["pesq_wb_status"] for row in archive.rows(fifth, "neural_baseline_v0")} == {"failed", "not_applicable"}
    rerun = evaluations.perform(wb.jobs, plan(wb, experiment, force=True), "explicit-repeat", workers=1)
    assert rerun["note"] == "explicit_repeat" and rerun["revision"] == 4
    assert len(archive.rows(rerun, "neural_baseline_v0")) == 4


def test_numeric_drift_remains_an_independent_revision(trial, monkeypatch):
    pytest.importorskip("pystoi")
    wb, experiment = trial
    archive = EvaluationArchive(wb.archive, experiment)
    basic = evaluations.perform(wb.jobs, plan(wb, experiment), "first", workers=1)
    original = archive.rows(basic, "neural_baseline_v0")
    score = evaluations.score
    def changed(*args, **kwargs):
        output = score(*args, **kwargs)
        for row in output.get("neural_baseline_v0", []):
            if row["si_sdr_db"] is not None:
                row["si_sdr_db"] += 0.1
        return output
    monkeypatch.setattr(evaluations, "score", changed)
    revision = evaluations.perform(wb.jobs, plan(wb, experiment, metrics=("stoi",)), "drift", workers=1)
    assert revision["note"] == "numeric_drift"
    assert revision["provenance"]["drift_algorithms"] == ["neural_baseline_v0"]
    assert archive.rows(basic, "neural_baseline_v0") == original
    assert archive.rows(revision, "neural_baseline_v0")[0]["si_sdr_db"] == pytest.approx(original[0]["si_sdr_db"]+0.1)


def test_archive_failure_and_replayed_append_preserve_previous_revision(trial, monkeypatch):
    pytest.importorskip("pystoi")
    wb, experiment = trial
    archive = EvaluationArchive(wb.archive, experiment)
    basic = evaluations.perform(wb.jobs, plan(wb, experiment), "first", workers=1)
    write = EvaluationArchive.write
    def fail(path, value):
        if path.name.startswith("000002-"):
            raise OSError("simulated disk failure")
        write(path, value)
    monkeypatch.setattr(EvaluationArchive, "write", staticmethod(fail))
    with pytest.raises(OSError, match="simulated disk"):
        evaluations.perform(wb.jobs, plan(wb, experiment, metrics=("stoi",)), "add", workers=1)
    assert archive.revisions(basic["evaluation_id"]) == [basic]
    monkeypatch.setattr(EvaluationArchive, "write", staticmethod(write))
    ready = evaluations.perform(wb.jobs, plan(wb, experiment, metrics=("stoi",)), "add", workers=1)
    assert evaluations.perform(wb.jobs, plan(wb, experiment, force=True), "add", workers=1) == ready
    assert len(archive.revisions(basic["evaluation_id"])) == 2
    late = archive.append(basic["identity"], "late-import", dict(basic["parts"]), {},
                          note="imported", checkpoint_id=basic["checkpoint_id"])
    assert late["revision"] == 3 and archive.latest(basic["evaluation_id"]) == ready


def test_actual_exp0016_migration_matches_sealed_local_sources():
    archive = EvaluationArchive(ROOT/"experiments", "EXP-0016")
    records = archive.all_latest()
    assert len(records) >= 2
    import_ids = {record["identity"]["stage"]: archive.revisions(record["evaluation_id"])[0]
                  for record in records
                  if archive.revisions(record["evaluation_id"])[0]["run_id"].endswith(("5534ebd0", "f694b4eb"))}
    stages = [row for row in read_archive(ROOT/"experiments", "EXP-0016")["runs"]
              if row["metadata"]["run_id"] in import_ids]
    assert [row["metadata"]["training_steps"] for row in stages] == [100, 400]
    physical = [f"val-{i:06d}" for i in range(12)]
    initial = [import_ids[stage["metadata"]["run_id"]] for stage in stages]
    assert all(record["identity"]["scene_ids"] == physical and record["note"] == "imported" for record in initial)
    assert all(record["identity"]["reference"] == "physical-M0-reverberant-v1" for record in initial)
    assert all(record["identity"]["weight_sha256"] == stage["metadata"]["checkpoint"]["sha256"]
               for record, stage in zip(initial, stages))
    assert all(initial[0]["parts"][name]["rows_sha256"] == initial[1]["parts"][name]["rows_sha256"] for name in CLASSICAL)
    for record in initial:
        original = ROOT/"runs"/record["run_id"]/"publication"/"summary.csv"
        if original.is_file():
            with original.open() as stream:
                before = {row["algorithm"]: row for row in csv.DictReader(stream)}
            for after in archive.describe(record)["summary"]:
                for key in ("si_sdr_db", "si_sdri_db", "empty_power", "rtf"):
                    assert after[key] == float(before[after["algorithm"]][key])


def test_evaluation_progress_real_work_and_reuse(trial):
    from zonepick.workbench.evaluation_progress import EvaluationProgress
    from zonepick.workbench.jobs import read

    pytest.importorskip("pystoi")
    pytest.importorskip("pesq")
    wb, experiment = trial
    evaluations.perform(wb.jobs, plan(wb, experiment, limit=2), "basic", workers=1)

    requested = plan(wb, experiment, limit=2, metrics=("stoi", "pesq_wb"))
    directory = wb.jobs.directory("progress-supplement")
    directory.mkdir(parents=True)
    progress = EvaluationProgress(directory, requested, 0)
    snapshots = []
    original = progress.save

    def observe(**kwargs):
        original(force=True)
        snapshots.append(read(progress.path))

    progress.save = observe
    record = evaluations.perform(wb.jobs, requested, directory.name, workers=2, progress=progress)
    final = snapshots[-1]
    assert final["units_done"] == final["units_total"] == 2 * 4 * 2
    assert final["scenes_done"] == final["scenes_total"] == 2
    assert final["prediction_hits"] == 8 and final["prediction_misses"] == 0
    assert sum(final["metrics"].values()) == 2 * 4 * 2 * 4
    assert [item["percent"] for item in snapshots] == sorted(item["percent"] for item in snapshots)
    assert {item["scenes_done"] for item in snapshots} == {0, 1, 2}
    assert all(not item["base"] for item in final["algorithms"].values())
    assert all(item["percent"] < 100 for item in snapshots if item["status"] == "running")
    assert {"stoi", "pesq_wb", "summarizing", "archiving"} <= {item["phase"] for item in snapshots}

    reused = wb.jobs.evaluate_experiment(experiment, "stage-100", "best", "val", 0, 2,
                                         ["stoi", "pesq_wb"])
    assert reused["status"] == "reused"
    task = wb.evaluation_tasks(experiment)[0]
    assert task["progress"]["percent"] == 100 and not task["progress"]["units_total"]
    assert task["progress"]["revision"] == record["revision"]
    assert all(item["status"] == "reused" for item in task["progress"]["algorithms"].values())

    child = plan(wb, experiment, stage=400, limit=2)
    evaluations.perform(wb.jobs, child, directory.name, workers=1, progress=EvaluationProgress(directory, child, 0))
    final = read(progress.path)
    assert all(final["algorithms"][name]["status"] == "reused" for name in CLASSICAL)
    assert final["units_done"] == final["units_total"] == 2


@pytest.mark.parametrize("archive_error", (False, True))
def test_worker_retains_failed_progress(trial, monkeypatch, archive_error):
    from zonepick.workbench import jobs

    wb, experiment = trial
    requested = plan(wb, experiment)
    identity = requested["identity"]
    wb.jobs.root.mkdir(exist_ok=True)
    directory, job = wb.jobs._new_job("evaluate", dict(
        config=dict(dataset=identity["dataset"], mic_count=8, model_name=identity["model"]["name"]),
        resolved=dict(limit=1), evaluation=requested, experiment_id=experiment,
        evaluation_id=evaluation_id(identity), source_run=identity["stage"]))
    dump(directory / "job.json", job)
    monkeypatch.chdir(wb.project)

    def fail(*args, **kwargs):
        raise OSError("isolated failure")

    if archive_error:
        monkeypatch.setattr(EvaluationArchive, "append", fail)
    else:
        monkeypatch.setattr(evaluations, "_metric_versions", fail)
    with pytest.raises(OSError, match="isolated failure"):
        jobs.worker(directory, job["nonce"])
    task = wb.evaluation_tasks(experiment)[0]
    assert task["status"] == ("archive_failed" if archive_error else "failed")
    assert task["progress"]["failure"] == "isolated failure"
    assert task["progress"]["percent"] < 100
    assert task["progress"]["units_done"] == (4 if archive_error else 0)


def test_fixed_gain_plan_isolated_and_protects_source(trial):
    import numpy as np

    from zonepick.calibration import ALGORITHM, BINDINGS, apply_zone_gains, fit_zone_gains
    from zonepick.evaluation.incremental import prediction_keys
    from zonepick.regions.car_zones import ZONE_ORDER
    from zonepick.workbench.results import Results

    wb, experiment = trial
    raw = plan(wb, experiment)
    identity = raw["identity"]
    source = np.arange(12, dtype=float).reshape(4, 3)
    source[3] = 0
    original = source.copy()
    desired = np.array([2, -0.5, 1, 0])
    gains, _, _ = fit_zone_gains([(source, source * desired[:, None])])
    np.testing.assert_array_equal(gains, desired)
    np.testing.assert_array_equal(apply_zone_gains(source, gains), source * desired[:, None])
    np.testing.assert_array_equal(source, original)
    with pytest.raises(ValueError):
        apply_zone_gains(source, [1, 1, 1, np.nan])

    profile = dict(algorithm=ALGORITHM, checkpoint_id=raw["checkpoint_id"], zone_order=list(ZONE_ORDER),
                   binding={key: identity[key] for key in BINDINGS},
                   train_scene_ids=["train-000000"], train_shard_sha256={"train-000000": "b"*64},
                   gains=gains.tolist())
    path = wb.project / "configs/calibration" / (identity["weight_sha256"] + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    dump(path, profile)
    assert ALGORITHM in Results(wb).reference_details()[raw["checkpoint_id"]]

    def corrected(stage=100):
        return evaluations.build_plan(wb.jobs, experiment, f"stage-{stage}", "best",
                                      "val", 0, 1, [], calibrated=True)

    calibrated = corrected()
    assert evaluation_id(identity) != evaluation_id(calibrated["identity"])
    raw_keys = prediction_keys(identity)
    corrected_keys = prediction_keys(calibrated["identity"])
    assert all(raw_keys[name] == corrected_keys[name] for name in CLASSICAL)
    assert raw_keys["neural_baseline_v0"] != corrected_keys["neural_baseline_v0"]
    first = evaluations.perform(wb.jobs, raw, "raw-reference", workers=1)
    second = evaluations.perform(wb.jobs, calibrated, "fixed-reference", workers=1)
    assert first["parts"]["neural_baseline_v0"]["rows_sha256"] != second["parts"]["neural_baseline_v0"]["rows_sha256"]
    archive = EvaluationArchive(wb.archive, experiment)
    assert archive.latest(first["evaluation_id"]) == first
    model = "neural_baseline_v0"
    cold = archive.rows(first, model)[0]
    derived = archive.rows(second, model)[0]
    assert cold["rtf"] == cold["inference_rtf"] > 0
    assert derived["rtf"] is derived["inference_rtf"] is None
    assert derived["postprocess_rtf"] > 0
    adaptive = evaluations.build_plan(wb.jobs, experiment, "stage-100", "best",
                                      "val", 0, 1, [], output_mode="adaptive_m0")
    adaptive_record = evaluations.perform(wb.jobs, adaptive, "adaptive-reference", workers=1)
    adaptive_row = archive.rows(adaptive_record, model)[0]
    assert adaptive_row["rtf"] is None and adaptive_row["postprocess_rtf"] > 0

    legacy = {**second, "parts": {**second["parts"], model: {
        **second["parts"][model], "timing": first["parts"][model]["timing"] | {"protocol": None},
        "rtf": {"val-000000": 0.00025},
    }}}
    assert archive.rows(legacy, model)[0]["rtf"] is None
    assert archive.describe(legacy)["timing_status"][model] == "legacy_unverified"
    assert legacy["parts"][model]["rtf"]["val-000000"] == 0.00025
    with pytest.raises(ValueError):
        corrected(stage=400)
    dump(path, profile | {"zone_order": list(reversed(ZONE_ORDER))})
    with pytest.raises(ValueError):
        corrected()


def test_protocol_range_frozen_identity_and_saved_lifecycle(trial):
    from zonepick.calibration import ALGORITHM, BINDINGS, profile_id
    from zonepick.evaluation.incremental import prediction_keys
    from zonepick.regions.car_zones import ZONE_ORDER
    from zonepick.workbench.evaluation_profiles import Protocols, preview

    wb, owner = trial
    raw = plan(wb, owner)["identity"]
    profile = dict(algorithm=ALGORITHM, checkpoint_id="stage-100.best.pt", zone_order=list(ZONE_ORDER),
                   binding={key: raw[key] for key in BINDINGS}, gains=[0.5,-0.5,1,1],
                   train_scene_ids=["train-000000"], train_shard_sha256={"train-000000": "b"*64})
    directory = wb.jobs.root / ".calibration"
    directory.mkdir(parents=True, exist_ok=True)
    dump(directory / (profile_id(profile)+".json"), profile)
    phases = Protocols(wb.jobs)
    scope = dict(dataset="pilot_v2",mic=8,split="val",start=0,limit=1,metrics=[])
    saved = phases.mutate(dict(id=owner, action="create", name="共同范围", scope=scope))
    request = dict(id=owner, profile_id=saved["id"], models=[
        dict(stage="stage-100",role="best",output_mode="raw"),
        dict(stage="stage-100",role="best",output_mode="deployment"),
        dict(stage="stage-100",role="best",output_mode="fixed"),
        dict(stage="stage-400",role="best",output_mode="frozen",calibration_id=profile_id(profile)),
    ])
    result = preview(wb.jobs, request)
    assert result["can_submit"], result["items"]
    assert len(result["items"]) == 3
    assert all(prediction_keys(raw)["identity"]==prediction_keys(p["identity"])["identity"] for p in result["plans"])
    phases.saved(owner,saved["id"])
    with pytest.raises(ValueError,match="不可编辑"):
        phases.mutate(dict(id=owner, profile_id=saved["id"], action="edit", name="改变", scope=scope))
    phases.mutate(dict(id=owner, profile_id=saved["id"], action="archive"))
    with pytest.raises(ValueError):
        preview(wb.jobs, request)
    phases.mutate(dict(id=owner, profile_id=saved["id"], action="restore"))
    assert preview(wb.jobs, request)["can_submit"]
    too_many=preview(wb.jobs,dict(request, profile_id=None, split="val",start=3,limit=2,metrics=[]))
    assert not too_many["can_submit"] and "仅有 1 个" in too_many["items"][0]["error"]


def test_native_cross_array_preview_preserves_saved_scope(tmp_path, monkeypatch):
    from zonepick.workbench import evaluation_profiles as profiles

    wb = fixture_workbench(tmp_path, samples=9600)
    owner = stages(wb, spatial=True)
    saved = profiles.Protocols(wb.jobs).mutate(dict(
        id=owner, action="create", name="共同验证范围",
        scope=dict(dataset="pilot_v2", mic=8, split="val", start=0, limit=1, metrics=["output_snr_db"])))
    request = dict(id=owner, profile_id=saved["id"], workflow="regular", models=[
        dict(stage="stage-400", role="best"), dict(stage="stage-100", role="best")])
    assert not profiles.preview(wb.jobs, request)["can_submit"]
    request["variables"] = ["mic_count"]
    valid = profiles.preview(wb.jobs, request)
    assert valid["can_submit"]
    assert [item["mic_count"] for item in valid["items"]] == [6, 8]
    assert len({item["evaluation_id"] for item in valid["items"]}) == 2
    assert profiles.Protocols(wb.jobs).get(owner, saved["id"])["protocol"]["mic_count"] == 8

    build_plan = profiles.build_plan

    def legacy_plan(*args, **kwargs):
        plan = build_plan(*args, **kwargs)
        if plan["identity"]["mic_count"] == 8:
            plan["training_conditions"]["initialization"] = None
        return plan

    monkeypatch.setattr(profiles, "build_plan", legacy_plan)
    rejected = profiles.preview(wb.jobs, request)
    assert not rejected["can_submit"]
    assert any(check["field"] == "same_random_training" and not check["allowed"]
               for check in rejected["checks"])


@pytest.mark.parametrize("mic", (8, 6))
def test_paired_arrays_use_shared_target_and_ignore_monitoring(tmp_path, mic):
    from zonepick.workbench.evaluation_profiles import preview

    wb = fixture_workbench(tmp_path, samples=9600)
    owner = stages(wb, spatial=True, mic=mic)
    result = preview(wb.jobs, dict(id=owner, workflow="regular", split="val", start=0,
                                  limit=1, metrics=[], variables=["mic_count"], models=[
                                      dict(stage="stage-100", role="latest"),
                                      dict(stage="stage-400", role="latest")]))
    assert result["can_submit"]
    assert [item["training_monitoring"] for item in result["items"]] == [True, False]
    assert result["diagnostics"]["zone_order"] == ["FL", "FR", "RL", "RR"]
    assert result["controls"]["reference"] == "physical-M0-reverberant-v1"


@pytest.mark.parametrize("mic", (4, 3, 2))
def test_cross_array_protocol_accepts_registered_layout_independently_of_model_support(mic):
    from zonepick.simulation.car_geometry import load_car_geometry
    from zonepick.training.config import SPATIALNET_RANDOM_INITIALIZATION
    from zonepick.workbench.evaluation_profiles import cross_array_checks

    plans = [dict(role="latest", step=120000, output_mode="deployment",
                  training_conditions=dict(initialization=SPATIALNET_RANDOM_INITIALIZATION),
                  identity=dict(mic_count=count, reference="physical-M0-reverberant-v1",
                                channel_ids=list(load_car_geometry().layout(count).channel_ids),
                                model=dict(name="spatialnet_small", mic_count=count))) for count in (8, mic)]
    assert all(check["allowed"] for check in cross_array_checks(plans))
    plans[1]["identity"]["output_processing"] = {"algorithm": "fixed"}
    assert not next(c for c in cross_array_checks(plans) if c["field"] == "matched_output")["allowed"]


@pytest.mark.parametrize(("field", "invalid"), [
    ("dataset", "other_v2"), ("reference", "native-M9"),
    ("scene_ids", ["val-000009"]), ("shard_sha256", {"val-000000": "e"*64})])
def test_pair_preview_reports_conflicting_field(tmp_path, monkeypatch, field, invalid):
    from zonepick.workbench import evaluation_profiles as profiles

    wb = fixture_workbench(tmp_path, samples=9600)
    owner = stages(wb, spatial=True)
    build_plan = profiles.build_plan

    def different_protocol(jobs, experiment, stage, *args, **kwargs):
        result = build_plan(jobs, experiment, stage, *args, **kwargs)
        if stage == "stage-400":
            result["identity"][field] = invalid
        return result

    monkeypatch.setattr(profiles, "build_plan", different_protocol)
    result = profiles.preview(wb.jobs, dict(id=owner, workflow="regular", split="val", start=0,
                                           limit=1, metrics=[], variables=["mic_count"], models=[
                                               dict(stage="stage-100", role="latest"),
                                               dict(stage="stage-400", role="latest")]))
    assert not result["can_submit"]
    assert next(check for check in result["checks"] if check["field"] == field)["allowed"] is False
    assert result["diagnostics"][field][1] == invalid


def test_preview_requires_weights_to_match_the_selected_architecture(tmp_path):
    from zonepick.workbench.evaluation_profiles import preview

    wb = fixture_workbench(tmp_path, samples=9600)
    owner = stages(wb, spatial=True, mismatched_weights=True)
    request = dict(id=owner, workflow="regular", split="val", start=0, limit=1, metrics=[])
    best = preview(wb.jobs, request | dict(models=[dict(stage="stage-100", role="best")]))
    assert not best["can_submit"]
    assert "模型结构" in best["items"][0]["error"]
    final = preview(wb.jobs, request | dict(models=[dict(stage="stage-100", role="latest")]))
    assert final["can_submit"]
    assert final["items"][0]["checkpoint"] == "stage-100.latest.pt"


def test_preview_blocks_wrong_target_order(trial):
    wb, experiment = trial
    path = wb.scenes / "pilot_v2/dataset_info.json"
    import json

    info = json.loads(path.read_text())
    info["config"]["zone_order"] = ["FR", "FL", "RL", "RR"]
    dump(path, info)
    with pytest.raises(ValueError, match="区域输出顺序"):
        plan(wb, experiment)


def test_training_calibration_gradient_and_deployment_identity(tmp_path):
    from zonepick.calibration import ALGORITHM, multiply_training, resolve_output, profile_id
    from zonepick.training.train import load_model

    torch.manual_seed(7)
    identity=dict(weight_sha256="a"*64, model={"mic_count":8,"width":16},
                  neural_version="b"*64,dataset="pilot_v2",split_hash="c"*64,mic_count=8,
                  channel_ids=[f"M{i}" for i in range(8)],sample_rate=16000,
                  reference="physical-M0-reverberant-v1")
    calibration=dict(algorithm=ALGORITHM, checkpoint_id="warm.best.pt", binding=identity,
                     zone_order=["FL","FR","RL","RR"], gains=[0.25,-0.5,2,0.75],
                     train_scene_ids=["train-000000"], train_shard_sha256={"train-000000":"e"*64})
    gain=torch.tensor(calibration["gains"]).view(1,4,1)
    value=torch.ones((1,4,10),requires_grad=True)
    multiply_training(value,gain).sum().backward()
    assert torch.equal(value.grad, gain.expand_as(value))
    assert not gain.requires_grad
    core=build_model(**identity["model"])
    checkpoint=tmp_path/"best.pt"
    torch.save(dict(model=core.state_dict(),model_config=identity["model"],training_calibration=calibration),checkpoint)
    raw,state=load_model(checkpoint,raw=True)
    deployed,_=load_model(checkpoint)
    x=torch.randn(1,8,32)
    with torch.inference_mode():
        assert torch.equal(deployed(x),raw(x)*gain)
    derived=dict(identity,weight_sha256="d"*64)
    local=tmp_path/".calibration"
    local.mkdir()
    dump(local/(profile_id(calibration)+".json"),calibration)
    assert resolve_output(tmp_path,derived,state,"deployment")==resolve_output(
        tmp_path,derived,state,"frozen",profile_id(calibration),local=tmp_path)
    assert resolve_output(tmp_path,derived,state,"raw")=={}
    with pytest.raises(ValueError):
        resolve_output(tmp_path,derived,state,"fixed",local=tmp_path)
