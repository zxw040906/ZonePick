"""统一评测任务、历史导入和实验归档的应用层。"""
import csv
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import platform
import re

from zonepick.calibration import resolve_output
from zonepick.evaluation.benchmark import summarize
from zonepick.evaluation.incremental import CLASSICAL, METRICS, condition, file_sha, merge_rows, prediction_keys, score
from zonepick.experiments import _bundle, read_archive
from zonepick.experiments.evaluations import EvaluationArchive, evaluation_id
from zonepick.workbench.jobs import local_child, lock, read
from zonepick.workbench.model_library import snapshot_role


def available_snapshots(jobs, experiment):
    result = read_archive(jobs.archive, experiment)
    if result["experiment"]["status"] == "invalidated":
        return []
    snapshots = []
    series_ids = None
    archive_root = (jobs.archive / result["experiment"]["result_path"]).resolve()
    repetitions = local_child(archive_root, "repetitions")
    for record in result["runs"]:
        meta, stats = record["metadata"], record.get("statistics.json") or {}
        if meta["evaluation_protocol"] != "neural-training-validation-v1":
            continue
        stage = meta["run_id"]
        if jobs.invalidation(stage):
            continue
        if not stats.get("group_id") and stats.get("latest_checkpoint_sha256"):
            try:
                local = jobs.get(stage)
            except FileNotFoundError:
                local = {}
            # Older publication bundles predate local continuation-group links.
            if (local.get("experiment_id") == experiment and local.get("group_id")
                    and (local.get("result") or {}).get("latest_checkpoint_sha256")
                    == stats["latest_checkpoint_sha256"]):
                from zonepick.workbench.series import training_series

                if series_ids is None:
                    series_ids = {item["run_id"]: series["id"]
                                  for series in training_series(jobs, history=False) for item in series["stages"]}
                stats = stats | dict(group_id=local["group_id"], group_name=local.get("group_name"),
                                     training_series_id=series_ids.get(stage, stats.get("training_series_id", stage)))
        config_path = local_child(local_child(repetitions, stage), "config.json")
        config = read(config_path) if config_path.is_file() else {}
        train = config.get("train", {})
        checks = [("best", meta.get("checkpoint")), ("latest", dict(
            id=stats.get("latest_checkpoint_id"), sha256=stats.get("latest_checkpoint_sha256")))]
        checks.extend((f"{snapshot_role(check['id'])}:{check['id']}", check)
                      for check in stats.get("checkpoint_snapshots", [])
                      if check["id"] not in {item["id"] for _, item in checks if item})
        for role, check in checks:
            if not check or not check["id"] or not check["sha256"]:
                continue
            usable = True
            try:
                jobs.checkpoint(check["id"])
            except (OSError, ValueError):
                usable = False
            end_step = stats.get("end_step", meta["training_steps"])
            snapshots.append(dict(stage=stage, experiment=experiment, group_id=stats.get("group_id"),
                                  group_name=stats.get("group_name"),
                                  series_id=stats.get("training_series_id", stage),
                                  l1_weight=train.get("l1_weight"),
                                  training_calibration=train.get("training_calibration"),
                                  end_step=end_step, epoch=stats.get("epoch"),
                                  step=stats.get("best_checkpoint_step", end_step)
                                  if role == "best" else check.get("step", end_step), role=role,
                                  checkpoint=check["id"], sha256=check["sha256"], exists=usable,
                                  dataset=meta["dataset_version"], mic=meta["mic_counts"][0], model_config=meta["model"],
                                  validation_interval=config.get("validation_interval"),
                                  validate_initial=config.get("validate_initial", False),
                                  precision=config.get("precision"),
                                  split_hash=meta["split_hash"]))
    return snapshots


def build_plan(jobs, experiment, stage, role, split, start, limit, metrics, force=False, expected_sha256=None, expected_checkpoint=None, *, calibrated=False, output_mode=None, calibration_id=None):
    if not isinstance(role, str) or split not in ("train", "val", "test"):
        raise ValueError("请选择可用的权重与验证或测试划分")
    if (type(start) is not int or start < 0 or type(limit) is not int or not 1 <= limit <= 1000
            or not isinstance(metrics, list) or any(metric not in METRICS for metric in metrics)
            or type(force) is not bool or type(calibrated) is not bool):
        raise ValueError("无效的场景范围或指标选项")
    snapshot = next((item for item in available_snapshots(jobs, experiment)
                     if item["stage"] == stage and item["role"] == role), None)
    if not snapshot or not snapshot["exists"]:
        raise ValueError("此阶段的检查点不可用")
    if expected_checkpoint is not None and expected_checkpoint != snapshot["checkpoint"]:
        raise ValueError("检查点 ID 与阶段记录不一致")
    path = jobs.checkpoint(snapshot["checkpoint"])
    if expected_sha256 is not None and expected_sha256 != snapshot["sha256"]:
        raise ValueError("检查点内容与阶段摘要不一致")
    from zonepick.training.train import load_model

    try:
        _, state = load_model(path, expected_sha256=snapshot["sha256"], raw=True)
    except (RuntimeError, TypeError) as error:
        raise ValueError("检查点权重与自身模型结构不匹配") from error
    dataset, info = jobs.dataset(snapshot["dataset"])
    config = info["config"]
    if any(state["compatibility"].get(key) != config[key] for key in ("dataset_version", "split_hash")):
        raise ValueError("检查点和数据划分不一致")
    architecture = {"name": "neural_baseline_v0"} | state["model_config"]
    if config["split_hash"] != snapshot["split_hash"] or architecture != snapshot["model_config"]:
        raise ValueError("检查点和阶段配置不一致")
    from zonepick.regions.car_zones import ZONE_ORDER

    if tuple(config.get("zone_order", ZONE_ORDER)) != ZONE_ORDER:
        raise ValueError("数据集区域输出顺序必须为 FL、FR、RL、RR")
    available = max(0, config["counts"][split] - start)
    if limit > available:
        raise ValueError(f"请求 {limit} 个场景，起点 {start} 后仅有 {available} 个；请显式调整数量")
    identity, _, neural = condition(jobs.project, dataset, config, split, start, limit, snapshot["mic"], state["model_config"])
    identity.update(experiment=experiment, stage=stage, weight_sha256=snapshot["sha256"],
                    model=state["model_config"], neural_version=neural)
    mode = output_mode or ("fixed" if calibrated else "deployment")
    identity.update(resolve_output(jobs.project, identity, state, mode, calibration_id, local=jobs.root))
    return dict(identity=identity, checkpoint_id=snapshot["checkpoint"], metrics=sorted(set(metrics)), force=force,
                role=role, step=state.get("step", snapshot["step"]), output_mode=mode,
                group_id=snapshot["group_id"], series_id=snapshot["series_id"], l1_weight=snapshot["l1_weight"],
                training_calibration=state.get("training_calibration"),
                training_conditions=dict(initialization=state.get("initialization"),
                                         compatibility=state["compatibility"],
                                         world_size=state.get("training_world_size"),
                                         validation_indices=state.get("validation_indices"),
                                         validation_interval=snapshot["validation_interval"],
                                         validate_initial=snapshot["validate_initial"],
                                         precision=snapshot["precision"],
                                         scheduler_gamma=state.get("scheduler", {}).get("gamma")))



def _timing(run, workers):
    cpu = platform.processor() or platform.machine()
    proc = Path("/proc/cpuinfo")
    if proc.is_file():
        cpu = next((line.split(":", 1)[1].strip() for line in proc.read_text().splitlines()
                    if line.startswith("model name") and ":" in line), cpu)
    cpu = re.sub(r"[^A-Za-z0-9_.+-]", "_", cpu)[:120] or "unknown"
    return dict(device="cpu", processor=cpu, workers=workers, torch_threads=1, run_id=run,
                batch_size=1, scope="four_zone_inference_per_scene", protocol="algorithm-wall-v2",
                warmup="none", numpy_version=version("numpy"), torch_version=version("torch"))


def _metric_versions(metrics):
    from zonepick.evaluation.metrics import AMPLITUDE_FIELDS, AMPLITUDE_PROTOCOL

    result = {}
    for key in metrics:
        if key in AMPLITUDE_FIELDS:
            result[key] = AMPLITUDE_PROTOCOL
            continue
        try:
            result[key] = version("pystoi" if key == "stoi" else "pesq")
        except PackageNotFoundError as error:
            raise ValueError(f"未安装 {key} 所需依赖") from error
    return result


def perform(jobs, plan, run, *, workers=2, progress=None):
    identity = plan["identity"]
    identifier = evaluation_id(identity)
    archive = EvaluationArchive(jobs.archive, identity["experiment"])
    condition_key = prediction_keys(identity)["identity"]
    with lock(jobs.root / "evaluation-locks" / f"{condition_key}.lock"):
        history = archive.revisions(identifier)
        replay = next((item for item in history if item["run_id"] == run), None)
        if replay:
            if progress:
                archive.describe(replay)
                progress.finish(record=replay, reused=True)
            return replay
        prior = archive.latest(identifier)
        parts = archive.reusable(identity, prior)
        requested = set(plan["metrics"])
        if plan["force"] and prior:
            requested.update(metric for part in parts.values() for metric in part["metrics"])
        names = (*CLASSICAL, identity["model"].get("name", "neural_baseline_v0"))
        existing = {name: archive.rows({"parts": parts}, name) for name in parts}
        changes, reused = {}, {}
        if prior and not plan["force"]:
            alternatives = archive.reusable(identity, None)
            for name in CLASSICAL:
                missing = requested - set(parts[name]["metrics"])
                part = alternatives.get(name)
                if not missing or not part or not missing <= set(part["metrics"]):
                    continue
                rows, changed = merge_rows(existing[name], archive.rows({"parts": alternatives}, name), missing)
                if not changed:
                    changes[name] = (rows, parts[name]["timing"])
                    reused[name] = part["rows_sha256"]
        wanted = {}
        for name in names:
            if name in changes:
                continue
            missing = requested - set(parts.get(name, {}).get("metrics", []))
            if plan["force"] or name not in parts or missing:
                wanted[name] = sorted(requested if plan["force"] or name not in parts else missing)
        base = {name for name in wanted if name not in existing or plan["force"]}
        if progress:
            progress.plan(names, wanted, base)
        if not wanted and not changes and prior:
            if progress:
                archive.describe(prior)
                progress.finish(record=prior, reused=True)
            return prior
        versions = _metric_versions({metric for group in wanted.values() for metric in group})
        dataset, info = jobs.dataset(identity["dataset"])
        checkpoint = jobs.checkpoint(plan["checkpoint_id"])
        cache = jobs.root / "web-v2-preview"
        args = jobs.project, dataset, info["config"], identity, checkpoint
        callbacks = {"progress": progress.event} if progress else {}
        def score_cached(*args, **kwargs):
            with lock(jobs.root / ".evaluation-cache.lock", shared=True):
                return score(*args, **kwargs)

        measured = score_cached(*args, wanted, existing, cache, workers=workers, force=plan["force"],
                                **callbacks) if wanted else {}
        if progress:
            progress.phase("summarizing")
        drift = []
        for name, rows in measured.items():
            timing = _timing(run, workers)
            if name in existing and not plan["force"]:
                rows, changed = merge_rows(existing[name], rows, wanted[name])
                if not changed:
                    timing = parts[name]["timing"]
                else:
                    # 独立修订保留新旧数值与单独的计时来源。
                    drift.append(name)
                    union = sorted(set(parts[name]["metrics"]) | set(wanted[name]))
                    versions.update(_metric_versions(union))
                    if progress:
                        progress.add_work({name: union}, {name})
                    rows = score_cached(*args, {name: union}, existing, cache, workers=workers, force=True,
                                 **callbacks)[name]
                    if progress:
                        progress.phase("summarizing")
            changes[name] = (rows, timing)
        reason = "numeric_drift" if drift else "explicit_repeat" if plan["force"] else "supplement" if prior else "initial"
        if progress:
            progress.phase("archiving")
        record = archive.append(identity, run, parts, changes, note=reason, checkpoint_id=plan["checkpoint_id"],
                              provenance=dict(drift_algorithms=drift, metric_versions=versions,
                                              executed_algorithms=list(measured), reused_metric_objects=reused,
                                              output_mode=plan.get("output_mode", "deployment"),
                                              training_calibration=plan.get("training_calibration")))
        if progress:
            archive.describe(record)
            progress.finish(record=record, reused=not wanted)
        return record


def import_legacy(jobs, experiment, source_id):
    """核对旧封存包，原始数值与测量时序直接迁移。"""
    directory = local_child(jobs.directory(source_id), "publication")
    job = jobs.get(source_id)
    if job["kind"] != "evaluate" or job["status"] not in ("pending", "archived"):
        raise ValueError("仅可迁移已完成的评测")
    meta, bundle = _bundle(directory)
    config = json.loads(bundle["config.json"])
    if config["evaluation_split"] not in ("val", "test") or config["alignment"] != "representative_point_tdoa":
        raise ValueError("原始评测协议不受此迁移入口支持")
    # 用源阶段的实际权重角色定位。归档别名的哈希相同，仍保留源文件标识。
    snapshots = available_snapshots(jobs, experiment)
    snapshot = next((item for item in snapshots if item["stage"] == job["source_run"]
                     and item["sha256"] == meta["checkpoint"]["sha256"]), None)
    if not snapshot or file_sha(jobs.checkpoint(meta["checkpoint"]["id"])) != meta["checkpoint"]["sha256"]:
        raise ValueError("历史评测权重与训练阶段不一致")
    plan = build_plan(jobs, experiment, job["source_run"], snapshot["role"],
                      config["evaluation_split"], 0, config["evaluation_limit"], [])
    identity = plan["identity"]
    names = (*CLASSICAL, identity["model"].get("name", "neural_baseline_v0"))
    expected = dict(meta["algorithms"])
    model = expected.pop(names[-1])
    if (meta["dataset_version"] != identity["dataset"] or meta["split_hash"] != identity["split_hash"]
            or meta["evaluation_protocol"] != identity["protocol"] or config["reference"] != identity["reference"]
            or expected != identity["algorithms"] or model != identity["model"]
            or meta["mic_counts"] != [identity["mic_count"]]
            or any(meta["environment"].get(key) != version(key) for key in ("numpy", "torch"))):
        raise ValueError("历史评测版本或参数与当前数据及记录不符")
    original = list(csv.DictReader(bundle["per_scene_metrics.csv"].decode("utf-8").splitlines()))
    if {row["scene_id"] for row in original} != set(identity["scene_ids"]):
        raise ValueError("历史评测实际场景覆盖不匹配")
    timing = dict(device="cpu", processor="unrecorded", workers=config["workers"], torch_threads=1,
                  run_id=source_id, batch_size=1, scope="four_zone_inference_per_scene")
    measurements = {}
    for name in names:
        rows = []
        for raw in original:
            if raw["algorithm"] != name:
                continue
            row = {key: (value or None) if key in ("algorithm", "scene_id", "zone", "failure")
                   or key.endswith(("_status", "_error"))
                   else int(value) if key == "mic_count" else float(value) if value else None
                   for key, value in raw.items()}
            for metric in METRICS:
                if metric in row and f"{metric}_status" not in row:
                    status = "ok" if row[metric] is not None else (
                        "failed" if row["failure"] or row.get("perceptual_error") else "not_applicable")
                    row[f"{metric}_status"] = status
            rows.append(row)
        measurements[name] = (rows, timing)
    original_summary = list(csv.DictReader(bundle["summary.csv"].decode("utf-8").splitlines()))
    computed, _, _, _ = summarize([r for rows, _ in measurements.values() for r in rows], names,
                                   (identity["mic_count"],), tuple(metric for metric in METRICS
                                                                  if metric in original[0]))
    if len(computed) != len(original_summary):
        raise ValueError("历史评测汇总不完整")
    for before, after in zip(original_summary, computed):
        for field in ("algorithm", "mic_count", "si_sdr_db", "si_sdri_db", "empty_power", "rtf"):
            source = before[field]
            if str(after[field] if after[field] is not None else "") != source:
                raise ValueError(f"历史汇总与原始逐区记录不一致：{field}")
    archive = EvaluationArchive(jobs.archive, experiment)
    key = prediction_keys(identity)["identity"]
    with lock(jobs.root / "evaluation-locks" / f"{key}.lock"):
        return archive.append(identity, source_id, {}, measurements, note="imported",
                              checkpoint_id=meta["checkpoint"]["id"],
                              provenance=dict(code_commit=meta["code_commit"], environment=meta["environment"],
                                              shard_hashes_observed_at_import=True))
