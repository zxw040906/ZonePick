"""Read-only analysis of immutable evaluation rows, with local plans and case notes."""

import csv
from collections import defaultdict
from datetime import datetime, timezone
import json
from math import dist, isfinite
from uuid import uuid4

import h5py
import numpy as np
from scipy.stats import binomtest

from zonepick.datasets.generate import digest, dump
from zonepick.evaluation.incremental import CLASSICAL, file_sha
from zonepick.experiments import read_archive
from zonepick.experiments.evaluations import EvaluationArchive
from zonepick.regions.car_zones import ZONE_ORDER
from zonepick.workbench.inference_variants import Variants, processing
from zonepick.workbench.jobs import local_child, lock, read

METRICS = {
    "si_sdri_db": ("SI-SDRi", "dB", "max"),
    "si_sdr_db": ("SI-SDR", "dB", "max"),
    "output_snr_db": ("输出 SNR", "dB", "max"),
    "sd_sdr_db": ("SD-SDR", "dB", "max"),
    "multi_sir_db": ("多参考 SIR", "dB", "max"),
    "stoi": ("STOI", "", "max"),
    "pesq_wb": ("PESQ-WB", "", "max"),
    "empty_power": ("空区功率", "幅值²", "min"),
    "projection_error": ("投影系数 |α − 1|", "", "min"),
    "rms_error": ("RMS 幅度偏差", "dB", None),
    "rms_ratio": ("RMS 比值", "", None),
    "target_gain": ("目标联合投影系数", "", None),
    "signed_gain": ("有符号投影系数", "", None),
    "polarity_reversed": ("极性反转比例", "", "min"),
    "clip_fraction": ("PCM 削波比例", "", "min"),
    "output_peak": ("浮点输出峰值", "", None),
    "rtf": ("完整算法 RTF", "×", "min"),
    "inference_rtf": ("推理 RTF", "×", "min"),
    "postprocess_rtf": ("后处理 RTF", "×", "min"),
    "cache_seconds": ("缓存 I/O", "s", "min"),
    "metric_seconds": ("指标计算", "s", "min"),
}
DIMENSIONS = {
    "experiment": "实验", "group": "实验组", "model": "模型或算法",
    "stage": "训练阶段", "step": "检查点步数", "mic_count": "MIC 数量",
    "layout": "阵列布局", "dataset": "数据版本", "zone": "区域",
    "activity": "区域状态", "speakers": "场景说话人数", "simultaneous": "最大同时讲话人数",
    "snr_db": "输入 SNR（dB）", "snr_band": "输入 SNR 区间",
    "noise": "噪声类型", "speaker": "目标说话人", "scene_id": "场景",
    "source_x": "声源 X（m）", "source_y": "声源 Y（m）", "source_z": "声源 Z（m）",
    "source_distance": "声源至物理 M0 距离（m）",
}
NUMERIC_DIMENSIONS = {"step", "mic_count", "speakers", "simultaneous", "snr_db",
                      "source_x", "source_y", "source_z", "source_distance"}
UNITS = "场景内有效座区等权平均，再按场景等权统计"
BOOTSTRAP = {"method": "场景重抽样百分位法", "iterations": 2000, "seed": 1213, "confidence": 0.95}
PAIR_FIELDS = ("dataset", "split_hash", "split", "reference", "alignment", "protocol", "sample_rate")
BUDGET_FIELDS = ("start_step", "requested_steps", "planned_steps", "requested_epochs",
                 "time_budget_s", "world_size")
COUPLING = tuple(f"coupling_{zone}" for zone in ZONE_ORDER)
CASE_FILTERS = ("active", "favorite", "archived", "all")
TIMING = {"rtf", "inference_rtf", "postprocess_rtf", "cache_seconds", "metric_seconds"}
RATIO = {"empty_power", "projection_error", "polarity_reversed", "clip_fraction",
         "rtf", "inference_rtf", "postprocess_rtf", "cache_seconds", "metric_seconds"}
FAILURES = {
    "low": ("最低 SI-SDRi", "si_sdri_db", False),
    "regression": ("相对基准退化最大", "si_sdri_db", False),
    "crosstalk": ("区域串扰最严重", "multi_sir_db", False),
    "leakage": ("空区泄漏最严重", "empty_power", True),
    "distortion": ("目标失真最严重", "sd_sdr_db", False),
    "polarity": ("极性反转", "polarity_reversed", True),
    "clipping": ("PCM 削波", "clip_fraction", True),
}

MAX_SOURCES = 12
MAX_ROWS = 30000


def finite(value):
    return type(value) in (int, float) and isfinite(value)


def metric_value(row, metric):
    value = row.get(metric)
    status = row.get(f"{metric}_status")
    if row.get("failure") or status not in (None, "ok") or not finite(value):
        return None
    return value


def describe(values, *, confidence=True):
    """Values arrive as independent scene means, never individual seat rows."""
    samples = np.sort(np.asarray(values, dtype=float))
    n = len(samples)
    result = dict(n=n, mean=None, median=None, std=None, p5=None, p95=None, ci95=None)
    if not n:
        return result
    p5, median, p95 = np.quantile(samples, [0.05, 0.5, 0.95])
    result.update(mean=float(samples.mean()), median=float(median), p5=float(p5), p95=float(p95))
    if n > 1:
        result["std"] = float(samples.std(ddof=1))
        if confidence:
            rng = np.random.default_rng(BOOTSTRAP["seed"])
            # Chunk the draws to bound memory without changing the seeded sequence.
            means = np.concatenate([
                rng.choice(samples, size=(min(100, BOOTSTRAP["iterations"] - start), n)).mean(axis=1)
                for start in range(0, BOOTSTRAP["iterations"], 100)
            ])
            result["ci95"] = list(map(float, np.quantile(means, [0.025, 0.975])))
    return result


def scene_means(rows, metric):
    by_scene = defaultdict(list)
    for row in rows:
        value = metric_value(row, metric)
        if value is not None:
            by_scene[row["scene_id"]].append(value)
    return {scene: sum(values) / len(values) for scene, values in by_scene.items()}


def paired_statistics(current, baseline, metric, eligible):
    by_current = {(row["scene_id"], row.get("zone")): row for row in current if row["scene_id"] in eligible}
    by_base = {(row["scene_id"], row.get("zone")): row for row in baseline if row["scene_id"] in eligible}
    all_keys = by_current.keys() | by_base.keys()
    pairs, differences = {}, defaultdict(list)
    for scene, zone in sorted(by_current.keys() & by_base.keys()):
        value = metric_value(by_current[scene, zone], metric)
        ref = metric_value(by_base[scene, zone], metric)
        if value is not None and ref is not None:
            pairs[scene, zone] = value - ref
            differences[scene].append(value - ref)
    means = [sum(values) / len(values) for values in differences.values()]
    direction = METRICS[metric][2]
    wins = sum(value > 0 if direction == "max" else value < 0 for value in means) if direction else None
    ties = sum(value == 0 for value in means)
    informative = len(means) - ties
    # A two-sided exact sign test uses non-tied scene means. Without a preferred
    # direction it still tests whether positive and negative signs balance.
    positive = sum(value > 0 for value in means)
    p = float(binomtest(positive, informative).pvalue) if informative >= 2 else None
    return describe(means) | dict(rows=len(pairs), excluded_rows=len(all_keys)-len(pairs),
        wins=wins, ties=ties, win_rate=wins/len(means) if means and wins is not None else None,
        p_value=p, sign_test_n=informative), pairs


def _key(experiment, record, revision, algorithm, mic):
    return "AS-" + digest([experiment, record, revision, algorithm, mic])


def _local_state(workbench):
    path = workbench.jobs.root / ".statistics-lab.json"
    return path, read(path) if path.is_file() else {"plans": {}, "cases": {}}


def _published(archive):
    directory = local_child(archive.root.parent, "comparisons")
    return [read(path) for path in sorted(directory.glob("*.json")) if path.is_file() and not path.is_symlink()]


def _index(workbench):
    if not (workbench.archive / "INDEX.csv").exists():
        return {}, {}, []
    active = {row["experiment_id"]: row for row in workbench.jobs.research().entries()}
    archives, published, rejected = {}, [], []
    for entry in read_archive(workbench.archive):
        owner = entry["experiment_id"]
        if entry["status"] == "invalidated" or (entry["visibility"] == "research" and
                (owner not in active or active[owner]["status"] == "invalidated")):
            continue
        try:
            archive = EvaluationArchive(workbench.archive, owner)
            document = read_archive(workbench.archive, owner)
            collections = _published(archive)
        except (OSError, KeyError, ValueError):
            rejected.append(entry["name"])
            continue
        published.extend(collections)
        archives[owner] = (archive, document, active.get(owner, entry))
    pinned, membership, collection_models = defaultdict(set), defaultdict(set), {}
    for collection in published:
        for result, model in zip(collection.get("results", []), collection.get("models", [])):
            owner, identifier, revision = result.get("source"), result.get("evaluation_id"), result.get("revision")
            if owner in archives and identifier and revision is not None:
                pinned[owner].add(identifier)
                membership[owner, identifier, revision].add(collection["id"])
                collection_models[owner, identifier, revision] = model
    index = {}
    for owner, (archive, document, entry) in archives.items():
        display = workbench.evaluation_metadata(owner)
        runs = {row["metadata"]["run_id"]: row for row in document["runs"]}
        configs = {}
        variants = Variants(workbench.jobs).list(owner) if archive.root.is_dir() else []
        identifiers = pinned[owner] | {path.name for path in archive.root.glob("EVAL-*")
                                       if not path.is_symlink() and path.is_dir()}
        for identifier in sorted(identifiers):
            if display.get(identifier, {}).get("state") == "trashed":
                continue
            history = archive.revisions(identifier)
            latest = next((row for row in reversed(history) if row["note"] != "imported"), None)
            if latest is None and history:
                latest = history[-1]
            for record in history:
                revision = record["revision"]
                scope = (owner, identifier, revision)
                identity = record["identity"]
                if workbench.jobs.invalidation(identity["stage"]) or workbench.jobs.invalidation(record["run_id"]):
                    continue
                stage = runs.get(identity["stage"], {})
                metadata, stats = stage.get("metadata", {}), stage.get("statistics.json") or {}
                stage_id = identity["stage"]
                if stage_id not in configs:
                    directory = local_child(local_child(archive.root.parent, "repetitions"), stage_id)
                    config_file = local_child(directory, "config.json")
                    configs[stage_id] = read(config_file) if config_file.is_file() else {}
                training = configs[stage_id]
                choices = collection_models.get(scope, {})
                checkpoint = record["checkpoint_id"]
                mode = record.get("provenance", {}).get("output_mode")
                recorded_variant = (choices.get("variant") or {}).get("id")
                registered = next((variant["id"] for variant in variants
                    if variant["source"]["checkpoint"] == checkpoint and
                    variant["source"]["sha256"] == identity.get("weight_sha256") and
                    variant["processing"] == processing(identity)), None)
                if mode not in (None, "deployment"):
                    mode = registered or recorded_variant or mode
                embedded = (training.get("train") or {}).get("training_calibration")
                explicit_training_config = isinstance(training.get("train"), dict)
                can_listen = mode == "deployment" or bool(registered) or bool(
                    mode == "raw" and explicit_training_config and not embedded and not processing(identity))
                step = choices.get("step")
                if step is None:
                    if checkpoint == (metadata.get("checkpoint") or {}).get("id"):
                        step = stats.get("best_checkpoint_step", stats.get("end_step", metadata.get("training_steps")))
                    elif checkpoint == stats.get("latest_checkpoint_id"):
                        step = stats.get("end_step", metadata.get("training_steps"))
                    else:
                        step = next((item["step"] for item in stats.get("checkpoint_snapshots", [])
                                     if item["id"] == checkpoint), None)
                for algorithm, part in record["parts"].items():
                    neural = algorithm not in CLASSICAL
                    mic = identity["mic_count"]
                    sid = _key(owner, identifier, revision, algorithm, mic)
                    tags = sorted(membership[scope]) if scope in membership and neural else []
                    row = dict(id=sid, experiment=owner, experiment_number=entry.get("number", ""),
                        experiment_title=entry.get("title", entry["name"]), record=identifier,
                        run=record["run_id"], revision=revision, algorithm=algorithm, kind="incremental",
                        dataset=identity["dataset"], split=identity["split"], mic_count=mic,
                        layout=" / ".join(identity.get("channel_ids", [])),
                        scene_count=len(identity["scene_ids"]), first_scene=identity["scene_ids"][0],
                        last_scene=identity["scene_ids"][-1], model=algorithm,
                        architecture=identity.get("model") if neural else None,
                        parameters=stats.get("parameters") if neural else None,
                        checkpoint=checkpoint if neural else None,
                        weight_sha256=identity.get("weight_sha256") if neural else None,
                        step=step if neural else None, stage=identity["stage"] if neural else None,
                        group=(choices.get("group_name") or stats.get("group_name")) if neural else None,
                        output_mode=mode if neural else None, collections=tags,
                        listen_output=("deployment" if mode == "raw" else mode) if neural and can_listen else None,
                        initialization=training.get("initialization", stats.get("initialization")) if neural else None,
                        training_budget={key: training.get(key) for key in BUDGET_FIELDS}
                            if neural and {"start_step", "planned_steps", "world_size"} <= training.keys() else None,
                        label=display.get(identifier, {}).get("name"), timing=part["timing"],
                        latest=record is latest)
                    index[sid] = (row, identity, record, archive)
        root = archive.root.parent
        for run_id, run in runs.items():
            meta = run["metadata"]
            if (meta["evaluation_protocol"] == "neural-training-validation-v1" or
                    meta.get("status") == "invalidated" or workbench.jobs.invalidation(run_id) or
                    display.get(run_id, {}).get("state") == "trashed"):
                continue
            directory = local_child(root, "repetitions") / run_id
            path = local_child(directory, "per_scene_metrics.csv")
            if not path.is_file():
                continue
            config_path = local_child(directory, "config.json")
            config = read(config_path) if config_path.is_file() else {}
            for item in run.get("summary.csv", []):
                if not item.get("algorithm") or not str(item.get("mic_count", "")).isdigit():
                    continue
                algorithm, mic = item["algorithm"], int(item["mic_count"])
                split = config.get("evaluation_split")
                sid = _key(owner, run_id, None, algorithm, mic)
                checkpoint = (meta.get("checkpoint") or {}).get("id") if algorithm not in CLASSICAL else None
                row = dict(id=sid, experiment=owner, experiment_number=entry.get("number", ""),
                    experiment_title=entry.get("title", entry["name"]), record=run_id, run=run_id,
                    revision=None, algorithm=algorithm, kind="legacy", dataset=meta["dataset_version"],
                    split=split, mic_count=mic, layout=None, scene_count=None, first_scene=None, last_scene=None,
                    model=algorithm, checkpoint=checkpoint, step=meta["training_steps"] if checkpoint else None,
                    stage=None, group=None, output_mode=None, listen_output=None, collections=[],
                    architecture=meta.get("model") or None if checkpoint else None,
                    parameters=(run.get("statistics.json") or {}).get("parameters") if checkpoint else None,
                    initialization=None, training_budget=None, weight_sha256=None,
                    label=display.get(run_id, {}).get("name"), timing={})
                identity = dict(dataset=row["dataset"], split_hash=meta["split_hash"], split=split,
                    reference=config.get("reference"), alignment=config.get("alignment"),
                    protocol=meta["evaluation_protocol"], sample_rate=config.get("sample_rate"), mic_count=mic)
                index[sid] = (row, identity, None, path)
    collections = {item["id"]: {"name": item["name"], "experiment": item["experiment"]}
                   for item in published}
    return index, collections, rejected


def sources(workbench, experiment=None):
    index, collections, rejected = _index(workbench)
    rows = [value[0] for value in index.values()]
    rows.sort(key=lambda row: (row["experiment"] != experiment, not row["checkpoint"],
                               not row.get("latest", True),
                               row["experiment_number"] or "~", row["experiment_title"],
                               -row["step"] if row["step"] is not None else 0, row["run"]))
    state = _local_state(workbench)[1]
    owner = workbench.jobs.research().get(experiment) if experiment else None
    return dict(sources=rows, collections=collections, unavailable=rejected, metrics=METRICS, dimensions=DIMENSIONS,
        numeric_dimensions=sorted(NUMERIC_DIMENSIONS), failures=FAILURES,
        hypothesis=owner.get("hypothesis") if owner else None,
        plans=[plan for plan in state["plans"].values() if plan["experiment"] == (experiment or "")])


def _resolve(index, identifiers):
    if (not isinstance(identifiers, list) or not 1 <= len(identifiers) <= MAX_SOURCES or
            any(not isinstance(key, str) or key not in index for key in identifiers) or
            len(set(identifiers)) != len(identifiers)):
        raise ValueError(f"请选择 1–{MAX_SOURCES} 项可用且不重复的评测结果")
    return [index[key] for key in identifiers]


def _csv_value(value):
    if value in (None, ""):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return value
    return number if isfinite(number) else None


def _rows(entry):
    source, _, record, archive = entry
    if record:
        return archive.rows(record, source["algorithm"])
    with archive.open(encoding="utf-8", newline="") as stream:
        return [{("legacy_rtf" if key == "rtf" else key): value
                 if key in ("scene_id", "zone", "algorithm", "failure") else _csv_value(value)
                 for key, value in row.items()}
                for row in csv.DictReader(stream) if row["algorithm"] == source["algorithm"]
                and row["mic_count"] == str(source["mic_count"])]


def _source_metadata(workbench, entry, rows, cache):
    source, identity, _, _ = entry
    output = {}
    wanted = {row["scene_id"] for row in rows}
    by_file = defaultdict(list)
    try:
        dataset, info = workbench.jobs.dataset(source["dataset"])
        config = info["config"]
        if config["split_hash"] != identity["split_hash"]:
            return output
        size = config["shard_size"]
    except (OSError, KeyError, ValueError):
        return output
    for scene in wanted:
        split, _, digits = scene.rpartition("-")
        if split not in {"train", "val", "test"} or not digits.isdigit() or (source["split"] and split != source["split"]):
            continue
        shard, index = divmod(int(digits), size)
        by_file[dataset / split / f"{shard*size:06d}.h5"].append((index, scene))
    for path, indices in by_file.items():
        try:
            sha = file_sha(path) if identity.get("shard_sha256") else None
            wanted = [(index, scene) for index, scene in indices if sha is None or identity["shard_sha256"].get(scene) == sha]
            if not wanted:
                continue
            missing = [index for index, _ in wanted if (path, index) not in cache]
            if missing:
                with h5py.File(path, "r") as store:
                    for index in missing:
                        cache[path, index] = json.loads(store["metadata"][index])
            if sha is not None and file_sha(path) != sha:
                continue
            output.update({scene: cache[path, index] for index, scene in wanted
                           if cache[path, index].get("scene_id") == scene})
        except (OSError, KeyError, IndexError, ValueError):
            continue
    return output


def _simultaneous(sources):
    events = defaultdict(int)
    if not sources or any("activity_intervals" not in item for item in sources):
        return None
    for item in sources:
        for start, end in item["activity_intervals"]:
            if end > start:
                events[start] += 1
                events[end] -= 1
    count = maximum = 0
    for time in sorted(events):
        count += events[time]
        maximum = max(count, maximum)
    return maximum


def _enrich(row, source, metadata):
    row.update({key: source.get(key) for key in
                ("dataset", "group", "model", "stage", "step", "mic_count", "layout")})
    row["experiment"] = source["experiment_number"] or source["experiment_title"]
    snr = row.get("snr_db")
    if finite(snr):
        floor = int(np.floor(round(snr, 6) / 5)) * 5
        row["snr_band"] = f"[{floor}, {floor+5}) dB"
    occupied = metadata.get("occupied")
    if isinstance(occupied, list) and row.get("zone"):
        row["activity"] = "有目标" if row["zone"] in occupied else "空区"
    elif metric_value(row, "empty_power") is not None:
        row["activity"] = "空区"
    elif metric_value(row, "si_sdr_db") is not None:
        row["activity"] = "有目标"
    if not metadata:
        return row
    sources = metadata.get("sources")
    if isinstance(sources, list):
        row.update(speakers=len(sources), simultaneous=_simultaneous(sources))
        target = next((item for item in sources if item.get("zone") == row.get("zone")), {})
        if target.get("speaker"):
            row["speaker"] = target["speaker"]
        position = target.get("position")
        m0 = metadata.get("geometry", {}).get("microphones", {}).get("M0")
        if isinstance(position, list) and len(position) == 3 and all(map(finite, position)):
            row.update(zip(("source_x", "source_y", "source_z"), position))
            if isinstance(m0, list) and len(m0) == 3 and all(map(finite, m0)):
                row["source_distance"] = dist(position, m0)
    if isinstance(metadata.get("noise"), list):
        row["noise"] = sorted({item["kind"] for item in metadata["noise"] if item.get("kind")}) or ["无噪声"]
    return row


def _condition(current, baseline, metric):
    source, identity, record, _ = current
    ref, ref_identity, ref_record, _ = baseline
    checks = {}
    for field in PAIR_FIELDS:
        left, right = identity.get(field), ref_identity.get(field)
        checks[field] = {"left": left, "right": right, "equal": left is not None and left == right}
    versions = (record or {}).get("provenance", {}).get("metric_versions", {})
    ref_versions = (ref_record or {}).get("provenance", {}).get("metric_versions", {})
    value, other = versions.get(metric), ref_versions.get(metric)
    if metric in TIMING:
        # Run ID belongs to provenance, not the measurement method.
        value = {key: val for key, val in source["timing"].items() if key != "run_id"}
        other = {key: val for key, val in ref["timing"].items() if key != "run_id"}
    if value is not None or other is not None:
        checks["metric_version"] = {"left": value, "right": other, "equal": bool(value) and value == other}
    left_version, right_version = identity.get("classical_version"), ref_identity.get("classical_version")
    if left_version or right_version:
        checks["scoring_version"] = {"left": left_version, "right": right_version,
                                     "equal": bool(left_version) and left_version == right_version}
    scientific = all(item["equal"] for item in checks.values())
    for field in ("mic_count", "layout", "step", "model", "stage", "output_mode",
                  "architecture", "parameters", "initialization", "training_budget"):
        value, other = source.get(field), ref.get(field)
        checks[field] = {"left": value, "right": other, "equal": value is not None and value == other}
    a, b = identity.get("shard_sha256", {}), ref_identity.get("shard_sha256", {})
    overlap = set(a) & set(b)
    eligible = {scene for scene in overlap if a[scene] and a[scene] == b[scene]} if scientific else set()
    checks["range"] = {"left": _span(source), "right": _span(ref),
                       "equal": bool(a) and a.keys() == b.keys()}
    checks["shards"] = {"left": len(a), "right": len(b),
                        "equal": bool(a) and a == b, "verified_common": len(eligible),
                        "mismatch": len(overlap)-sum(bool(a[scene]) and a[scene] == b[scene] for scene in overlap)}
    tags = sorted(set(source["collections"]) & set(ref["collections"]))
    same_checkpoint = source.get("weight_sha256") and source["weight_sha256"] == ref.get("weight_sha256")
    trained = source["checkpoint"] or ref["checkpoint"]
    verified = (not trained or bool(same_checkpoint) or all(
        checks[key]["equal"] for key in ("step", "training_budget", "initialization")))
    formal = bool(tags and scientific and checks["range"]["equal"] and checks["shards"]["equal"] and verified)
    return checks, eligible, formal, tags, scientific


def _span(source):
    return [source["first_scene"], source["last_scene"], source["scene_count"]]


def _filter_value(value, rule):
    if isinstance(rule, list):
        values = value if isinstance(value, list) else [value]
        return any(str(item) in rule for item in values if item is not None)
    return finite(value) and (rule.get("min") is None or value >= rule["min"]) and (
        rule.get("max") is None or value <= rule["max"])


def _query(data, index):
    entries = _resolve(index, data.get("sources"))
    metric, group = data.get("metric", "si_sdri_db"), data.get("group", "")
    baseline, filters = data.get("baseline"), data.get("filters", {})
    failure = data.get("failure", "low")
    case_scope = data.get("case_scope", "active")
    chart_x, chart_series = data.get("chart_x", "scene_id"), data.get("chart_series", "")
    chart_x_metric = chart_x.removeprefix("metric:") if isinstance(chart_x, str) else None
    if (not isinstance(metric, str) or metric not in METRICS or group not in ("", *DIMENSIONS) or
            not isinstance(failure, str) or failure not in FAILURES or
            (chart_x not in ("source", *DIMENSIONS) and chart_x_metric not in METRICS) or
            chart_series not in ("", *DIMENSIONS) or case_scope not in CASE_FILTERS or
            not isinstance(filters, dict) or any(key not in DIMENSIONS for key in filters) or
            baseline not in (None, *data["sources"])):
        raise ValueError("指标、分组、基准或筛选条件无效")
    for key, rule in filters.items():
        if isinstance(rule, dict) and key in NUMERIC_DIMENSIONS and rule and set(rule) <= {"min", "max"}:
            if all(finite(value) for value in rule.values()) and rule.get("min", -np.inf) <= rule.get("max", np.inf):
                continue
        if not isinstance(rule, list) or not rule or len(rule) > 64 or any(
                not isinstance(value, str) or len(value) > 240 for value in rule):
            raise ValueError("筛选值无效")
    return entries, dict(sources=data["sources"], metric=metric, group=group, baseline=baseline,
                         filters=filters, failure=failure, marked_only=data.get("marked_only") is True,
                         case_scope=case_scope,
                         chart_x=chart_x, chart_series=chart_series)


def _dimensions(rows):
    output = defaultdict(set)
    for row in rows:
        for dimension in DIMENSIONS:
            value = row.get(dimension)
            if value is not None:
                output[dimension].update(value if isinstance(value, list) else [value])
    return {key: sorted(values) for key, values in output.items()}


def _group_values(row, group):
    if not group:
        return [""]
    value = row.get(group)
    return value if isinstance(value, list) else [value]


def _case_id(row):
    return digest([row["source"], row["scene_id"], row.get("zone")])


def _case_rows(entries, by_source, selected, config, notes):
    failure = config["failure"]
    metric = FAILURES[failure][1]
    highest = FAILURES[failure][2]
    baseline = config["baseline"]
    scope = config["case_scope"]
    per_scene = {}
    for entry in entries:
        source = entry[0]["id"]
        if failure == "regression":
            if not baseline or source == baseline:
                continue
            checks, eligible, formal, tags, scientific = _condition(entry, selected[baseline], metric)
            _, deltas = paired_statistics(by_source[source], by_source[baseline], metric, eligible)
        for row in by_source[source]:
            value = deltas.get((row["scene_id"], row.get("zone"))) if failure == "regression" else metric_value(row, metric)
            if (value is None or (failure in ("polarity", "clipping") and value <= 0) or
                    (failure == "regression" and value >= 0)):
                continue
            key = _case_id(row)
            annotation = notes.get(key, {})
            if (scope in ("active", "favorite") and annotation.get("archived")) or (
                    scope == "archived" and not annotation.get("archived")) or (
                    scope == "favorite" and not annotation.get("favorite")):
                continue
            if config["marked_only"] and not annotation.get("marked"):
                continue
            item = dict(id=key, source=source, scene_id=row["scene_id"], zone=row.get("zone"),
                        value=value, metric=metric, note=annotation.get("note", ""),
                        favorite=annotation.get("favorite", False), archived=annotation.get("archived", False),
                        hypothesis=annotation.get("hypothesis"),
                        marked=annotation.get("marked", False))
            sort_value = -value if highest else value
            scene_key = source, row["scene_id"]
            if scene_key not in per_scene or sort_value < per_scene[scene_key][0]:
                per_scene[scene_key] = sort_value, item
    return [item for _, item in sorted(per_scene.values(), key=lambda pair: (pair[0], pair[1]["scene_id"], pair[1]["source"]))]


def _plot_rows(rows, config):
    """Reduce jointly valid x/y seat pairs within scene and selected strata."""
    metric, field, series = config["metric"], config["chart_x"], config["chart_series"]
    x_metric = field.removeprefix("metric:") if field.startswith("metric:") else None
    bins = defaultdict(list)
    for row in rows:
        y = metric_value(row, metric)
        x = row["source"] if field == "source" else row.get(field)
        if x_metric:
            x = metric_value(row, x_metric)
        if y is None or x is None:
            continue
        for label in _group_values(row, series):
            # For numeric axes the mean is over the same valid seat pairs.
            numeric = x_metric or field in NUMERIC_DIMENSIONS and field not in ("step", "mic_count", "speakers", "simultaneous")
            group = None if numeric else x
            for category in (group if isinstance(group, list) else [group]):
                bins[row["source"], row["scene_id"], label, category].append((x, y))
    output = []
    for (source, scene, label, category), samples in bins.items():
        x = category if category is not None else sum(item[0] for item in samples)/len(samples)
        y = sum(item[1] for item in samples)/len(samples)
        output.append(dict(source=source, scene_id=scene, group=label, x=x, y=y, zones=len(samples)))
    return output


def holm(values):
    """Adjust the tested p-values of one selected metric with Holm's method."""
    output = [None] * len(values)
    measured = sorted((value, index) for index, value in enumerate(values) if value is not None)
    previous = 0.0
    for rank, (value, index) in enumerate(measured):
        previous = min(1.0, max(previous, (len(measured)-rank) * value))
        output[index] = previous
    return output


def _crosstalk(rows):
    by_cell = defaultdict(list)
    for row in rows:
        if row.get("zone") not in ZONE_ORDER or row.get("failure"):
            continue
        for zone, metric in zip(ZONE_ORDER, COUPLING):
            value = metric_value(row, metric)
            if value is not None:
                by_cell[row["source"], row["zone"], zone].append(value)
    return [dict(source=source, output=output, reference=reference, n=len(values), mean=float(np.mean(values)),
                 median=float(np.median(values)), min=min(values), max=max(values))
            for (source, output, reference), values in by_cell.items()]


def analyze(workbench, data):
    index, collections, rejected = _index(workbench)
    entries, config = _query(data, index)
    metric, group, filters = config["metric"], config["group"], config["filters"]
    baseline = config["baseline"]
    by_source, all_rows, selected, cache, verified_local = {}, [], {}, {}, {}
    available_metrics = set()
    for entry in entries:
        source = entry[0]
        rows = _rows(entry)
        if len(rows) + len(all_rows) > MAX_ROWS:
            raise ValueError("所选结果最多支持 30000 条场景区域记录，请缩小对照范围")
        metadata = _source_metadata(workbench, entry, rows, cache)
        verified_local[source["id"]] = metadata.keys()
        enriched = []
        seen = set()
        for row in rows:
            row_key = row["scene_id"], row.get("zone")
            if row_key in seen:
                raise ValueError("归档包含重复的场景与区域")
            seen.add(row_key)
            found = {key: row[key] for key in (*METRICS, *DIMENSIONS, *COUPLING, "failure", "legacy_rtf")
                     if key in row}
            found.update({f"{key}_status": row[f"{key}_status"] for key in METRICS if f"{key}_status" in row})
            available_metrics |= {key for key in METRICS if metric_value(found, key) is not None}
            enriched.append(_enrich(found | {"source": source["id"]}, source, metadata.get(row["scene_id"], {})))
        all_rows.extend(enriched)
        by_source[source["id"]] = [row for row in enriched if all(
            _filter_value(row.get(key), rule) for key, rule in filters.items())]
        selected[source["id"]] = entry
    rows = [row for batch in by_source.values() for row in batch]
    stats, groups, comparisons = [], [], []
    for entry in entries:
        source = entry[0]
        sid = source["id"]
        items = by_source[sid]
        means = scene_means(items, metric)
        statuses = defaultdict(int)
        for row in items:
            if metric_value(row, metric) is not None:
                statuses["valid"] += 1
            else:
                statuses["failed" if row.get("failure") else row.get(f"{metric}_status") or "missing"] += 1
        stats.append(dict(source=sid, rows=len(items), scenes=len({row["scene_id"] for row in items}),
            statuses=dict(statuses), **describe(list(means.values()))))
        candidates = defaultdict(list)
        for row in items:
            for value in _group_values(row, group):
                candidates[value].append(row)
        for value, batch in sorted(candidates.items(), key=lambda item: (item[0] is None, item[0])):
            grouped = scene_means(batch, metric)
            groups.append(dict(source=sid, group=value, **describe(list(grouped.values()), confidence=False)))
        if baseline and sid != baseline:
            checks, eligible, formal, tags, comparable = _condition(entry, selected[baseline], metric)
            paired, _ = paired_statistics(items, by_source[baseline], metric, eligible)
            base_means = list(scene_means(by_source[baseline], metric).values())
            avg = sum(means.values())/len(means) if means else None
            avg_base = sum(base_means)/len(base_means) if base_means else None
            difference = avg-avg_base if comparable and avg is not None and avg_base is not None else None
            relative = (difference/avg_base if difference is not None and metric in RATIO
                        and avg_base > 0 and avg >= 0 else None)
            comparisons.append(dict(source=sid, checks=checks, formal=formal, collections=tags,
                eligible_scenes=len(eligible), listening_scenes=sorted(_condition(entry, selected[baseline], None)[1]
                    & verified_local[sid] & verified_local[baseline]),
                absolute=difference, relative=relative, paired=paired))
    notes = _local_state(workbench)[1]["cases"].get(data.get("id") or "", {})
    cases = _case_rows(entries, by_source, selected, config, notes)
    for item, adjusted in zip(comparisons, holm([row["paired"]["p_value"] for row in comparisons])):
        item["paired"]["p_holm"] = adjusted
    plot = _plot_rows(rows, config)
    return dict(config=config, method=dict(unit=UNITS, bootstrap=BOOTSTRAP,
                sign_test="双侧精确符号检验，排除平局；同一指标内 Holm 校正"),
                metrics=sorted(available_metrics), dimensions=_dimensions(all_rows), sources=[item[0] for item in entries],
                stats=stats, groups=groups, comparisons=comparisons, plot=plot, rows=rows, crosstalk=_crosstalk(rows),
                failure=cases[:250], failure_count=len(cases))


def mutate(workbench, data):
    owner = data.get("id") or ""
    experiment = workbench.jobs.research().get(owner) if owner else None
    if owner and not experiment:
        raise ValueError("所属实验不可用")
    action = data.get("action")
    path = workbench.jobs.root / ".statistics-lab.json"
    index, _, _ = _index(workbench)
    if action == "save":
        _, query = _query(data, index)
        name = data.get("name")
        if not isinstance(name, str) or not name.strip() or len(name.strip()) > 100:
            raise ValueError("请输入不超过 100 字的方案名称")
        chart = data.get("chart", {})
        if not isinstance(chart, dict) or len(json.dumps(chart)) > 4000:
            raise ValueError("图表配置无效")
    elif action == "case":
        source = data.get("source")
        (entry,) = _resolve(index, [source])
        scene, zone, note = data.get("scene_id"), data.get("zone"), data.get("note", "")
        if not isinstance(note, str) or len(note) > 2000:
            raise ValueError("研究备注最多 2000 字")
        if not any((row["scene_id"], row.get("zone")) == (scene, zone) for row in _rows(entry)):
            raise ValueError("场景区域不在所选评测中")
    else:
        raise ValueError("无效的分析操作")
    with lock(workbench.jobs.root / ".statistics-lab.lock"):
        _, state = _local_state(workbench)
        now = datetime.now(timezone.utc).isoformat()
        if action == "save":
            identifier = uuid4().hex
            result = dict(id=identifier, name=name.strip(), experiment=owner, query=query, chart=chart, updated=now)
            state["plans"][identifier] = result
        else:
            identifier = _case_id(dict(source=source, scene_id=scene, zone=zone))
            hypothesis = None
            if data.get("link_hypothesis") is True and experiment and experiment.get("hypothesis"):
                previous = state["cases"].get(owner, {}).get(identifier, {})
                hypothesis = previous.get("hypothesis") or {
                    "experiment": owner, "revision": experiment["revision"], "text": experiment["hypothesis"]}
            result = dict(id=identifier, marked=data.get("marked") is True, note=note.strip(), updated=now,
                          archived=data.get("archived") is True, favorite=data.get("favorite") is True,
                          hypothesis=hypothesis)
            state["cases"].setdefault(owner, {})[identifier] = result
        dump(path, state)
    return result
