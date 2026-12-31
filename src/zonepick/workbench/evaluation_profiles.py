"""Persistent evaluation protocols and immutable execution previews."""
import json
from hashlib import sha256
from uuid import uuid4

import h5py

from zonepick.datasets.generate import digest, dump
from zonepick.evaluation.incremental import METRICS, condition, prediction_keys
from zonepick.experiments.evaluations import EvaluationArchive, evaluation_id
from zonepick.regions.car_zones import ZONE_ORDER
from zonepick.simulation.car_geometry import LAYOUT_SIZES, load_car_geometry
from zonepick.training.config import SPATIALNET_RANDOM_INITIALIZATION
from zonepick.workbench.evaluations import available_snapshots, build_plan, _metric_versions
from zonepick.workbench.jobs import local_child, lock, read
from zonepick.workbench.inference_variants import Variants, options, processing, semantic

CONTROLS = ("dataset", "split_hash", "split", "scene_ids", "shard_sha256", "mic_count",
            "channel_ids", "reference", "alignment", "protocol", "sample_rate", "classical_version")
VARIABLES = ("architecture", "mic_count", "output", "step", "group")
ARRAY_FIELDS = ("mic_count", "channel_ids")


def shared_m0_layout(identity):
    mic = identity["mic_count"]
    if mic not in LAYOUT_SIZES or identity["reference"] != "physical-M0-reverberant-v1":
        return False
    # The frozen target is the M0 source image for every array. The two-mic
    # layout uses M9 as its algorithm input reference and aligns classical output to M0.
    return list(load_car_geometry().layout(mic).channel_ids) == identity["channel_ids"]


def training_controls(plan):
    # Initial validation logs a readout with an independent loader and save=False.
    # Keep it in the plan for provenance, outside the training equivalence check.
    return {key: value for key, value in plan["training_conditions"].items() if key != "validate_initial"}


def cross_array_checks(plans):
    identities = [plan["identity"] for plan in plans]
    reference = plans[0]
    spec = {key: value for key, value in identities[0]["model"].items() if key != "mic_count"}
    calibration = identities[0].get("postprocess")
    mode = reference["output_mode"]
    checks = {
        "physical_M0_layout": all(map(shared_m0_layout, identities)),
        "same_spatialnet": spec.get("name") == "spatialnet_small" and all(
            {key: value for key, value in identity["model"].items() if key != "mic_count"} == spec
            for identity in identities),
        "same_random_training": all(
            plan["step"] == reference["step"]
            and (plan["role"] == "best") == (reference["role"] == "best")
            and training_controls(plan) == training_controls(reference)
            and plan["training_conditions"]["initialization"] == SPATIALNET_RANDOM_INITIALIZATION
            for plan in plans),
        "matched_output": all(
            plan["output_mode"] == mode and "output_processing" not in identity
            and (mode in ("raw", "deployment") or (
                mode == "fixed" and calibration is not None
                and identity.get("postprocess") is not None
                and identity["postprocess"]["binding"]["weight_sha256"] == identity["weight_sha256"]
                and all(identity["postprocess"][key] == calibration[key]
                        for key in ("train_scene_ids", "train_shard_sha256"))
            )) for plan, identity in zip(plans, identities)),
    }
    return [dict(field=key, equal=valid, allowed=valid) for key, valid in checks.items()]


def controls(identity, metrics):
    return {key: identity[key] for key in CONTROLS} | dict(
        metrics=metrics, metric_versions=_metric_versions(metrics), segment="full_scene",
        aggregation="region_mean", active_target_power_min=1e-10, empty_reference="all_zero")


def classical_preview(jobs, request):
    if not jobs.research().get(request["id"]):
        raise ValueError("所属实验不可用")
    dataset, info = jobs.dataset(request["dataset"])
    config = info["config"]
    limit, mic = request["limit"], request["mic"]
    if type(limit) is not int or not 1 <= limit <= min(1000, config["counts"]["val"]):
        raise ValueError(f"请选择实际范围，验证集共 {config['counts']['val']} 个场景")
    if type(mic) is not int or mic not in (2, 3, 4, 6, 8):
        raise ValueError("阵列不可用")
    identity, _, _ = condition(jobs.project, dataset, config, "val", 0, limit, mic)
    resolved = controls(identity, [])
    return dict(controls=resolved, preview_digest=digest(resolved))


def preview(jobs, request):
    owner = request["id"]
    if not jobs.research().get(owner):
        raise ValueError("所属实验不可用")
    models = request["models"]
    if not isinstance(models, list) or not 1 <= len(models) <= 24 or any(not isinstance(model, dict) for model in models):
        raise ValueError("请选择 1 至 24 个推理方案")
    variables = request.get("variables", ["group", "step", "output"])
    if not isinstance(variables, list) or any(v not in VARIABLES for v in variables):
        raise ValueError("有未识别的研究变量")
    workflow = request.get("workflow")
    if workflow not in (None, "regular", "mechanism"):
        raise ValueError("未知评测入口")
    fixed_step = request.get("fixed_step")
    if fixed_step is not None and (type(fixed_step) is not int or fixed_step < 1):
        raise ValueError("固定训练步数无效")
    identifier = request.get("profile_id")
    profile = Protocols(jobs).get(owner, identifier) if identifier else None
    scope = {key: (profile["scope"][key] if profile else request[key])
             for key in ("split", "start", "limit", "metrics")}
    force = request.get("force", False)
    items, plans, seen = [], [], set()
    snapshots = {}
    for model in models:
        source = model.get("experiment", owner)
        variant = None
        try:
            source_entry = jobs.research().get(source, include_deleted=True)
            if not source_entry or source_entry.get("deleted_at") or source_entry["status"] == "invalidated":
                raise ValueError("来源实验不可用")
            output = options(jobs, source, model) if workflow else dict(
                output_mode=model.get("output_mode"), calibration_id=model.get("calibration_id"),
                calibrated=model.get("calibrated", False))
            plan = build_plan(jobs, source, model["stage"], model["role"], **scope, force=force,
                              expected_sha256=model.get("sha256"), expected_checkpoint=model.get("checkpoint"),
                              **output)
            if workflow and model.get("variant_id"):
                variant = Variants(jobs).get(model["variant_id"], source, model)
                if variant["processing"] != processing(plan["identity"]):
                    raise ValueError("登记方案的实际参数已变化")
            if fixed_step is not None and source == owner and plan["step"] != fixed_step:
                raise ValueError(f"此对照需要 {fixed_step} 步检查点")
            if source not in snapshots:
                snapshots[source] = {(row["stage"], row["role"]): row for row in available_snapshots(jobs, source)}
            snapshot = snapshots[source].get((model["stage"], model["role"]))
            if snapshot is None or snapshot["sha256"] != plan["identity"]["weight_sha256"]:
                raise ValueError("阶段记录或权重摘要已变化，请重新预览")
        except (KeyError, OSError, ValueError, RuntimeError) as error:
            items.append(dict(model=model, error=str(error)))
            continue
        identity = plan["identity"]
        eid = evaluation_id(identity)
        if eid in seen:
            continue
        seen.add(eid)
        record = EvaluationArchive(jobs.archive, source).latest(eid)
        missing = sorted(set(plan["metrics"]) - set.intersection(
            *(set(part["metrics"]) for part in record["parts"].values()))) if record else plan["metrics"]
        raw = {key: val for key, val in identity.items() if key not in ("postprocess", "output_processing")}
        key = prediction_keys(raw)[identity["model"].get("name", "neural_baseline_v0")]
        cached = sum((jobs.root / "web-v2-preview" / (sha256(
            f"{key}:{scene}:{identity['mic_count']}".encode()).hexdigest()+".npy")).is_file()
                     for scene in identity["scene_ids"])
        item = dict(group_name=snapshot["group_name"], training_budget=dict(step=snapshot["end_step"], epoch=snapshot["epoch"]),
                    architecture=identity["model"], training_monitoring=plan["training_conditions"]["validate_initial"],
                    model=dict(model, group_id=plan["group_id"]), source=source, checkpoint=plan["checkpoint_id"],
                    mic_count=identity["mic_count"], channel_ids=identity["channel_ids"],
                    step=plan["step"], series_id=plan["series_id"], l1_weight=plan["l1_weight"],
                    output_mode=plan["output_mode"], processing=processing(identity), variant=variant, execution_options=output,
                    training_calibration=plan["training_calibration"],
                    evaluation_id=eid, revision=record["revision"] if record else None,
                    missing=missing, raw_cached=cached,
                    execution=("repeat" if force else "reuse" if record and not missing else
                               "supplement" if record else "derive" if cached == len(identity["scene_ids"])
                               else "inference"))
        items.append(item)
        plans.append(plan)
    checks = []
    if plans:
        head = plans[0]["identity"]
        same = dict(controls(head, plans[0]["metrics"]))
        cross_array = ("mic_count" in variables
                       and len({plan["identity"]["mic_count"] for plan in plans}) > 1)
        for key in CONTROLS:
            varied = key in ARRAY_FIELDS and cross_array
            equal = all(plan["identity"][key] == head[key] for plan in plans)
            checks.append(dict(field=key, equal=equal, allowed=varied or equal))
        for name, values in (
            ("architecture", [{k: v for k, v in p["identity"]["model"].items()
                               if k != "mic_count" or "mic_count" not in variables} for p in plans]),
            ("output", [processing(p["identity"]) if workflow and not cross_array else p["output_mode"]
                        for p in plans]),
            ("step", [p["step"] for p in plans]),
            ("group", [(p["identity"]["experiment"], p["group_id"]) for p in plans]),
        ):
            equal = all(v == values[0] for v in values)
            checks.append(dict(field=name, equal=equal, allowed=equal or name in variables))
        if cross_array:
            checks.extend(cross_array_checks(plans))
        if profile:
            saved = profile["protocol"]
            allowed = saved == same or (
                cross_array and shared_m0_layout(saved)
                and all(saved[key] == same[key] for key in same.keys() - set(ARRAY_FIELDS)))
            checks.append(dict(field="saved_protocol", equal=saved == same, allowed=allowed))
    else:
        same = {}
    can_submit = bool(plans) and all("error" not in row for row in items) and all(check["allowed"] for check in checks)
    material = dict(experiment=owner, profile_id=identifier, scope=scope, controls=same,
                    variables=variables, checks=checks, plans=plans, force=force)
    if workflow:
        material.update(workflow=workflow, fixed_step=fixed_step,
                        objects=[item["model"].get("variant_id") for item in items])
    diagnostics = {}
    if plans:
        for key in CONTROLS:
            diagnostics[key] = [plan["identity"][key] for plan in plans]
        diagnostics.update(
            zone_order=list(ZONE_ORDER),
            architecture=[plan["identity"]["model"] for plan in plans],
            step=[plan["step"] for plan in plans],
            group=[plan["group_id"] for plan in plans],
            output=[processing(plan["identity"]) for plan in plans],
            checkpoint_role=[plan["role"] for plan in plans],
            same_random_training=[training_controls(plan) for plan in plans],
            physical_M0_layout=[dict(reference=p["identity"]["reference"], channels=p["identity"]["channel_ids"])
                                for p in plans],
            same_spatialnet=[p["identity"]["model"] for p in plans],
            matched_output=[dict(mode=p["output_mode"], **processing(p["identity"])) for p in plans])
        if profile:
            diagnostics["saved_protocol"] = [profile["protocol"], same]
    return material | dict(items=items, diagnostics=diagnostics, can_submit=can_submit,
                           preview_digest=digest(material))


def scene_labels(jobs, protocol):
    dataset, info = jobs.dataset(protocol["dataset"])
    config = info["config"]
    wanted = protocol["scene_ids"]
    if not wanted:
        return []
    start = int(wanted[0].rsplit("-", 1)[1])
    identity, tasks, _ = condition(jobs.project, dataset, config, protocol["split"],
                                   start, len(wanted), protocol["mic_count"])
    if any(identity[key] != protocol[key] for key in CONTROLS):
        raise ValueError("场景身份已变化，请重新预览")
    output = []
    for shard, indices in tasks.items():
        with h5py.File(shard, "r") as store:
            for index, scene in indices:
                meta = json.loads(store["metadata"][index])
                row = dict(scene_id=scene)
                for key in ("snr_db", "room_scale", "absorption", "occupied", "sir_db", "language"):
                    if key in meta:
                        row[key] = meta[key]
                if "sources" in meta:
                    row["speakers"] = len(meta["sources"])
                if "noise" in meta:
                    row["noise_types"] = [x["kind"] for x in meta["noise"] if "kind" in x]
                if "activity" in store:
                    flags = store["activity"][index]
                    from zonepick.regions.car_zones import ZONE_ORDER

                    row["active_zones"] = [zone for zone, flag in zip(ZONE_ORDER, flags) if flag.any()]
                output.append(row)
    return output


class Protocols:
    def __init__(self, jobs):
        self.jobs = jobs
        self.path = jobs.root / ".evaluation-profiles.json"

    def _records(self):
        return read(self.path) if self.path.is_file() else {}

    def list(self, owner):
        return [r for r in self._records().values() if r["experiment"] == owner]

    def get(self, owner, identifier):
        row = self._records().get(identifier)
        if not row or row["experiment"] != owner or row["archived"]:
            raise ValueError("评测方案不可用")
        return row

    def saved(self, owner, identifier):
        if not identifier:
            return
        with lock(self.jobs.root / ".evaluation-profiles.lock"):
            records = self._records()
            self.get(owner, identifier)
            records[identifier]["used"] = True
            dump(self.path, records)

    def mutate(self, request):
        owner, action = request["id"], request["action"]
        if not self.jobs.research().get(owner):
            raise ValueError("所属实验不可用")
        with lock(self.jobs.root / ".evaluation-profiles.lock"):
            records = self._records()
            identifier = request.get("profile_id")
            prior = records.get(identifier)
            if action != "create" and (not prior or prior["experiment"] != owner):
                raise ValueError("评测方案不存在")
            if action in ("archive", "restore"):
                prior["archived"] = action == "archive"
            else:
                if action not in ("create", "edit", "copy") or (action == "edit" and prior["used"]):
                    raise ValueError("已使用方案的评测条件不可编辑，可复制为新方案")
                name = request.get("name", "").strip()
                if not name or len(name) > 100:
                    raise ValueError("请输入方案名称")
                if "scope" not in request and action == "copy":
                    prior = dict(prior, name=name, archived=False, used=False)
                else:
                    scope = request["scope"]
                    split, start, limit, metrics = (scope[key] for key in ("split", "start", "limit", "metrics"))
                    dataset, info = self.jobs.dataset(scope["dataset"])
                    config = info["config"]
                    if (split not in ("train", "val", "test") or type(start) is not int or start < 0
                            or type(limit) is not int or not 1 <= limit <= 1000
                            or start + limit > config["counts"][split] or not isinstance(metrics, list)
                            or any(m not in METRICS for m in metrics)):
                        raise ValueError("评测范围或指标无效；请按实际可用场景调整")
                    identity, _, _ = condition(self.jobs.project, dataset, config, split, start, limit, scope["mic"])
                    scope = dict(scope, metrics=sorted(set(metrics)))
                    prior = dict(experiment=owner, name=name, scope=scope,
                                 protocol=controls(identity, scope["metrics"]), used=False, archived=False)
                if action in ("create", "copy"):
                    identifier = "P-" + uuid4().hex
            prior["id"] = identifier
            records[identifier] = prior
            dump(self.path, records)
            return prior


class Collections:
    """Local research references to immutable evaluation revisions."""
    def __init__(self, jobs):
        self.jobs = jobs
        self.path = jobs.root / ".evaluation-collections.json"

    def _records(self):
        return read(self.path) if self.path.is_file() else {}

    def list(self, owner):
        published = {}
        try:
            archive = EvaluationArchive(self.jobs.archive, owner)
        except FileNotFoundError:
            archive = None
        if archive is not None:
            directory = local_child(archive.root.parent, "comparisons")
            for path in sorted(directory.glob("*.json")):
                if path.is_symlink() or not path.is_file():
                    continue
                row = read(path)
                if row["experiment"] == owner:
                    published[row["id"]] = row
        return [row for row in (published | self._records()).values() if row["experiment"] == owner]

    def add(self, identifier, material, results):
        with lock(self.jobs.root / ".evaluation-profiles.lock"):
            records = self._records()
            owner = material["experiment"]
            protocol = material["controls"]
            name = f'{protocol["split"]} · {protocol["scene_ids"][0]}–{protocol["scene_ids"][-1]}'
            records[identifier] = dict(id=identifier, experiment=owner, name=name, archived=False,
                                       protocol=protocol, scope=material["scope"], results=results,
                                       models=material["items"], variables=material["variables"],
                                       workflow=material.get("workflow"))
            dump(self.path, records)

    def mutate(self, request):
        with lock(self.jobs.root / ".evaluation-profiles.lock"):
            records = self._records()
            row = next((row for row in self.list(request["id"]) if row["id"] == request["collection"]), None)
            if not row:
                raise ValueError("对照集合不存在")
            action = request["action"]
            if action in ("archive", "restore"):
                row["archived"] = action == "archive"
            elif action == "rename":
                name = request["name"].strip()
                if not name or len(name) > 100:
                    raise ValueError("请输入对照集合名称")
                row["name"] = name
            else:
                raise ValueError("不支持的对照集合操作")
            records[row["id"]] = row
            dump(self.path, records)
            return row


def collection_detail(jobs, owner, identifier):
    from zonepick.workbench.model_library import paired_differences

    collection = next((row for row in Collections(jobs).list(owner) if row["id"] == identifier), None)
    if collection is None:
        raise ValueError("对照集合不存在")
    results, paired, samples = [], {}, []
    from zonepick.workbench.groups import Groups

    groups = Groups(jobs).records()
    snapshots = {source: available_snapshots(jobs, source)
                 for source in {result["source"] for result in collection["results"]}}
    for item, result in zip(collection["models"], collection["results"]):
        eid = result["evaluation_id"]
        revision = result["revision"]
        if not eid or revision is None:
            continue
        archive = EvaluationArchive(jobs.archive, result["source"])
        record = next((r for r in archive.revisions(eid) if r["revision"] == revision), None)
        if not record:
            continue
        name = record["identity"]["model"].get("name", "neural_baseline_v0")
        measurements = archive.describe(record)
        snapshot = next((row for row in snapshots[result["source"]]
                         if row["stage"] == record["identity"]["stage"]
                         and row["sha256"] == record["identity"]["weight_sha256"]), {})
        embedded = snapshot.get("training_calibration", item.get("training_calibration"))
        active = processing(record["identity"])
        gain_profile = active.get("postprocess") or active.get("output_processing", {}).get("profile")
        group = groups.get(item["model"].get("group_id"), {})
        label = (group.get("name") or item.get("group_name", ""))[:1]
        results.append(dict(result=result, model=item, semantic=semantic(active, embedded), group=label,
                            gain_profile=gain_profile,
                            summary=next(r for r in measurements["summary"] if r["algorithm"] == name),
                            zones=[r for r in measurements["zones"] if r["algorithm"] == name]))
        rows = archive.rows(record, name)
        samples.append((record, rows))
        if (label in {"A", "B", "C", "D"} and result["output_mode"] in ("frozen", "deployment")
                and record["identity"].get("output_processing", {}).get("profile")):
            profile = record["identity"]["output_processing"]["profile"]
            parity = digest([record["identity"][key] for key in CONTROLS] + [profile, item["step"]])
            paired.setdefault(parity, {}).setdefault(label, []).append((record, rows))
    contrasts = {}
    if len(paired) == 1:
        arms = next(iter(paired.values()))
        terms = {"B−A": {"A": -1, "B": 1}, "D−C": {"C": -1, "D": 1},
                 "C−A": {"A": -1, "C": 1}, "D−B": {"B": -1, "D": 1},
                 "(D−C)−(B−A)": {"A": 1, "B": -1, "C": -1, "D": 1}}
        for metric in ("si_sdr_db", "si_sdri_db", "rms_ratio", "rms_error", "polarity_reversed",
                       "output_snr_db", "empty_power", "stoi", "pesq_wb"):
            for term, weights in terms.items():
                if not all(len(arms.get(arm, [])) == 1 for arm in weights):
                    continue
                chosen = [arms[arm][0] for arm in weights]
                versions = {r.get("provenance", {}).get("metric_versions", {}).get(metric) for r, _ in chosen}
                if len(versions) != 1:
                    continue
                contrast_samples = [{(row["scene_id"], row["zone"]): row[metric] for row in rows
                                     if not row["failure"] and row.get(metric) is not None} for _, rows in chosen]
                contrasts.setdefault(metric, {})[term] = paired_differences(contrast_samples, weights.values())
    comparisons = {}
    if len(samples) > 1:
        baseline, first = samples[0]
        variable_mic = "mic_count" in collection.get("variables", [])
        required = [key for key in CONTROLS if not (variable_mic and key in ("mic_count", "channel_ids"))]
        for number, (record, rows) in enumerate(samples[1:], 1):
            if any(record["identity"][key] != baseline["identity"][key] for key in required):
                continue
            for metric in ("si_sdr_db", "si_sdri_db", "rms_ratio", "rms_error", "polarity_reversed",
                           "output_snr_db", "empty_power", "stoi", "pesq_wb"):
                versions = {r.get("provenance", {}).get("metric_versions", {}).get(metric)
                            for r in (baseline, record)}
                if len(versions) != 1:
                    continue
                values = [{(row["scene_id"], row["zone"]): row[metric] for row in group
                           if not row["failure"] and row.get(metric) is not None} for group in (first, rows)]
                comparisons.setdefault(metric, {})[f"{number + 1}−1"] = paired_differences(values, [-1, 1])
    return dict(collection=collection, results=results, contrasts=contrasts, comparisons=comparisons)


def restore_collection(jobs, owner, identifier):
    """Reconstruct editable object references and verify each against its archived identity."""
    detail = collection_detail(jobs, owner, identifier)
    collection = detail["collection"]
    if len(detail["results"]) != len(collection["models"]):
        raise ValueError("历史对照包含未完成的结果，请先复用评测范围")
    models = []
    registry = Variants(jobs)
    for row in detail["results"]:
        item, result = row["model"], row["result"]
        source = result["source"]
        prior = item["model"]
        model = dict(experiment=source, **{key: prior[key] for key in ("stage", "role", "sha256", "checkpoint")})
        mode = result["output_mode"]
        if prior.get("variant_id"):
            model["variant_id"] = prior["variant_id"]
        elif row["semantic"] != "complete":
            alternate = model | dict(output_mode=mode, calibration_id=prior.get("calibration_id")
                                     if mode in ("fixed", "frozen") else None)
            model["variant_id"] = registry.register(dict(id=source, model=alternate))["id"]
        models.append(model | dict(step=item["step"], series_id=item.get("series_id"),
                                   display=prior.get("display") or item.get("group_name")))
    workflow = collection.get("workflow") or ("mechanism" if any(m.get("variant_id") for m in models) else "regular")
    result = preview(jobs, collection["scope"] | dict(id=owner, workflow=workflow, models=models,
                                                     variables=collection.get("variables", list(VARIABLES))))
    if not result["can_submit"] or [item["evaluation_id"] for item in result["items"]] != [
            row["result"]["evaluation_id"] for row in detail["results"]]:
        raise ValueError("当前模型、协议或处理无法复现历史身份，请查阅原归档")
    return dict(models=models, scope=collection["scope"], workflow=workflow,
                variables=collection.get("variables", []))
