"""Immutable workbench references to alternate processing of a checkpoint."""
from zonepick.datasets.generate import digest, dump
from zonepick.workbench.jobs import local_child, lock, read

MODES = frozenset({"raw", "fixed", "frozen", "adaptive_m0"})
PROCESSING_KEYS = ("output_processing", "postprocess")


def processing(identity):
    return {key: identity[key] for key in PROCESSING_KEYS if key in identity}


def semantic(active, embedded):
    from zonepick.calibration import ALGORITHM

    native = {"output_processing": {"algorithm": ALGORITHM, "profile": embedded}} if embedded else {}
    if active == native:
        return "complete"
    if not embedded:
        return "append"
    return "replace" if active else "ablate"


def source_fields(source, model):
    return dict(experiment=source, **{key: model[key] for key in ("stage", "role", "checkpoint", "sha256")})


class Variants:
    def __init__(self, jobs):
        self.jobs = jobs
        self.root = jobs.root / ".inference-variants"

    def get(self, identifier, source, model):
        record = self.read(identifier)
        if record["source"] != source_fields(source, model):
            raise ValueError("方案与所选检查点不一致")
        return record

    def read(self, identifier):
        if not isinstance(identifier, str) or not identifier.startswith("V-"):
            raise ValueError("请选择已登记的推理方案")
        path = local_child(self.root, identifier + ".json")
        if not path.is_file():
            raise ValueError("推理方案不存在")
        record = read(path)
        if identifier != "V-" + digest({key: value for key, value in record.items() if key != "id"}):
            raise ValueError("推理方案内容已变化")
        return record

    def register(self, request):
        from zonepick.workbench.evaluations import build_plan

        source, model = request["id"], request["model"]
        if not isinstance(model, dict):
            raise ValueError("请选择来源模型")
        entry = self.jobs.research().get(source)
        if not entry or entry["status"] == "invalidated":
            raise ValueError("来源实验不可用")
        mode, calibration = model["output_mode"], model.get("calibration_id")
        if mode not in MODES:
            raise ValueError("请选择消融、附加或替换操作")
        if mode in ("fixed", "frozen") and not calibration:
            raise ValueError("请选择已登记的固定增益配置")
        if mode in ("raw", "adaptive_m0") and calibration is not None:
            raise ValueError("此操作不使用固定增益配置")
        source = source_fields(source, model)
        # Validate against a single scene without rendering or computing metrics.
        plan = build_plan(self.jobs, source["experiment"], source["stage"], source["role"],
                          "val", 0, 1, [], expected_sha256=source["sha256"],
                          expected_checkpoint=source["checkpoint"], output_mode=mode,
                          calibration_id=calibration)
        active, embedded = processing(plan["identity"]), plan["training_calibration"]
        if mode == "raw" and not embedded:
            raise ValueError("此模型没有可消融的内置增益")
        if embedded and any(value.get("profile", value) == embedded for value in active.values()):
            raise ValueError("此计算与完整模型等价，请直接选择完整模型")
        operation = "ablate" if mode == "raw" else "replace" if embedded else "append"
        record = dict(schema=1, source=source, step=plan["step"], architecture=plan["identity"]["model"],
                      group_id=plan["group_id"], original_module=embedded, operation=operation,
                      output_mode=mode, calibration_id=calibration, processing=active)
        identifier = "V-" + digest(record)
        with lock(self.jobs.root / ".inference-variants.lock"):
            self.root.mkdir(exist_ok=True)
            path = local_child(self.root, identifier + ".json")
            if not path.is_file():
                dump(path, record | {"id": identifier})
        return record | {"id": identifier}

    def list(self, source):
        if not self.root.is_dir():
            return []
        return [record for path in sorted(self.root.glob("V-*.json"))
                if not path.is_symlink() and (record := read(path))["source"]["experiment"] == source]


def options(jobs, source, model):
    """Resolve a workbench object into existing, cache-compatible processing options."""
    if model.get("output_mode") not in (None, "deployment") or model.get("calibrated") or model.get("calibration_id"):
        raise ValueError("请先在机制研究中登记独立推理方案")
    identifier = model.get("variant_id")
    if identifier:
        record = Variants(jobs).get(identifier, source, model)
        return dict(output_mode=record["output_mode"], calibration_id=record["calibration_id"])
    return dict(output_mode="deployment")
