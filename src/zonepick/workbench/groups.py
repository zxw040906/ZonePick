"""正式实验组及其不可变运行条件。"""
from dataclasses import asdict
from uuid import uuid4

from zonepick.datasets.generate import dump
from zonepick.training.config import TrainingConfig
from zonepick.workbench.jobs import lock, read

# 续训允许调整本阶段预算和设备，科研条件从原组继承。
CONDITIONS = ("dataset", "model_name", "mic_count", "seed", "l1_weight", "batch_size",
              "crop_seconds", "lr", "lr_decay", "amp", "validation_samples", "width",
              "loss", "training_calibration", "optimizer", "optimizer_parameters", "scheduler", "gradient_clip", "spatial_parameters")


class Groups:
    def __init__(self, jobs):
        self.jobs = jobs
        self.path = jobs.root / ".experimental-groups.json"

    def records(self):
        return read(self.path)["groups"] if self.path.is_file() else {}

    def list(self, experiment):
        return [dict(id=key, **row) for key, row in self.records().items()
                if row["experiment_id"] == experiment]

    def mutate(self, data):
        with lock(self.jobs.root / ".jobs.lock"):
            experiment = data["experiment_id"]
            owner = self.jobs.research().get(experiment)
            if owner is None or owner["status"] == "invalidated":
                raise ValueError("所属科研实验不可用")
            records = self.records()
            action = data["action"]
            identifier = data.get("id")
            previous = records.get(identifier)
            if action != "create" and (not previous or previous["experiment_id"] != experiment):
                raise ValueError("实验组不存在")
            if action == "archive":
                records[identifier]["archived"] = True
            elif action in {"create", "copy", "edit"}:
                name = data.get("name", "").strip()
                if not name or len(name) > 80:
                    raise ValueError("请输入不超过 80 字的实验组名称")
                role = data.get("role", "variant")
                if role not in {"baseline", "variant", "control"}:
                    raise ValueError("实验组角色不可用")
                row = dict(previous or {}, experiment_id=experiment, name=name, role=role,
                           note=data.get("note", ""))
                config = data.get("config")
                if config is not None:
                    config = asdict(TrainingConfig.parse(config))
                    if config["resume"]:
                        raise ValueError("实验组配置不能指定续训阶段")
                    if action == "edit" and previous.get("locked") and config != asdict(TrainingConfig.parse(previous["config"])):
                        raise ValueError("已运行的实验组配置已锁定，请复制为新组")
                    row["config"] = config
                if not row.get("config"):
                    raise ValueError("实验组需要训练配置")
                if action != "edit":
                    identifier = "G-" + uuid4().hex
                    row.update(locked=False, archived=False)
                records[identifier] = row
            else:
                raise ValueError("不支持的实验组操作")
            self.save(records)
            return dict(id=identifier, **records[identifier])

    def save(self, records):
        dump(self.path, dict(version=1, groups=records))

    def validate_start(self, records, identifier, experiment, config):
        row = records.get(identifier)
        if not row or row["experiment_id"] != experiment or row["archived"]:
            raise ValueError("实验组不可用")
        saved = asdict(TrainingConfig.parse(row["config"]))
        keys = CONDITIONS if config["resume"] else (*CONDITIONS, "warm_start", "source_sha256")
        labels = {"lr": "学习率", "lr_decay": "学习率衰减", "l1_weight": "L1 权重",
                  "validation_samples": "固定验证场景数", "amp": "混合精度", "warm_start": "预训练来源",
                  "source_sha256": "预训练 SHA-256"}
        saved = asdict(TrainingConfig.parse(row["config"]))
        differences = [f"{labels.get(key, key)}：实验组 {saved[key]}，当前训练配置 {config[key]}"
                       for key in keys if saved[key] != config[key]]
        if differences:
            raise ValueError("训练参数与实验组科研条件不一致。 " + "；".join(differences))
        if config["resume"]:
            parent = config["resume"].partition(".")[0]
            parent = parent.removeprefix("archived-")
            if not any(job["run_id"] == parent and job.get("group_id") == identifier
                       for job in self.jobs.list()):
                raise ValueError("只能续训同一实验组的检查点")
        return row


def results_for(workbench, owner):
    from zonepick.experiments.evaluations import EvaluationArchive
    from zonepick.workbench.evaluations import available_snapshots

    jobs = workbench.jobs
    groups = {group["id"]: dict(training=None, checkpoints=[], evaluation=None) for group in Groups(jobs).list(owner)}
    for job in jobs.list():
        group = groups.get(job.get("group_id"))
        if group is not None and job.get("experiment_id") == owner and job["kind"] == "train" and not job.get("invalidation"):
            if group["training"] is None:
                group["training"] = dict(id=job["run_id"], status=job["status"])
    try:
        archive = EvaluationArchive(jobs.archive, owner)
    except FileNotFoundError:
        return groups
    by_weight = {}
    for check in sorted(available_snapshots(jobs, owner), key=lambda row: (row["step"], row["stage"]), reverse=True):
        group = groups.get(check["group_id"])
        if group is None:
            continue
        by_weight[(check["stage"], check["sha256"])] = check
        if check["exists"] and check["role"] in ("best", "latest") and len(group["checkpoints"]) < 2:
            group["checkpoints"].append({key: check[key] for key in ("stage", "checkpoint", "role", "step")})
    states = workbench.evaluation_metadata(owner)
    seen = sorted(archive.all_latest(), key=lambda row: row["run_id"], reverse=True)
    for record in seen:
        if states.get(record["evaluation_id"], {}).get("state", "active") != "active":
            continue
        identity = record["identity"]
        check = by_weight.get((identity["stage"], identity["weight_sha256"]))
        group = groups.get(check["group_id"]) if check else None
        if group is None or group["evaluation"] is not None:
            continue
        model = identity["model"].get("name", "neural_baseline_v0")
        scores = next((row for row in archive.describe(record)["summary"] if row["algorithm"] == model), {})
        group["evaluation"] = dict(id=record["evaluation_id"], revision=record["revision"], stage=check["stage"],
            checkpoint=check["checkpoint"], scenes=len(identity["scene_ids"]), split=identity["split"],
            si_sdri_db=scores.get("si_sdri_db"))
    return groups
