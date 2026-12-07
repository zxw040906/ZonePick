"""Configure the existing EXP-0011 groups and data protocols without starting jobs."""
from pathlib import Path

from zonepick.calibration import profiles
from zonepick.evaluation.incremental import METRICS
from zonepick.training.config import TrainingConfig
from zonepick.workbench.evaluation_profiles import Protocols
from zonepick.workbench.groups import Groups
from zonepick.workbench.jobs import Jobs, lock

EXPERIMENT = "R-4ba6f8e2348e40c9baa5822345f8dd6f"
BASELINE = "5329dd81424cf0ab138451a556918c71dd7c43d27441fcdabf37c6b9a1cdd049"


def configure(jobs):
    groups = Groups(jobs)
    profile = next(row for row in profiles(jobs.project) if row["binding"]["weight_sha256"] == BASELINE)
    with lock(jobs.root / ".jobs.lock"):
        if not jobs.research().get(EXPERIMENT):
            raise ValueError("请使用已含原 EXP-0011 实验的本地运行目录")
        records = groups.records()
        rows = {row["name"][0]: row for row in records.values()
                if row["experiment_id"] == EXPERIMENT and not row["archived"]}
        if set(rows) != set("ABCD") or any(row["locked"] for row in rows.values()):
            raise ValueError("无法自动登记：四个原始实验组必须均存在且未锁定")
        for label, row in rows.items():
            config = dict(row["config"], warm_start=profile["checkpoint_id"], source_sha256=BASELINE,
                          l1_weight=5.0 if label in "BD" else 0.1,
                          training_calibration=profile if label in "CD" else None)
            TrainingConfig.parse(config)
            row["config"] = config
        groups.save(records)

    protocols = Protocols(jobs)
    _, info = jobs.dataset("small_v2")
    total = info["config"]["counts"]["val"]
    existing = {row["name"] for row in protocols.list(EXPERIMENT)}
    for name, start, limit in [
        ("第一轮 32 场景 · 1000 步", 0, 32), ("额外 128 场景验证 · 与实验 10 同范围", 32, 128),
        ("Small V2 完整验证集", 0, total),
    ]:
        if name not in existing:
            protocols.mutate(dict(id=EXPERIMENT, action="create", name=name, scope=dict(
                dataset="small_v2", split="val", start=start, limit=limit, mic=8,
                metrics=list(METRICS), training_budget=1000, model_rule="final",
                output_mode="frozen", baseline_checkpoint=profile["checkpoint_id"])))
    return groups.list(EXPERIMENT)


if __name__ == "__main__":
    root = Path.cwd()
    for group in configure(Jobs(root, root / "runs")):
        config = group["config"]
        print(group["name"], config["l1_weight"], config["source_sha256"],
              config["training_calibration"]["gains"] if config["training_calibration"] else "raw")
