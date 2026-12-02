"""迁移 EXP-0016 的已有阶段和封存评测，不执行模型推理。"""
from pathlib import Path
import subprocess

from zonepick.experiments import _bundle, read_archive
from zonepick.web.workbench import Workbench


EXPERIMENT = "EXP-0016"
STAGE2 = "2026-12-02_145848_SpatialNet-small_8MIC_pilot_v2_300steps_22536ecd"
EVALUATIONS = ("2026-12-02_145045_SpatialNet-small_8MIC_pilot_v2_12val_5534ebd0",
               "2026-12-02_150320_SpatialNet-small_8MIC_pilot_v2_12val_f694b4eb")


def main():
    root = Path(__file__).resolve().parents[1]
    wb = Workbench(root, root / "runs", lambda: {})
    # 旧评测代码重构时保留数值协议，独立核查训练推理、几何和传统算法的源码。
    subprocess.run(["git", "diff", "--quiet", "5922cb263e276228bb78e5906bc0b422ad2f6a4e", "--",
                    "src/zonepick/algorithms", "src/zonepick/training", "src/zonepick/simulation/car_geometry.py",
                    "src/zonepick/regions/car_zones.py", "src/zonepick/evaluation/__init__.py",
                    "configs/arrays", "configs/geometry"], cwd=root, check=True)
    for identifier in EVALUATIONS:
        _bundle(wb.jobs.directory(identifier) / "publication")
    stage = wb.jobs.get(STAGE2)
    if stage["status"] == "pending":
        assert wb.results.auto_append(STAGE2) == {"experiment_id": EXPERIMENT}
    for identifier in EVALUATIONS:
        wb.jobs.finish_legacy_evaluation(identifier, EXPERIMENT)
        job = wb.jobs.get(identifier)
        if job.get("experiment_id") != EXPERIMENT or not job.get("evaluation_id"):
            raise ValueError(job.get("archive_failure") or "历史评测迁移失败")
    detail = read_archive(wb.archive, EXPERIMENT)
    assert {100, 400} <= {row["metadata"]["training_steps"] for row in detail["runs"]}
    report = wb.evaluations(EXPERIMENT)
    for row in report["records"]:
        if row["revisions"][0]["run_id"] not in EVALUATIONS:
            continue
        print(row["evaluation_id"], row["identity"]["stage"], row["identity"]["weight_sha256"],
              row["identity"]["scene_ids"], row["revision"], flush=True)


if __name__ == "__main__":
    main()
