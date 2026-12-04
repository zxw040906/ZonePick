"""后台试听与归档附件任务，结果和故障保存在本地运行目录。"""
from pathlib import Path
import os
import subprocess
import sys
from uuid import uuid4

from zonepick.datasets.generate import dump
from zonepick.training.progress import process_started
from zonepick.workbench.jobs import local_child, read


def start(workbench, kind, arguments):
    identifier = uuid4().hex
    path = local_child(workbench.runs / ".actions", identifier)
    path.mkdir(parents=True)
    dump(path / "request.json", dict(kind=kind, arguments=arguments, project=str(workbench.project),
         runs=str(workbench.runs), scenes=str(workbench.scenes), archive=str(workbench.archive),
         managed_runs=str(workbench.jobs.root)))
    env = os.environ | dict(PYTHONPATH=str(Path(__file__).resolve().parents[2]), CUDA_VISIBLE_DEVICES="",
                            OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
    with (path / "console.log").open("wb") as stream:
        worker = subprocess.Popen([sys.executable, "-m", "zonepick.workbench.actions", str(path)],
                                  stdout=stream, stderr=stream, stdin=subprocess.DEVNULL,
                                  env=env, cwd=workbench.project, start_new_session=True)
    dump(path / "process.json", dict(pid=worker.pid, started=process_started(worker.pid)))
    from threading import Thread
    Thread(target=worker.wait, daemon=True).start()
    return {"task": identifier}


def status(workbench, identifier):
    path = local_child(workbench.runs / ".actions", identifier)
    result = local_child(path, "result.json")
    if result.is_file():
        return read(result)
    process = read(local_child(path, "process.json"))
    live = process["started"] and process_started(process["pid"]) == process["started"]
    if live:
        return {"status": "running"}
    if result.is_file():
        return read(result)
    return {"status": "failed", "error": "后台任务进程退出，请重试"}



def recent(workbench, limit=20):
    root = workbench.runs / ".actions"
    if not root.is_dir() or root.is_symlink():
        return []
    paths = (path for path in root.iterdir() if path.is_dir() and not path.is_symlink())
    latest = sorted(paths, key=lambda path: path.stat().st_mtime, reverse=True)[:limit]
    tasks = []
    for path in latest:
        try:
            request = read(local_child(path, "request.json"))
            result = status(workbench, path.name)
        except (OSError, ValueError, KeyError):
            continue
        arguments = request["arguments"]
        kind = request["kind"]
        tasks.append(dict(id=path.name, kind=kind, status=result["status"], failure=result.get("error"),
                          experiment_id=arguments[0] if kind == "attachments" else
                          arguments.get("id") if kind == "evaluation-batch" else None,
                          scope=" · ".join(map(str, arguments[:6])) if kind == "scene" else None))
    return tasks


def evaluate_batch(workbench, request, path):
    from time import sleep
    from zonepick.workbench.evaluations import build_plan

    experiment = request["id"]
    models = request["models"]
    if not isinstance(models, list) or not 2 <= len(models) <= 8:
        raise ValueError("请选择 2 到 8 个检查点")
    keys = ("split", "start", "limit", "metrics", "force")
    scope = [request[key] for key in keys]
    selected = [(model["stage"], model["role"], model["sha256"], model.get("checkpoint")) for model in models]
    if len(set(selected)) != len(selected):
        raise ValueError("请移除重复检查点")
    plans = [build_plan(workbench.jobs, experiment, stage, role, *scope, digest, checkpoint)
             for stage, role, digest, checkpoint in selected]
    if len({plan["identity"]["weight_sha256"] for plan in plans}) != len(plans):
        raise ValueError("请移除同一权重的重复保存身份")
    condition_keys = ("dataset", "split_hash", "split", "scene_ids", "shard_sha256", "mic_count",
                      "channel_ids", "reference", "alignment", "protocol", "sample_rate", "classical_version")
    if any(any(plan["identity"][key] != plans[0]["identity"][key] for key in condition_keys)
           for plan in plans[1:]):
        raise ValueError("模型对应的数据、布局、参考或场景范围不可比")
    results = []
    for stage, role, digest, checkpoint in selected:
        job = workbench.jobs.evaluate_experiment(experiment, stage, role, *scope, digest, checkpoint)
        while job["status"] == "running":
            dump(path / "progress.json", dict(done=len(results), total=len(selected), run_id=job["run_id"]))
            sleep(1)
            job = workbench.jobs.get(job["run_id"])
        results.append(dict(run_id=job["run_id"], status=job["status"], failure=job.get("failure")))
    if any(item["status"] not in {"archived", "reused"} for item in results):
        dump(path / "batch-results.json", results)
        raise ValueError("对照评测有失败，详情见各模型的后台评测记录")
    return results

def run(path):
    from zonepick.web.workbench import Workbench

    request = read(local_child(path, "request.json"))
    wb = Workbench(Path(request["project"]), Path(request["runs"]), lambda: {},
                   archive=Path(request["archive"]), scenes=Path(request["scenes"]),
                   managed_runs=Path(request["managed_runs"]))
    args = request["arguments"]
    try:
        kind = request["kind"]
        if kind == "attachments":
            value = wb.results.add_attachments(*args)
        elif kind == "evaluation-batch":
            value = evaluate_batch(wb, args, path)
        elif kind == "save":
            value = wb.results.save(args["id"], **{k: v for k, v in args.items() if k != "id"})
        else:
            value = wb.scene(*args, render=True)
        dump(path / "result.json", {"status": "completed", "result": value})
    except Exception as error:
        dump(path / "result.json", {"status": "failed", "error": str(error)})
        raise


if __name__ == "__main__":
    run(Path(sys.argv[1]))
