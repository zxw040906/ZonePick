"""后台试听与归档附件任务，结果和故障保存在本地运行目录。"""
from pathlib import Path
from datetime import datetime, timezone
from functools import lru_cache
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
        progress = path / "progress.json"
        return {"status": "running", **(read(progress) if progress.is_file() else {})}
    if result.is_file():
        return read(result)
    return {"status": "failed", "error": "后台任务进程退出，请重试"}



@lru_cache(maxsize=1024)
def _finished_summary(path, stamp):
    payload = read(path)
    result = payload.get("result")
    return dict(status=payload["status"], error=payload.get("error"),
                experiment_id=result.get("experiment_id") if isinstance(result, dict) else None,
                local_run=result.get("id") if isinstance(result, dict) and str(result.get("id","")).startswith("L-") else None)


def recent(workbench, limit=20):
    root = workbench.runs / ".actions"
    if not root.is_dir() or root.is_symlink():
        return []
    paths = (path for path in root.iterdir() if path.is_dir() and not path.is_symlink())
    latest = sorted(paths, key=lambda path: path.stat().st_mtime, reverse=True)
    tasks = []
    for path in latest:
        try:
            request_path = local_child(path, "request.json")
            finished = local_child(path, "result.json")
            if limit is not None and len(tasks) >= limit and finished.is_file():
                continue
            request = read(request_path)
            if finished.is_file():
                stat = finished.stat()
                result = _finished_summary(finished, (stat.st_ino, stat.st_mtime_ns, stat.st_size))
            else:
                result = status(workbench, path.name)
            created = datetime.fromtimestamp(request_path.stat().st_mtime, timezone.utc).isoformat()
        except (OSError, ValueError, KeyError):
            continue
        arguments = request["arguments"]
        kind = request["kind"]
        if kind == "research-workflow":
            continue  # The persisted workflow records have their own task status.
        record = dict(id=path.name, kind=kind, status=result["status"], failure=result.get("error"), date=created,
                      experiment_id=arguments[0] if kind == "attachments" else
                      arguments.get("id") if kind == "evaluation-batch" else None,
                      scope=" · ".join(map(str, arguments[:6])) if kind == "scene" else None)
        if kind == "scene-lab":
            spec = arguments["plan"]["spec"]
            record.update(scope=spec["name"], experiment_id=spec["experiment"] or None, local_run=result.get("local_run"))
        if result["status"] == "running":
            record["progress"] = {key: result[key] for key in ("done", "total", "run_id", "scene") if key in result}
        if kind == "save":
            record["source_run"] = arguments["id"]
            if result["status"] == "completed":
                record["experiment_id"] = result.get("experiment_id")
        if limit is None or len(tasks) < limit or record["status"] == "running":
            tasks.append(record)
    return tasks


def log(workbench, identifier):
    path = local_child(local_child(workbench.runs / ".actions", identifier), "console.log")
    if not path.is_file():
        return {"text": "此后台任务尚无终端日志。"}
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 32_768))
        return {"text": stream.read().decode(errors="replace")}


def evaluate_batch(workbench, request, path):
    from time import sleep
    from zonepick.workbench.evaluation_profiles import Collections, Protocols, preview

    resolved = preview(workbench.jobs, request)
    if not resolved["can_submit"]:
        raise ValueError("评测方案不可比或包含不可用对象，请查看实际计划")
    expected = request.get("preview_digest")
    if expected and resolved["preview_digest"] != expected:
        raise ValueError("评测条件已变化，请重新预览")
    Protocols(workbench.jobs).saved(request["id"], resolved["profile_id"])
    results = []
    for item in resolved["items"]:
        if (path / "cancel-pending").exists():
            break
        model = item["model"]
        job = workbench.jobs.evaluate_experiment(
            item["source"], model["stage"], model["role"], **resolved["scope"], force=resolved["force"],
            expected_sha256=model.get("sha256"), expected_checkpoint=model.get("checkpoint"),
            expected_evaluation_id=item["evaluation_id"], **item["execution_options"])
        while job["status"] == "running":
            dump(path / "progress.json", dict(done=len(results), total=len(resolved["items"]), run_id=job["run_id"]))
            sleep(1)
            job = workbench.jobs.get(job["run_id"])
        revision = (job.get("result") or {}).get("revision") or item["revision"]
        if revision is None and job["status"] in ("archived", "reused"):
            from zonepick.experiments.evaluations import EvaluationArchive

            finished = EvaluationArchive(workbench.archive, item["source"]).latest(item["evaluation_id"])
            revision = finished["revision"] if finished else None
        results.append(dict(run_id=job["run_id"], status=job["status"], failure=job.get("failure"),
                            source=item["source"], evaluation_id=job.get("evaluation_id", item["evaluation_id"]),
                            revision=revision, output_mode=item["output_mode"]))
        dump(path / "batch-results.json", results)
        Collections(workbench.jobs).add(path.name, resolved, results)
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
        elif kind == "calibration-fit":
            from zonepick.workbench.calibrations import fit

            value = fit(wb.jobs, args, path)
        elif kind == "save":
            value = wb.results.save(args["id"], **{k: v for k, v in args.items() if k != "id"})
        elif kind == "scene-lab":
            from zonepick.workbench.scene_lab import SceneLab

            value = SceneLab(wb, args["roots"]).execute(args["plan"], lambda done,total:
                dump(path / "progress.json", dict(done=done, total=total)))
        elif kind == "research-workflow":
            from zonepick.workbench.workflows import Workflows

            value = Workflows(wb).drive(args["id"], args["token"])
        else:
            value = wb.scene(*args, render=True)
        dump(path / "result.json", {"status": "completed", "result": value})
    except Exception as error:
        dump(path / "result.json", {"status": "failed", "error": str(error)})
        raise


def cancel_pending(workbench, identifier):
    path = local_child(workbench.runs / ".actions", identifier)
    if read(path / "request.json")["kind"] != "evaluation-batch":
        raise ValueError("该任务无可取消的评测子项")
    (path / "cancel-pending").touch()
    return {"pending_cancelled": True}


if __name__ == "__main__":
    run(Path(sys.argv[1]))
