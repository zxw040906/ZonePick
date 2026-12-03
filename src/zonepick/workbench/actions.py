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
