"""单物理 GPU 的持久化训练队列与进程生命周期资源预约。"""
from contextlib import ExitStack, contextmanager
import fcntl
import json
import subprocess
from pathlib import Path
from threading import Lock, Thread
import time

from zonepick.datasets.generate import dump
from zonepick.workbench import devices

MARGIN_MIB = 3072
CAPACITY = 2


class Waiting(ValueError):
    """资源暂不可用，任务可以留在队列。"""


def workload(plan):
    from zonepick.training.config import TrainingConfig

    cfg = plan["config"]
    return dict(
        architecture=TrainingConfig.parse(cfg).architecture(), amp=cfg["amp"], batch_size=cfg["batch_size"],
        dataset=cfg["dataset"], crop_seconds=cfg["crop_seconds"], loss=cfg["loss"],
        calibrated=bool(cfg["training_calibration"]), optimizer=cfg["optimizer"] or "adam",
        optimizer_parameters=cfg["optimizer_parameters"],
    )


def estimates(project):
    path = project / "configs/local/gpu-profiles.json"
    if not path.is_file():
        return []
    return [
        p for p in json.loads(path.read_text())
        if p.get("pid_attribution_verified") is True
        and p.get("dual_gain", 0) > 1 and p.get("dual_min_free_mib", 0) >= MARGIN_MIB
        and type(p.get("peak_mib")) is int and p["peak_mib"] > 0
    ]


def estimate(project, plan, gpu):
    matches = [p["peak_mib"] for p in estimates(project)
               if p["uuid"] == gpu["uuid"] and p["bus"] == gpu["bus"]
               and p["workload"] == workload(plan)]
    return max(matches, default=None)


def visible_pids(pid):
    """NVML 可能使用宿主 PID。只接受 /proc 可核实的 PID。"""
    try:
        for row in Path(f"/proc/{pid}/status").read_text().splitlines():
            if row.startswith("NSpid:"):
                return {int(value) for value in row.split()[1:]} | {pid}
    except FileNotFoundError:
        pass
    return set()


@contextmanager
def reserve(project, plan, concurrency, directory):
    from zonepick.workbench.jobs import LockBusy, gpu_training, live, lock, read, untracked_gpu_training

    physical = plan["physical_gpu"]
    gpu = devices.select(project, plan["config"]["device"])
    if (gpu["uuid"], gpu["bus"]) != (physical["uuid"], physical["bus"]):
        raise ValueError("训练计划的物理设备映射已变化")
    amount = estimate(project, plan, gpu) if concurrency == 2 else None
    if not amount:
        try:
            with gpu_training(project, plan["config"]["device"]) as (gpu, fds):
                if gpu["uuid"] != physical["uuid"] or gpu["bus"] != physical["bus"]:
                    raise ValueError("训练计划的物理设备映射已变化")
                if devices.compute_pids(gpu):
                    raise Waiting("所选 GPU 存在计算进程")
                if gpu["free"] < MARGIN_MIB:
                    raise Waiting("所选 GPU 的可用显存低于安全余量")
                yield fds
        except LockBusy as error:
            raise Waiting(str(error)) from error
        return

    root = project / "checkpoints"
    with lock(root / ".gpu-admission.lock"), ExitStack() as held:
        try:
            project_fd = held.enter_context(lock(root / ".gpu-training.lock", blocking=False, shared=True))
            device_fd = held.enter_context(lock(devices.lock_path(project, gpu), blocking=False, shared=True))
        except LockBusy as error:
            raise Waiting(str(error)) from error
        active = []
        slot = None
        for i in range(CAPACITY):
            metadata = root / f".gpu-slot-{i}.json"
            try:
                fd = held.enter_context(lock(root / f".gpu-slot-{i}.lock", blocking=False))
            except LockBusy:
                if not metadata.is_file():
                    raise Waiting("等待已预约任务登记")
                active.append(read(metadata))
            else:
                if slot is None:
                    slot = fd, metadata
        if slot is None:
            raise Waiting("本项目 GPU 并行任务已满")
        if any(item["uuid"] != gpu["uuid"] for item in active):
            raise Waiting("本项目正在使用另一张物理 GPU")
        if untracked_gpu_training(project, {Path(item["directory"]) for item in active}):
            raise Waiting("存在旧版启动的 GPU 训练")
        owners = []
        for item in active:
            path = Path(item["directory"])
            job = read(path / "job.json")
            if not live(job, path):
                raise Waiting("等待已预约任务确认进程身份")
            owners.append(visible_pids(job["pid"]))
        # Recheck after acquiring the admission lock and use reserved upper bounds
        # for tasks that have not reached their peak yet.
        current = devices.select(project, plan["config"]["device"])
        if (current["uuid"], current["bus"]) != (gpu["uuid"], gpu["bus"]):
            raise ValueError("训练计划的物理设备映射已变化")
        usage = devices.compute_memory(current)
        known = set().union(*owners)
        if usage.keys() - known or (not active and not current["available"]):
            raise Waiting("所选 GPU 存在外部或无法核实身份的计算负载")
        reserved = sum(item["mib"] for item in active)
        if any(not ids.intersection(usage) for ids in owners):
            raise Waiting("等待逐一核实已预约任务的 GPU 进程身份")
        owned_mib = sum(usage.values())
        if current["used"] > owned_mib + (64 if active else 10):
            raise Waiting("所选 GPU 存在未计入预约的显存负载")
        if current["free"] - max(0, reserved - owned_mib) < amount + MARGIN_MIB:
            raise Waiting("所选 GPU 的可预约显存不足")
        slot_fd, metadata = slot
        dump(metadata, dict(uuid=current["uuid"], mib=amount, directory=str(directory)))
        yield project_fd, device_fd, slot_fd


class Queue:
    def __init__(self, jobs):
        self.jobs = jobs
        self.config = jobs.root / ".gpu-queue.json"
        self.guard = Lock()
        self.thread = None

    def concurrency(self):
        from zonepick.workbench.jobs import read

        return read(self.config).get("concurrency", 1) if self.config.is_file() else 1

    def status(self):
        return dict(concurrency=self.concurrency(), dual_available=bool(estimates(self.jobs.project)),
                    armed=bool(self.thread and self.thread.is_alive()), margin_mib=MARGIN_MIB,
                    gpus=devices.inventory(self.jobs.project))

    def set_concurrency(self, count):
        from zonepick.workbench.jobs import lock

        if type(count) is not int or count not in (1, 2):
            raise ValueError("并行任务数须为 1 或 2")
        if count == 2 and not estimates(self.jobs.project):
            raise ValueError("此主机尚无通过显存与吞吐量验收的双任务配置")
        with lock(self.jobs.root / ".jobs.lock"):
            dump(self.config, dict(concurrency=count))
        return self.status()

    def arm(self):
        with self.guard:
            if not self.thread or not self.thread.is_alive():
                self.thread = Thread(target=self.dispatch, name="zonepick-gpu-queue", daemon=True)
                self.thread.start()

    def edit(self, run_id, action):
        from zonepick.workbench.jobs import lock, read

        directory = self.jobs.directory(run_id)
        path = directory / "job.json"
        with lock(self.jobs.root / ".jobs.lock"):
            job = read(path)
            transitions = {"pause": ("queued", "paused"), "start": ("paused", "queued"),
                           "cancel": (("queued", "paused"), "cancelled")}
            if action not in transitions:
                raise ValueError("不支持的队列操作")
            source, target = transitions[action]
            if isinstance(source, str):
                source = (source,)
            if job["kind"] != "train" or job["status"] not in source:
                raise ValueError("当前任务状态不支持该操作")
            job["status"] = target
            job.pop("waiting_reason", None)
            dump(path, job)
        if target == "queued":
            self.arm()
        return self.jobs.get(run_id)

    def dispatch(self):
        while True:
            try:
                self.dispatch_once()
            except (OSError, ValueError):
                # Keep persisted requests through transient filesystem errors.
                pass
            time.sleep(3)

    def dispatch_once(self):
        from zonepick.workbench.jobs import lock, read

        with lock(self.jobs.root / ".jobs.lock"):
            queued = sorted((j for j in self.jobs.list() if j["status"] == "queued"),
                            key=lambda job: job["queued_at"])
            for entry in queued:
                directory = self.jobs.directory(entry["run_id"])
                path = directory / "job.json"
                job = read(path)
                try:
                    self.jobs.launch_queued(directory, job, self.concurrency())
                except (Waiting, subprocess.SubprocessError) as error:
                    if job.get("waiting_reason") != str(error):
                        dump(path, job | {"waiting_reason": str(error)})
                    break
                except (KeyError, OSError, ValueError, RuntimeError) as error:
                    dump(path, job | {"status": "failed", "failure": str(error)})
