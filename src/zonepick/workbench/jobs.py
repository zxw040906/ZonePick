"""持久化工作台任务及其单卡执行约束。"""
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime
import fcntl
import hashlib
from functools import lru_cache
import json
from csv import Error as CSVError
import math
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

from zonepick.training.config import MODELS, TIMEZONE, TrainingConfig, run_name, step_budget
from zonepick.training.progress import process_started
from zonepick.training.publication import COMPLETION
from zonepick.datasets.generate import dump
from zonepick.workbench import devices

SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
BUILTINS = {
    name: dict(dataset=dataset, model_name="spatialnet_small", device="cuda:0", amp=True,
               batch_size=2, steps=steps, crop_seconds=4, workers=4, lr_decay=0.99,
               validation_interval=100, validation_samples=count, time_budget=budget, validate_initial=True)
    for name, dataset, steps, count, budget in (
        ("GPU Smoke", "pilot_v2", 8, 8, 180),
        ("Pilot", "pilot_v2", 100, 100, 300),
        ("Small", "small_v2", 1000, 128, 6200),
    )
}


@lru_cache(maxsize=64)
def model_parameters(specification):
    import torch
    from zonepick.training.model import build_model

    with torch.device("meta"):
        model = build_model(**json.loads(specification))
    return sum(value.numel() for value in model.parameters())


def read(path):
    return json.loads(path.read_text())


def local_child(root, identifier):
    if not isinstance(identifier, str) or not SAFE_ID.fullmatch(identifier):
        raise ValueError("无效的本地资源标识")
    path = root / identifier
    if path.resolve() != path.absolute():
        raise ValueError("本地任务路径不可使用符号链接")
    return path


class LockBusy(ValueError):
    pass


@contextmanager
def lock(path, *, blocking=True, shared=False):
    if path.parent.resolve() != path.parent.absolute():
        raise ValueError("任务锁目录不可使用符号链接")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError as error:
            raise LockBusy("已有 ZonePick 单卡任务在运行") from error
        yield fd
    finally:
        os.close(fd)


def untracked_gpu_training(project, reservations=()):
    # Compatibility with workers launched before the project lock was introduced.
    for path in (project / "runs").glob("*/progress.json"):
        if path.parent in reservations:
            continue
        data = read(path)
        if (data.get("status") == "running" and str(data.get("device")).startswith("cuda")
                and data.get("pid") and data.get("process_started")
                and process_started(data["pid"]) == data["process_started"]):
            return True
    return False


@contextmanager
def gpu_training(project, device):
    gpu = devices.select(project, device)
    with lock(project / "checkpoints" / ".gpu-training.lock", blocking=False) as project_fd:
        if untracked_gpu_training(project):
            raise LockBusy("已有 ZonePick GPU 训练")
        with lock(devices.lock_path(project, gpu), blocking=False) as device_fd:
            current = devices.select(project, device, require_idle=True)
            if (current["uuid"], current["bus"]) != (gpu["uuid"], gpu["bus"]):
                raise ValueError("物理设备映射在启动前变化")
            yield current, (project_fd, device_fd)


def live(job, directory):
    pid = job.get("pid")
    if type(pid) is not int or pid <= 1:
        return False
    try:
        proc = Path("/proc") / str(pid)
        args = (proc / "cmdline").read_bytes().split(b"\0")
        return (job["process_started"] is not None and job["process_started"] == process_started(pid)
                and (proc / "cwd").resolve() == Path(job["project"])
                and args[1:5] == [b"-m", b"zonepick.workbench.jobs",
                                   os.fsencode(directory), os.fsencode(job["nonce"])])
    except (OSError, KeyError):
        return False


class Jobs:
    def __init__(self, project, runs, *, scenes=None, archive=None):
        self.project = Path(project).resolve()
        self.root = Path(runs).absolute()
        self.scenes = Path(scenes or self.project / "data/scenes").absolute()
        self.archive = Path(archive or self.project / "experiments").absolute()
        from zonepick.workbench.gpu_queue import Queue

        self.queue = Queue(self)

    def directory(self, run_id):
        return local_child(self.root, run_id)

    def invalidation(self, run_id):
        try:
            job = read(local_child(self.directory(run_id), "job.json"))
        except FileNotFoundError:
            return None
        return job.get("invalidation")

    def ensure_checkpoint_active(self, identifier):
        run_id = identifier.partition(".")[0]
        original = run_id.removeprefix("archived-")
        if self.invalidation(run_id) or (original != run_id and self.invalidation(original)):
            raise ValueError("检查点所属运行已失效，请先恢复运行")

    def get(self, run_id):
        directory = self.directory(run_id)
        job = read(local_child(directory, "job.json"))
        view = dict(job)
        view.pop("nonce", None)
        view.pop("project", None)
        view.pop("archive", None)
        view.pop("scenes", None)
        progress = directory / "progress.json"
        if progress.is_file():
            view["progress"] = read(progress)
        if job["status"] == "running" and not live(job, directory):
            if "pid" in job or time.time() - job["started_at"] > 30:
                completed = local_child(directory, COMPLETION)
                progress = view.get("progress", {})
                if job.get("evaluation") and progress.get("status") in ("completed", "reused"):
                    view.update(status="archived", result={key: progress[key] for key in ("evaluation_id", "revision")})
                elif job["kind"] == "train" and completed.is_file():
                    view.update(status="publication_failed", result=read(completed)["result"],
                                publication_failure="训练完成后进程退出，请重试发布")
                else:
                    phase = view.get("progress", {}).get("phase")
                    status = "archive_failed" if phase == "archiving" else "failed"
                    view.update(status=status, failure="任务进程异常退出，已保留已写入的进度及日志")
        if job["kind"] == "train":
            status = view["status"]
            view["training_status"] = (
                "completed" if status in ("pending", "archived", "publication_failed") else status)
            if view["training_status"] == "completed":
                view["publication_status"] = "failed" if status == "publication_failed" else "published"
                view["archive_status"] = (
                    "archived" if status == "archived" else "failed" if view.get("archive_failure") else "pending")
        if "result" in view:
            view["result"] = {k: v for k, v in view["result"].items() if k != "summary"}
        return view

    def list(self):
        if not self.root.is_dir():
            return []
        jobs = []
        for path in sorted(self.root.iterdir(), reverse=True):
            if not path.is_symlink() and (path / "job.json").is_file():
                try:
                    jobs.append(self.get(path.name))
                except (OSError, ValueError, KeyError):
                    continue
        return jobs

    def log(self, run_id):
        directory = self.directory(run_id)
        path = local_child(directory, "console.log")
        if not path.is_file():
            return dict(text="独立 CLI 运行的终端输出由调用者保存。")
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - 32_768))
            return dict(text=stream.read().decode(errors="replace"))

    def dataset(self, name):
        directory = local_child(self.scenes, name)
        info = read(local_child(directory, "dataset_info.json"))
        cfg = info["config"]
        if cfg["dataset_version"] != name or not all(
            cfg["counts"].get(split, 0) > 0 and (directory / split).is_dir() for split in ("train", "val")
        ):
            raise ValueError("数据集缺少训练或验证分片")
        return directory, info

    def checkpoint(self, identifier):
        run_id, _, name = identifier.partition(".")
        # 可读运行名中的数据版本不含点，检查点文件名保留 .pt。
        path = local_child(local_child(self.project / "checkpoints", run_id), name)
        if path.suffix != ".pt" or not path.is_file():
            raise ValueError("检查点不可用")
        return path

    def preview(self, payload):
        fields = dict(payload)
        experiment = fields.pop("experiment_id", None)
        group_id = fields.pop("group_id", None)
        plan = self.resolve(fields)
        if experiment:
            owner = self.research().get(experiment)
            if owner is None or owner["status"] == "invalidated":
                raise ValueError("所属科研实验不可用")
            plan["experiment_id"] = experiment
        if group_id:
            from zonepick.workbench.groups import Groups

            groups = Groups(self)
            row = groups.validate_start(groups.records(), group_id, experiment, plan["config"])
            plan["group_id"] = group_id
            plan["group_name"] = row["name"]
        if experiment or group_id:
            command = plan["config"] | ({"experiment_id": experiment} if experiment else {})
            if group_id:
                command["group_id"] = group_id
            plan["command"] = ("PYTHONPATH=src python -m zonepick train-config /dev/stdin <<'ZONEPICK_CONFIG'\n"
                               + json.dumps(command, ensure_ascii=False, indent=2) + "\nZONEPICK_CONFIG")
        config = TrainingConfig.parse(plan["config"])
        plan["parameters"] = model_parameters(json.dumps(config.architecture(), sort_keys=True))
        plan["architecture"] = config.architecture()
        from zonepick.simulation.car_geometry import load_car_geometry

        layout = load_car_geometry().layout(config.mic_count)
        plan["array"] = dict(id=layout.array_id, channel_ids=list(layout.channel_ids),
                             reference=layout.channel_ids[layout.reference_channel])
        matches = [row for row in self.list() if row.get("kind") == "train" and not row.get("invalidation")
                   and row.get("group_id") == group_id
                   and row.get("config") == plan["config"]]
        if any(row["status"] in ("running", "queued", "paused") for row in matches):
            raise ValueError("此配置已有运行或排队中的训练")
        related = (row for row in matches if row.get("experiment_id") == experiment)
        plan["related_runs"] = [dict(run_id=row["run_id"], status=row["status"]) for row in list(related)[:3]]
        return plan

    def resolve(self, payload, *, check_resume=True):
        config = TrainingConfig.parse(payload)
        directory, info = self.dataset(config.dataset)
        cfg = info["config"]
        gpu = devices.select(self.project, config.device) if config.device != "cpu" else None
        if config.crop_seconds is not None and not 0 < round(config.crop_seconds * cfg["sample_rate"]) <= cfg["samples"]:
            raise ValueError("片段长度超出场景长度")
        if config.model_name == "spatialnet_small" and config.crop_seconds is None and cfg["samples"] < 64000:
            raise ValueError("请填写适合该数据集的片段长度")
        resume_path, resumed = None, 0
        per_epoch = math.ceil(cfg["counts"]["train"] / config.batch_size)
        epoch, consumed = 0, 0
        source_id = config.resume or config.warm_start
        source_sha = None
        if source_id:
            self.ensure_checkpoint_active(source_id)
            source_path = self.checkpoint(source_id)
            source_sha = config.source_sha256
            if check_resume:
                from zonepick.training.train import read_checkpoint

                source_sha = source_sha or hashlib.sha256(source_path.read_bytes()).hexdigest()
                state = read_checkpoint(source_path, source_sha)
                spec = state["model_config"]
                if spec != config.architecture():
                    raise ValueError("检查点与模型结构不兼容")
        if config.training_calibration and check_resume:
            from zonepick.calibration import profiles, training_gains

            training_gains(config.training_calibration, config.architecture(), cfg,
                           source_sha if config.warm_start else None)
            if config.warm_start and config.training_calibration not in list(profiles(self.project, self.root)):
                raise ValueError("请选择已登记并绑定预训练来源的固定增益")
        if config.resume:
            resume_path = source_path
            if check_resume:
                old = state["compatibility"]
                spec = state["model_config"]
                crop = (config.crop_seconds if config.crop_seconds is not None else
                        4 if config.model_name == "spatialnet_small" else None)
                compatibility = dict(dataset_version=cfg["dataset_version"], split_hash=cfg["split_hash"],
                                     batch_size=config.batch_size, seed=config.seed, amp=config.amp, lr=config.lr)
                if crop is not None:
                    compatibility["crop_samples"] = round(crop * 16000)
                default_optimizer = "adam" if config.model_name == "spatialnet_small" else "adamw"
                if (spec.get("name", "neural_baseline_v0") != config.model_name
                        or spec["mic_count"] != config.mic_count
                        or any(old.get(key) != value for key, value in compatibility.items())
                        or old.get("crop_samples") != compatibility.get("crop_samples")
                        or old.get("loss") != (config.loss if config.loss is not None else
                                              "zone_si_sdr" if config.model_name == "spatialnet_small" else "l1")
                        or (config.loss is None and config.model_name == "spatialnet_small"
                            and old.get("l1_weight", 0.1) != config.l1_weight)
                        or old.get("optimizer", default_optimizer) != (config.optimizer or default_optimizer)
                        or old.get("optimizer_parameters") != config.optimizer_parameters
                        or old.get("gradient_clip", 5.0) != config.gradient_clip
                        or state.get("training_calibration") != config.training_calibration):
                    raise ValueError("续训须保持数据划分、模型、阵列和关键训练参数一致")
                gamma = 1.0 if config.scheduler == "constant" else (config.lr_decay or (0.99 if config.model_name == "spatialnet_small" else 0.995))
                if not math.isclose(state["scheduler"]["gamma"], gamma):
                    raise ValueError("续训须保持原学习率衰减系数")
                from zonepick.training.dataset import FourZoneDataset

                validation = FourZoneDataset(directory, "val", config.mic_count, seed=config.seed)
                count = min(len(validation), config.validation_samples or 4 * config.batch_size)
                indices = validation.validation_indices(count) if config.validation_samples is not None else list(range(count))
                if state.get("validation_indices", indices) != indices:
                    raise ValueError("续训须保持原固定验证场景集合")
                resumed, epoch, consumed = state["step"], state["epoch"], state["consumed"]
        steps = step_budget(config.steps, config.epochs, per_epoch, config.batch_size,
                            epoch=epoch, consumed=consumed)
        scene_count = cfg["counts"]["train"]
        def samples_after(updates):
            epochs, remainder = divmod(updates, per_epoch)
            return epochs * scene_count + min(scene_count, remainder * config.batch_size)
        previous_updates = consumed // config.batch_size
        samples = samples_after(previous_updates + steps) - samples_after(previous_updates)
        cli_config = asdict(config) | dict(
            dataset=str(directory), resume=str(resume_path) if resume_path else None,
            warm_start=str(source_path) if config.warm_start else None, source_sha256=source_sha,
        )
        env = ["CUDA_DEVICE_ORDER=PCI_BUS_ID", f"CUDA_VISIBLE_DEVICES={gpu['uuid'] if gpu else ''}", "PYTHONPATH=src"]
        resolved = dict(cli_config, device="cuda:0") if gpu else cli_config
        # 管理式等效命令接受同一 JSON，仍执行设备核对和任务互斥。
        command = ("PYTHONPATH=src python -m zonepick train-config /dev/stdin <<'ZONEPICK_CONFIG'\n"
                   + json.dumps(asdict(config), ensure_ascii=False, indent=2) + "\nZONEPICK_CONFIG")
        plan = dict(config=asdict(config), resolved=resolved, physical_gpu=gpu, command=command,
                    direct_command=shlex.join([*env, "python", "-m", "zonepick", *TrainingConfig(**cli_config).argv()]),
                    samples=samples, train_scenes=scene_count, dataset_bytes=info.get("quality", {}).get("bytes"),
                    steps_per_epoch=per_epoch, planned_steps=steps, initial_step=resumed,
                    budget_seconds=config.time_budget, timezone=TIMEZONE,
                    resume_sha256=source_sha if config.resume and check_resume else None,
                    pretrained_source=dict(id=source_id, sha256=source_sha, step=state["step"])
                    if config.warm_start and check_resume else None)
        if check_resume:
            from zonepick.workbench.training_checks import training_checks

            plan["checks"] = training_checks(self, directory, info, plan)
        return plan

    def _historical_resumes(self, existing):
        from zonepick.experiments import read_archive
        if not (self.archive / "INDEX.csv").is_file():
            return []
        resumes = []
        for entry in read_archive(self.archive):
            if entry["visibility"] == "development" or entry["status"] == "invalidated" or not entry["evaluation_protocol"].startswith("neural-training"):
                continue
            for run in read_archive(self.archive, entry["experiment_id"])["runs"]:
                meta = run["metadata"]
                stats = run.get("statistics.json") or {}
                identifier = stats.get("latest_checkpoint_id") or (meta.get("checkpoint") or {}).get("id")
                if not identifier or identifier in existing or self.invalidation(meta["run_id"]):
                    continue
                try:
                    self.checkpoint(identifier)
                    root = self.archive / entry["result_path"] / "repetitions" / meta["run_id"]
                    recorded = read(local_child(root, "config.json"))
                    before = recorded["train"]
                    if not {"batch_size", "seed", "amp", "lr"} <= before.keys():
                        continue
                    _, info = self.dataset(meta["dataset_version"])
                    resume_options = dict(dataset=meta["dataset_version"], resume=identifier,
                        model_name=meta["model"]["name"], mic_count=meta["mic_counts"][0],
                        device="cuda:0" if before["amp"] else "cpu", amp=before["amp"],
                        batch_size=before["batch_size"], lr=before["lr"], seed=before["seed"],
                        lr_decay=recorded.get("scheduler_gamma"), workers=recorded.get("workers", 0),
                        spatial_parameters={key:value for key,value in recorded.get("architecture", {}).items()
                                            if key not in ("name", "mic_count", "width")} or None,
                        width=meta["model"].get("width", 16), l1_weight=before.get("l1_weight", 0.1),
                        training_calibration=before.get("training_calibration"),
                        loss=before["loss"] if isinstance(before.get("loss"), list) else None,
                        optimizer=before.get("optimizer"), optimizer_parameters=before.get("optimizer_parameters"),
                        gradient_clip=before.get("gradient_clip", 5.0),
                        crop_seconds=before["crop_samples"]/16000 if before.get("crop_samples") else None,
                        validation_interval=recorded.get("validation_interval"),
                        validation_samples=len(recorded["validation_indices"]) if recorded.get("validation_indices")
                        else None)
                    config = TrainingConfig.parse(resume_options)
                    if before.get("split_hash") != info["config"]["split_hash"]:
                        continue
                except (ValueError, OSError, KeyError):
                    continue
                resumes.append(dict(id=identifier, config=asdict(config)))
                existing.add(identifier)
        return resumes

    def record_cli_training(self, config, result):
        """让独立 CLI 的本地标准数据集运行也能进入待处理列表。"""
        dataset = Path(config.dataset).resolve()
        if dataset.parent != self.scenes or not (result.get("run") or result.get("publication_failure")):
            return
        directory = (Path(result["run"]).resolve().parent if result.get("run")
                     else self.directory(result["run_id"]))
        if directory.parent != self.root or not directory.is_dir():
            return
        data = asdict(config)
        data["dataset"] = dataset.name
        if config.resume:
            resume = Path(config.resume).resolve()
            data["resume"] = (f"{resume.parent.name}.{resume.name}"
                              if resume.parent.parent == self.project / "checkpoints" else None)
        job_file = local_child(directory, "job.json")
        with lock(self.root / ".jobs.lock"):
            if not job_file.exists():
                dump(job_file, dict(kind="train", config=data, run_id=directory.name,
                     status="publication_failed" if result.get("publication_failure") else "pending",
                     started_at=time.time() - result["elapsed_s"], date=datetime.now(ZoneInfo(TIMEZONE)).isoformat(),
                     publication_failure=result.get("publication_failure"), result=result))
        if result.get("run"):
            self.finish_stage(directory.name)

    def _results(self):
        from zonepick.web.workbench import Workbench

        return Workbench(self.project, self.root, lambda: {}, archive=self.archive, scenes=self.scenes).results

    def retry_publication(self, run_id):
        from zonepick.training.publication import publish

        directory = self.directory(run_id)
        path = local_child(directory, "job.json")
        with lock(self.root / ".jobs.lock"):
            view = self.get(run_id)
            if view["status"] == "archived":
                return view
            if view["kind"] != "train" or view["status"] not in ("publication_failed", "pending"):
                raise ValueError("只有已完成训练的运行可以重试发布")
            job = read(path)
            result = dict(view.get("result") or {})
            result.pop("publication_failure", None)
            job.pop("publication_failure", None)
            if view["status"] == "publication_failed":
                try:
                    from zonepick.evaluation.incremental import file_sha

                    completion = read(local_child(directory, COMPLETION))
                    for check in completion["statistics"]["checkpoint_snapshots"]:
                        if file_sha(self.checkpoint(check["id"])) != check["sha256"]:
                            raise ValueError("训练检查点与完成记录的校验值不一致")
                    result["run"] = str(publish(directory))
                except (OSError, ValueError, KeyError, CSVError) as error:
                    dump(path, dict(job, status="publication_failed", result=result,
                                    publication_failure=str(error)))
                    raise
            dump(path, dict(job, status="pending", result=result))
        self.finish_stage(run_id)
        return self.get(run_id)

    def finish_stage(self, run_id):
        try:
            self._results().auto_append(run_id)
        except (OSError, ValueError, KeyError) as error:
            path = self.directory(run_id) / "job.json"
            with lock(self.root / ".jobs.lock"):
                job = read(path)
                if job["status"] == "pending":
                    dump(path, dict(job, archive_failure=str(error)))

    def finish_legacy_evaluation(self, run_id, experiment):
        from zonepick.workbench.evaluations import import_legacy

        with lock(self.root / ".jobs.lock"):
            path = self.directory(run_id) / "job.json"
            job = read(path)
            if job["status"] != "pending":
                return
            try:
                record = import_legacy(self, experiment, run_id)
            except (OSError, ValueError, KeyError) as error:
                dump(path, dict(job, archive_failure=str(error)))
                return
            dump(path, dict(job, status="archived", experiment_id=experiment,
                            evaluation_id=record["evaluation_id"]))

    def settings(self):
        path = self.root / ".training-presets.json"
        user = read(path) if path.is_file() else {}
        datasets = []
        if self.scenes.is_dir():
            for path in sorted(self.scenes.iterdir()):
                try:
                    _, info = self.dataset(path.name)
                except (ValueError, OSError, KeyError):
                    continue
                datasets.append(dict(id=path.name, counts=info["config"]["counts"]))
        resumes = []
        for job in self.list():
            if (job["kind"] == "train" and not job.get("invalidation")
                    and job["status"] in ("pending", "archived", "failed", "publication_failed")):
                identifier = f'{job["run_id"]}.latest.pt'
                try:
                    self.checkpoint(identifier)
                except ValueError:
                    continue
                resumes.append(dict(id=identifier, config=job["config"]))
        resumes.extend(self._historical_resumes({item["id"] for item in resumes}))
        from zonepick.training.components import LOSSES, OPTIMIZERS, OPTIMIZER_PARAMETERS, SCHEDULERS, SPATIAL_PARAMETERS
        from zonepick.workbench.calibrations import catalog

        return dict(calibrations=catalog(self), components=dict(losses=LOSSES, optimizers=OPTIMIZERS, schedulers=SCHEDULERS, spatial=SPATIAL_PARAMETERS, optimizer_parameters=OPTIMIZER_PARAMETERS),
                    models=MODELS, datasets=datasets, presets=BUILTINS | user, resumes=resumes, gpus=devices.inventory(self.project))

    def preset(self, name, payload):
        if not isinstance(name, str) or not name.strip() or len(name) > 48 or name in BUILTINS:
            raise ValueError("请输入独立的预设名称")
        config = self.resolve(payload, check_resume=False)["config"]
        config.update(resume=None, warm_start=None, source_sha256=None, training_calibration=None)
        path = self.root / ".training-presets.json"
        with lock(self.root / ".jobs.lock"):
            saved = read(path) if path.is_file() else {}
            saved[name.strip()] = config
            dump(path, saved)
        return self.settings()

    def research(self):
        from zonepick.workbench.research import Research

        return Research(self)

    def _submitted(self, key, kind):
        if not key:
            return None
        matches = [row for row in self.list() if row.get("submission_key") == key]
        if len(matches) > 1 or (matches and matches[0]["kind"] != kind):
            raise ValueError("子任务关联重复，请核对既有运行")
        return next(iter(matches), None)

    def start(self, payload, *, enqueue=False, submission_key=None, expected_group_config=None, expected_dataset=None):
        with lock(self.root / ".jobs.lock"):
            if existing := self._submitted(submission_key, "train"):
                return existing
            fields = dict(payload)
            identifier = fields.pop("experiment_id", None)
            group_id = fields.pop("group_id", None)
            plan = self.resolve(fields)
            if identifier:
                owner = self.research().get(identifier)
                if owner is None or owner["status"] == "invalidated":
                    raise ValueError("所属科研实验不可用")
                plan["experiment_id"] = identifier
            config = plan["config"]
            if expected_dataset is not None:
                if self.dataset_binding(config["dataset"]) != expected_dataset:
                    raise ValueError("训练数据划分或参考协议已变化")
                plan["expected_dataset"] = expected_dataset
            if any(job["kind"] == "train" and job["status"] in ("running", "queued", "paused")
                   and job.get("group_id") == group_id and job["config"] == config
                   for job in self.list()):
                raise ValueError("此配置已有运行中的训练")
            if group_id:
                from zonepick.workbench.groups import Groups

                groups = Groups(self)
                records = groups.records()
                row = groups.validate_start(records, group_id, identifier, config)
                if expected_group_config is not None:
                    if expected_group_config != asdict(TrainingConfig.parse(row["config"])):
                        raise ValueError("实验组已修改，请核对或保存新流程")
                    plan["expected_group_config"] = expected_group_config
                plan["group_id"] = group_id
                plan["group_name"] = row["name"]
            if submission_key:
                plan["submission_key"] = submission_key
            gpu = plan["physical_gpu"]
            if gpu and enqueue:
                directory, job = self._new_job("train", plan)
                job.update(status="queued", queued_at=time.time(), started_at=None)
                dump(directory / "job.json", job)
                self.queue.arm()
                return self.get(directory.name)
            if gpu:
                with gpu_training(self.project, config["device"]) as (current, fds):
                    if (current["uuid"], current["bus"]) != (gpu["uuid"], gpu["bus"]):
                        raise ValueError("物理设备映射在启动前变化")
                    job = self._spawn("train", plan, fds)
            else:
                job = self._spawn("train", plan)
            if group_id:
                row["locked"] = True
                groups.save(records)
            return job

    def launch_queued(self, directory, job, concurrency):
        from zonepick.workbench.gpu_queue import reserve

        config = job["config"]
        experiment = job.get("experiment_id")
        group = job.get("group_id")
        with reserve(self.project, job, concurrency, directory) as fds:
            if experiment:
                owner = self.research().get(experiment)
                if not owner or owner["status"] == "invalidated":
                    raise ValueError("所属科研实验不可用")
            if group:
                from zonepick.workbench.groups import Groups

                groups = Groups(self)
                records = groups.records()
                row = groups.validate_start(records, group, experiment, config)
                if job.get("expected_group_config") is not None and job["expected_group_config"] != asdict(TrainingConfig.parse(row["config"])):
                    raise ValueError("排队期间实验组配置已变化")
            plan = self.resolve(config)
            if job.get("expected_dataset") is not None and self.dataset_binding(config["dataset"]) != job["expected_dataset"]:
                raise ValueError("排队期间训练数据划分或参考协议已变化")
            if plan["physical_gpu"]["uuid"] != job["physical_gpu"]["uuid"]:
                raise ValueError("训练计划的物理设备映射已变化")
            job.update(resolved=plan["resolved"], status="running", started_at=time.time(),
                       date=datetime.now(ZoneInfo(TIMEZONE)).isoformat())
            job.pop("waiting_reason", None)
            if group and not row["locked"]:
                row["locked"] = True
                groups.save(records)
                try:
                    self._launch(directory, job, fds)
                except OSError:
                    row["locked"] = False
                    groups.save(records)
                    raise
            else:
                self._launch(directory, job, fds)

    def dataset_binding(self, name):
        _, info = self.dataset(name)
        return {key: info["config"].get(key) for key in ("split_hash", "evaluation_protocol")}

    def evaluate(self, run_id, limit, perceptual=False):
        if type(limit) is not int or not 1 <= limit <= 1000 or type(perceptual) is not bool:
            raise ValueError("验证场景数须在 1–1000 内")
        source = self.get(run_id)
        if source.get("experiment_id") and source["kind"] == "train" and source["status"] == "archived":
            return self.evaluate_experiment(source["experiment_id"], run_id, "best", "val", 0, limit,
                                            ["stoi", "pesq_wb"] if perceptual else [])
        with lock(self.root / ".jobs.lock"):
            source = self.get(run_id)
            if source["kind"] != "train" or source["status"] not in ("pending", "archived", "publication_failed"):
                raise ValueError("训练结束后可启动验证评测")
            config = source["config"]
            check = (source.get("result") or {}).get("best_checkpoint_id")
            if not check:
                raise ValueError("当前运行没有最佳检查点")
            self.ensure_checkpoint_active(check)
            path = self.checkpoint(check)
            dataset, _ = self.dataset(config["dataset"])
            return self._spawn("evaluate", dict(config=config, resolved=dict(dataset=str(dataset),
                checkpoint=str(path), limit=limit, perceptual=perceptual), source_run=run_id))

    def evaluate_classical(self, identifier, dataset, mic, limit):
        if type(mic) is not int or mic not in (2, 3, 4, 6, 8) or type(limit) is not int or not 1 <= limit <= 1000:
            raise ValueError("无效的阵列或场景数")
        with lock(self.root / ".jobs.lock"):
            owner = self.research().get(identifier)
            if owner is None or owner["status"] == "invalidated":
                raise ValueError("所属科研实验不可用")
            directory, info = self.dataset(dataset)
            if limit > info["config"]["counts"]["val"]:
                raise ValueError("请求场景数超过验证集可用数量")
            return self._spawn("evaluate", dict(experiment_id=identifier, classical=True,
                config=dict(dataset=dataset, model_name="identity", mic_count=mic),
                resolved=dict(dataset=str(directory), limit=limit)))

    def evaluate_experiment(self, experiment, stage, role, split, start, limit, metrics, force=False, expected_sha256=None, expected_checkpoint=None, *, calibrated=False, output_mode=None, calibration_id=None, expected_evaluation_id=None, submission_key=None):
        from zonepick.experiments.evaluations import EvaluationArchive, evaluation_id
        from zonepick.workbench.evaluations import build_plan

        owner = self.research().get(experiment, include_deleted=True)
        if owner and (owner.get("deleted_at") or owner["status"] == "invalidated"):
            raise ValueError("所属实验处于回收站或已失效")
        plan = build_plan(self, experiment, stage, role, split, start, limit, metrics, force,
                          expected_sha256, expected_checkpoint, calibrated=calibrated,
                          output_mode=output_mode, calibration_id=calibration_id)
        identity = plan["identity"]
        identifier = evaluation_id(identity)
        if expected_evaluation_id is not None and identifier != expected_evaluation_id:
            raise ValueError("实际方案与已核验的评测计划不一致")
        with lock(self.root / ".jobs.lock"):
            self.ensure_checkpoint_active(plan["checkpoint_id"])
            if submitted := self._submitted(submission_key, "evaluate"):
                if submitted.get("evaluation_id") != identifier:
                    raise ValueError("已提交评测与当前核验身份不一致")
                return submitted
            existing = next((job for job in self.list() if job.get("evaluation_id") == identifier
                             and job["status"] == "running"), None)
            if existing:
                return existing
            submission = dict(
                config=dict(dataset=identity["dataset"], model_name=identity["model"].get("name", "neural_baseline_v0"),
                            mic_count=identity["mic_count"]), resolved=dict(limit=len(identity["scene_ids"])),
                source_run=stage, experiment_id=experiment, evaluation_id=identifier, evaluation=plan)
            if submission_key:
                submission["submission_key"] = submission_key
            if not force:
                archive = EvaluationArchive(self.archive, experiment)
                prior = archive.latest(identifier)
                if prior and all(set(metrics) <= set(part["metrics"]) for part in prior["parts"].values()):
                    from zonepick.workbench.evaluation_progress import EvaluationProgress

                    archive.describe(prior)
                    directory, job = self._new_job("evaluate", submission)
                    progress = EvaluationProgress(directory, plan, job["started_at"])
                    progress.plan(prior["parts"], {}, set())
                    progress.finish(record=prior, reused=True)
                    result = dict(evaluation_id=identifier, revision=prior["revision"])
                    dump(directory / "job.json", dict(job, status="archived", result=result))
                    return dict(self.get(job["run_id"]), status="reused")
            return self._spawn("evaluate", submission)

    def _new_job(self, kind, plan):
        from uuid import uuid4
        cfg = plan["config"]
        budget = (f'{plan["planned_steps"]}steps' if kind == "train" else
                  f'{plan["resolved"]["limit"]}{plan.get("evaluation", {}).get("identity", {}).get("split", "val")}')
        directory = self.directory(run_name(cfg["model_name"], cfg["mic_count"], cfg["dataset"], budget))
        directory.mkdir()
        job = dict(plan, kind=kind, project=str(self.project), archive=str(self.archive), scenes=str(self.scenes),
                   run_id=directory.name, nonce=uuid4().hex,
                   status="running", started_at=time.time(), date=datetime.now(ZoneInfo(TIMEZONE)).isoformat())
        return directory, job

    def _spawn(self, kind, plan, gpu_fds=()):
        directory, job = self._new_job(kind, plan)
        return self._launch(directory, job, gpu_fds)

    def _launch(self, directory, job, gpu_fds):
        dump(directory / "job.json", job)
        env = os.environ.copy()
        for name in ("WORLD_SIZE", "LOCAL_RANK", "RANK", "MASTER_ADDR", "MASTER_PORT"):
            env.pop(name, None)
        env.update(PYTHONPATH=str(Path(__file__).resolve().parents[2]), CUDA_DEVICE_ORDER="PCI_BUS_ID",
                   CUDA_VISIBLE_DEVICES=job["physical_gpu"]["uuid"] if gpu_fds else "",
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        try:
            with (directory / "console.log").open("wb") as stream:
                process = subprocess.Popen([sys.executable, "-m", __name__.replace("__main__", "zonepick.workbench.jobs"),
                                            str(directory), job["nonce"]], cwd=self.project, env=env,
                                           stdin=subprocess.DEVNULL, stdout=stream, stderr=stream, start_new_session=True,
                                           pass_fds=gpu_fds)
            # 仅回收退出状态。任务生命周期由磁盘记录和实际进程身份决定。
            from threading import Thread
            Thread(target=process.wait, daemon=True).start()
        except OSError as error:
            dump(directory / "job.json", dict(job, status="failed", failure=str(error)))
            raise
        return self.get(directory.name)

    def stop(self, run_id):
        directory = self.directory(run_id)
        job = read(local_child(directory, "job.json"))
        if job["kind"] != "train" or job["status"] != "running" or not live(job, directory):
            raise ValueError("没有已核实的可停止训练进程")
        # 文件请求由已核实的工作进程自行接收，避免 PID 回收竞争。
        dump(local_child(directory, "stop.json"), {"nonce": job["nonce"]})
        return dict(run_id=run_id, stopping=True)


def worker(directory, nonce):
    path = local_child(directory, "job.json")
    job = read(path)
    if job["nonce"] != nonce or Path.cwd() != Path(job["project"]):
        raise ValueError("任务启动身份不匹配")
    stopped = False

    def stop_early(_signum, _frame):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGTERM, stop_early)
    job.update(pid=os.getpid(), process_started=process_started(os.getpid()))
    dump(path, job)
    def poll_stop():
        marker = directory / "stop.json"
        return stopped or (marker.is_file() and read(marker).get("nonce") == nonce)

    manager = Jobs(job["project"], directory.parent, archive=job.get("archive"), scenes=job.get("scenes"))
    progress = None
    try:
        resolved = job["resolved"]
        if job["kind"] == "train":
            from zonepick.training.train import train
            config = TrainingConfig.parse(resolved)
            if config.device == "cuda:0" and not poll_stop():
                devices.verify_mapping(job["physical_gpu"])
            result = train(config.dataset, **config.kwargs(), managed_run=directory, poll_stop=poll_stop,
                           group_id=job.get("group_id"))
        elif job.get("evaluation"):
            from zonepick.workbench.evaluations import perform
            from zonepick.workbench.evaluation_progress import EvaluationProgress

            progress = EvaluationProgress(directory, job["evaluation"], job["started_at"])
            record = perform(manager, job["evaluation"], job["run_id"], progress=progress)
            result = dict(evaluation_id=record["evaluation_id"], revision=record["revision"])
        else:
            from zonepick.evaluation.benchmark import evaluate
            result = evaluate(**resolved, split="val", mic_counts=(job["config"]["mic_count"],),
                              workers=2, publication_run=directory)
        status = "archived" if job.get("evaluation") else "pending"
        if job["kind"] == "train" and result.get("stop_reason") and result["start_step"] == result["end_step"]:
            status = "cancelled"
            result["train_steps"] = 0
        elif result.get("publication_failure"):
            status = "publication_failed"
            job["publication_failure"] = result["publication_failure"]
        job.update(status=status, result=result)
    except Exception as error:
        job.update(status="failed", failure=str(error))
        if progress:
            progress.finish(error=error)
            job["status"] = progress.data["status"]
        raise
    finally:
        dump(path, job)
    if job["kind"] == "train":
        if job["status"] == "pending":
            manager.finish_stage(job["run_id"])
    elif job.get("classical"):
        manager.finish_stage(job["run_id"])
    elif not job.get("evaluation"):
        source = manager.get(job["source_run"])
        if source.get("experiment_id") and source["status"] == "archived":
            manager.finish_legacy_evaluation(job["run_id"], source["experiment_id"])


if __name__ == "__main__":
    worker(Path(sys.argv[1]), sys.argv[2])
