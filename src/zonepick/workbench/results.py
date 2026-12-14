"""待处理结果的独立存储、正式导出和显式清理。"""
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
import time

from zonepick.datasets.generate import digest, dump
from zonepick.experiments import CATEGORIES, export_run, read_archive, seal_run
from zonepick.training.publication import COMPLETION
from zonepick.workbench.jobs import LockBusy, local_child, lock, read

CACHE_FILE = re.compile(r"[0-9a-f]{64}\.npy")
OPTIONAL = {"best", "latest", "figures", "audio", "log", "full_metrics"}


def files(directory):
    """清点实际普通文件，忽略符号链接及其它类型文件。"""
    if directory.is_symlink():
        return
    for base, directories, names in os.walk(directory, followlinks=False):
        directories[:] = [name for name in directories if not (Path(base) / name).is_symlink()]
        for name in names:
            path = Path(base) / name
            try:
                info = path.lstat()
            except FileNotFoundError:
                continue
            if stat.S_ISREG(info.st_mode):
                yield path, info


def size(directory):
    seen = set()
    total = 0
    for _, info in files(directory):
        key = info.st_dev, info.st_ino
        if key not in seen:
            seen.add(key)
            total += info.st_blocks * 512
    return total


def cache_lock(runs):
    return lock(runs / ".preview-cache.lock")


class Results:
    def __init__(self, workbench):
        self.wb = workbench
        self.jobs = workbench.jobs

    def checkpoint_dir(self, run_id):
        return local_child(self.wb.project / "checkpoints", run_id)

    def model_pins(self):
        path = self.jobs.root / ".model-pins.json"
        return read(path) if path.is_file() else {}

    def pin_model(self, data):
        from zonepick.workbench.model_library import checked_sha

        identifier, sha, pinned = data["id"], data["sha256"], data["pinned"]
        if type(pinned) is not bool:
            raise ValueError("无效的固定状态")
        with lock(self.jobs.root / ".jobs.lock"):
            pins = self.model_pins()
            if pinned:
                rows = self.wb.checkpoints(library=True)
                if not any(row["id"] == identifier and row["sha256"] == sha for row in rows):
                    raise ValueError("检查点身份不匹配")
                if checked_sha(self.jobs.checkpoint(identifier)) != sha:
                    raise ValueError("检查点 SHA-256 不匹配")
                pins[identifier] = sha
            elif pins.get(identifier) == sha:
                del pins[identifier]
            dump(self.jobs.root / ".model-pins.json", pins)
        return dict(pinned=identifier in pins)

    def reference_details(self):
        refs = {}

        def add(identifier, source):
            if identifier:
                refs.setdefault(identifier, set()).add(source)

        from zonepick.calibration import profiles

        for profile in profiles(self.jobs.project, self.jobs.root):
            add(profile["checkpoint_id"], profile["algorithm"])

        for identifier in self.model_pins():
            add(identifier, "用户固定")

        def publication(meta, stats, source):
            add((meta.get("checkpoint") or {}).get("id"), source)
            add((stats.get("pretrained_source") or {}).get("id"), source)
            for key in ("resume_checkpoint_id", "best_checkpoint_id", "latest_checkpoint_id"):
                add(stats.get(key), source)
            for check in stats.get("checkpoint_snapshots", []):
                add(check["id"], source)

        if (self.wb.archive / "INDEX.csv").is_file():
            for entry in read_archive(self.wb.archive):
                for run in read_archive(self.wb.archive, entry["experiment_id"])["runs"]:
                    meta = run["metadata"]
                    publication(meta, run.get("statistics.json") or {},
                                f'{entry["experiment_id"]}/{meta["run_id"]}')
                from zonepick.experiments.evaluations import EvaluationArchive
                archive = EvaluationArchive(self.wb.archive, entry["experiment_id"])
                for evaluation in archive.all_latest():
                    evaluation_id = evaluation["evaluation_id"]
                    for revision in archive.revisions(evaluation_id):
                        add(revision["checkpoint_id"], f'{entry["experiment_id"]}/{evaluation_id}')
        for experiment, record in self.jobs.research().state()["records"].items():
            for run in record.get("linked_runs", []):
                for role in ("best", "latest"):
                    add(f"{run}.{role}.pt", experiment)
        from zonepick.workbench.groups import Groups

        for group_id, group in Groups(self.jobs).records().items():
            add(group["config"].get("warm_start"), group_id)
        for job in self.jobs.list():
            if job["status"] != "discarded":
                add(job["config"].get("warm_start"), job["run_id"])
                add(job["config"].get("resume"), job["run_id"])
                if job.get("evaluation"):
                    add(job["evaluation"]["checkpoint_id"], job["run_id"])
                elif job.get("source_run"):
                    add(job["source_run"] + ".best.pt", job["run_id"])
        # 旧 CLI 运行也可能保存权重引用。只读直接运行目录下的正式导出包。
        for path in self.jobs.root.glob("*/publication/metadata.json"):
            if path.resolve() != path.absolute():
                continue
            stats = path.with_name("statistics.json")
            publication(read(path), read(stats) if stats.is_file() and not stats.is_symlink() else {},
                        path.parents[1].name)
        return refs

    def series_stage(self, run_id):
        from zonepick.workbench.series import training_series

        for series in training_series(self.jobs, history=False, include_invalidated=True):
            for index, stage in enumerate(series["stages"]):
                if stage["run_id"] == run_id:
                    parent = series["stages"][index - 1] if stage["continuous"] else None
                    return {"id": series["id"], "stage": stage["number"],
                            "parent_experiment": parent["experiment_id"] if parent else None,
                            "parent_run": parent["run_id"] if parent else None,
                            "visibility": series["visibility"]}
        return None

    def snapshot(self, publication, role):
        meta = read(local_child(publication, "metadata.json"))
        stats = read(local_child(publication, "statistics.json"))
        check = meta.get("checkpoint") if role == "best" else {
            "id": stats.get("latest_checkpoint_id"), "sha256": stats.get("latest_checkpoint_sha256")}
        if not check or not check["id"] or not check["sha256"]:
            raise ValueError("没有对应检查点")
        from zonepick.evaluation.incremental import file_sha

        path = self.jobs.checkpoint(check["id"])
        if file_sha(path) != check["sha256"]:
            raise ValueError("权重内容与原始运行不一致")
        return check, path

    def preview(self, run_id, options):
        if not isinstance(options, list) or any(option not in OPTIONAL for option in options):
            raise ValueError("无效的保存选项")
        directory = self.jobs.directory(run_id)
        job = self.jobs.get(run_id)
        if job["status"] not in ("pending", "archived") or not (directory / "publication").is_dir():
            raise ValueError("此运行没有可归档的完整结果")
        publication = directory / "publication"
        core = sum(info.st_size for path, info in files(publication) if path.name != "per_scene_metrics.csv")
        available = {}
        paths = [("log", directory / "console.log")]
        if job["kind"] == "train":
            for role in ("best", "latest"):
                try:
                    _, path = self.snapshot(publication, role)
                except (ValueError, OSError, KeyError):
                    continue
                paths.append((role, path))
        for opt, path in paths:
            if path.is_file() and not path.is_symlink():
                available[opt] = path.stat().st_size
        if "best" in available:
            _, dataset = self.jobs.dataset(job["config"]["dataset"])
            available["audio"] = 9 * (dataset["config"]["samples"] * 2 + 44)
        for candidate in (publication / "per_scene_metrics.csv", directory / "per_scene_metrics.csv"):
            if candidate.is_file() and not candidate.is_symlink():
                available["full_metrics"] = candidate.stat().st_size
                break
        available["figures"] = None
        missing = set(options) - available.keys()
        if missing:
            raise ValueError("本次运行不包含所选附件")
        retained = dict(core=core, **{name: available[name] for name in options})
        if job["kind"] == "evaluate":
            metadata = read(publication / "metadata.json")
            if metadata.get("checkpoint"):
                retained["evaluation_checkpoint"] = self.jobs.checkpoint(metadata["checkpoint"]["id"]).stat().st_size
        return dict(parts=retained, total_known_bytes=sum(value or 0 for value in retained.values()),
                    available=available, series=self.series_stage(run_id) if job["kind"] == "train" else None)

    def save(self, run_id, *, title, purpose="", note="", category, options, scene="val-000000",
             join_series=False, visibility=None):
        if visibility not in (None, "research", "development"):
            raise ValueError("无效的档案范围")
        if type(join_series) is not bool:
            raise ValueError("无效的训练系列选择")
        if category not in CATEGORIES or (self.wb.archive / category).resolve() != (self.wb.archive / category).absolute():
            raise ValueError("无效的正式实验分类")
        if not isinstance(scene, str) or not re.fullmatch(r"val-[0-9]{6,}", scene):
            raise ValueError("试听场景须为验证集场景 ID")
        if not all(isinstance(value, str) and len(value) <= 4000 for value in (title, purpose, note)):
            raise ValueError("无效的实验说明")
        if not title.strip() or len(title.strip()) > 100 or "\n" in title.strip():
            raise ValueError("请填写单行实验标题（最多 100 字）")
        directory = self.jobs.directory(run_id)
        with lock(self.jobs.root / ".jobs.lock"):
            job = read(directory / "job.json")
            if job["status"] == "archived":
                return dict(experiment_id=job["experiment_id"])
            if job["kind"] == "evaluate" and job.get("source_run") and job["status"] == "pending":
                owner = self.jobs.get(job["source_run"]).get("experiment_id")
                if owner:
                    from zonepick.workbench.evaluations import import_legacy
                    record = import_legacy(self.jobs, owner, run_id)
                    dump(directory / "job.json", dict(job, status="archived", experiment_id=owner,
                         evaluation_id=record["evaluation_id"]))
                    return dict(experiment_id=owner)
            preview = self.preview(run_id, options)
            cfg = job["config"]
            dataset_slug = re.sub(r"[^a-z0-9]+", "-", cfg["dataset"].lower()).strip("-")[:40]
            model_slug = cfg["model_name"].replace("_", "-")
            slug = f'{job["date"][:10]}-{model_slug}-{cfg["mic_count"]}mic-{dataset_slug}-{run_id[-8:]}'
            series = preview["series"]
            experiment_id = job.get("experiment_id")
            owner = self.jobs.research().get(experiment_id, include_deleted=True) if experiment_id else None
            managed = bool(owner and owner["managed"])
            if owner and owner["status"] == "invalidated":
                raise ValueError("所属科研实验已失效")
            if experiment_id:
                try:
                    existing = read_archive(self.wb.archive, experiment_id)["experiment"]
                except FileNotFoundError:
                    if not managed:
                        raise
                    category, slug, visibility = "neural", "research", "research"
                else:
                    category, slug, visibility = (existing[key] for key in ("category", "name", "visibility"))
            if join_series and not experiment_id:
                if not series or not series["parent_experiment"]:
                    raise ValueError("请先归档连续训练的上一阶段")
                experiment_id = series["parent_experiment"]
                existing = read_archive(self.wb.archive, experiment_id)
                if existing["experiment"]["status"] == "invalidated":
                    raise ValueError("上一阶段的正式实验已失效")
                category, slug, visibility = (existing["experiment"][key] for key in ("category", "name", "visibility"))
            stable = f"archived-{run_id}"
            artifacts = local_child(self.wb.project / "checkpoints", stable)
            attachments = local_child(self.jobs.root, f"artifacts-{run_id}")
            with tempfile.TemporaryDirectory(prefix=".publish-", dir=directory) as tmp:
                staged = Path(tmp) / "publication"
                staged.mkdir()
                original = directory / "publication"
                for path, _ in files(original):
                    if (path.parent == original and path.name != "publication.json"
                            and (path.name != "per_scene_metrics.csv" or "full_metrics" in options)):
                        shutil.copyfile(path, staged / path.name)
                meta = read(staged / "metadata.json")
                stats = read(staged / "statistics.json")
                if series:
                    stats.update(training_series_id=series["id"], training_series_stage=series["stage"],
                                 ending_checkpoint_sha256=stats.get("latest_checkpoint_sha256"))
                if job["kind"] == "train":
                    # 轻量阶段保留真实快照标识。附加权重选项单独创建受保护别名。
                    best = meta.get("checkpoint")
                    if best and stats.get("best_checkpoint_id") == best["id"]:
                        stats["best_checkpoint_sha256"] = best["sha256"]
                    for role in ("best", "latest"):
                        if role not in options:
                            continue
                        _, source = self.snapshot(original, role)
                        artifacts.mkdir(exist_ok=True)
                        target = local_child(artifacts, f"{role}.pt")
                        sha = hashlib.sha256(source.read_bytes()).hexdigest()
                        if not target.exists():
                            os.link(source, target)
                        if hashlib.sha256(target.read_bytes()).hexdigest() != sha:
                            raise ValueError("已保留权重的内容与运行校验不符")
                        stats[f"{role}_checkpoint_id"] = f"{stable}.{role}.pt"
                        stats[f"{role}_checkpoint_sha256"] = sha
                        if role == "best":
                            meta["checkpoint"] = dict(id=stats["best_checkpoint_id"], sha256=sha)
                elif meta.get("checkpoint"):
                    # 评测来源也固定到独立只读引用，后续丢弃源运行时仍能复查。
                    source = self.jobs.checkpoint(meta["checkpoint"]["id"])
                    artifacts.mkdir(exist_ok=True)
                    target = local_child(artifacts, "best.pt")
                    if not target.exists():
                        os.link(source, target)
                    if hashlib.sha256(target.read_bytes()).hexdigest() != meta["checkpoint"]["sha256"]:
                        raise ValueError("评测权重校验不符")
                    meta["checkpoint"]["id"] = f"{stable}.best.pt"
                dump(staged / "metadata.json", meta)
                dump(staged / "statistics.json", stats)
                seal_run(staged)
                if "full_metrics" in options and not (staged / "per_scene_metrics.csv").is_file():
                    attachments.mkdir(exist_ok=True)
                    shutil.copyfile(local_child(directory, "per_scene_metrics.csv"),
                                    local_child(attachments, "per_scene_metrics.csv"))
                if "log" in options:
                    attachments.mkdir(exist_ok=True)
                    shutil.copyfile(directory / "console.log", local_child(attachments, "console.log"))
                if "audio" in options:
                    attachments.mkdir(exist_ok=True)
                    identifier = self.snapshot(original, "best")[0]["id"]
                    args = cfg["dataset"], "val", scene, cfg["mic_count"], cfg["model_name"], identifier
                    scene_detail = self.wb.scene(*args, render=True)
                    from zonepick.regions.car_zones import ZONE_ORDER
                    tracks = [("mixture", scene_detail["reference_channel"])] + [
                        (kind, zone) for kind in ("reference", "estimate") for zone in ZONE_ORDER]
                    for kind, channel in tracks:
                        local_child(attachments, f"{kind}-{channel}.wav").write_bytes(
                            self.wb.audio(*args, kind, channel))
                review = Path(tmp) / "review.md"
                text = f"# {title.strip()}\n\n## 实验目的\n\n{purpose}\n\n## 备注\n\n{note}"
                review.write_text(text.rstrip() + "\n", encoding="utf-8")
                output = export_run(staged, self.wb.archive, category, slug, review,
                                    experiment_id=experiment_id, figures="figures" in options, visibility=visibility,
                                    stage_review=series is not None, managed=managed, allow_comparison=owner is not None)
            job.pop("archive_failure", None)
            job.update(status="archived", experiment_id=output.name.split("_", 1)[0], saved=options, archive_note=note)
            if "audio" in options:
                dump(attachments / "audio.json", dict(scene_id=scene, checkpoint=identifier, gain=scene_detail["audio_gain"]))
            dump(directory / "job.json", job)
        owner = job["experiment_id"]
        if job["kind"] == "train":
            for child in self.jobs.list():
                if child.get("source_run") == run_id and child["status"] == "pending":
                    self.jobs.finish_legacy_evaluation(child["run_id"], owner)
        return dict(experiment_id=owner)

    def add_attachments(self, run_id, options, scene="val-000000"):
        if not isinstance(scene, str) or not re.fullmatch(r"val-[0-9]{6,}", scene):
            raise ValueError("试听场景须为验证集场景 ID")
        if not isinstance(options, list) or not options or any(option not in OPTIONAL - {"full_metrics"} for option in options):
            raise ValueError("请选择有效的附件")
        directory = self.jobs.directory(run_id)
        with lock(directory / ".attachments.lock"):
            job_path = directory / "job.json"
            job = read(job_path)
            if job["kind"] != "train" or job["status"] != "archived":
                raise ValueError("仅可添加已归档训练阶段的附件")
            self.preview(run_id, options)
            attachment = local_child(self.jobs.root, f"artifacts-{run_id}")
            publication = directory / "publication"
            with tempfile.TemporaryDirectory(prefix=".attachments-", dir=directory) as temp:
                stage = Path(temp)
                if "log" in options:
                    shutil.copyfile(directory / "console.log", stage / "console.log")
                if "figures" in options:
                    from zonepick.experiments.figures import render
                    source = stage / "figures-input"
                    source.mkdir()
                    for path, _ in files(publication):
                        if path.parent == publication:
                            shutil.copyfile(path, source / path.name)
                    for image in render(source):
                        image.replace(stage / image.name)
                if "audio" in options:
                    from zonepick.regions.car_zones import ZONE_ORDER
                    cfg = job["config"]
                    args = cfg["dataset"], "val", scene, cfg["mic_count"], cfg["model_name"], self.snapshot(publication, "best")[0]["id"]
                    sample = self.wb.scene(*args, render=True)
                    tracks = [("mixture", sample["reference_channel"])] + [
                        (kind, zone) for kind in ("reference", "estimate") for zone in ZONE_ORDER]
                    for kind, channel in tracks:
                        (stage / f"{kind}-{channel}.wav").write_bytes(self.wb.audio(*args, kind, channel))
                for role in ("best", "latest"):
                    if role not in options:
                        continue
                    check, source = self.snapshot(publication, role)
                    expected = check["sha256"]
                    target_dir = local_child(self.wb.project / "checkpoints", f"archived-{run_id}")
                    target_dir.mkdir(exist_ok=True)
                    target = local_child(target_dir, f"{role}.pt")
                    if target.exists():
                        if hashlib.sha256(target.read_bytes()).hexdigest() != expected:
                            raise ValueError("既有权重附件与原始运行不一致")
                    else:
                        os.link(source, target)
                for path in stage.iterdir():
                    if path.is_file():
                        attachment.mkdir(exist_ok=True)
                        path.replace(local_child(attachment, path.name))
            if "audio" in options:
                dump(attachment / "audio.json", dict(scene_id=scene, checkpoint=args[-1], gain=sample["audio_gain"]))
            with lock(self.jobs.root / ".jobs.lock"):
                current = read(job_path)
                dump(job_path, dict(current, saved=sorted(set(current.get("saved", [])) | set(options))))
            return dict(experiment_id=job["experiment_id"])

    def auto_append(self, run_id):
        job = self.jobs.get(run_id)
        if job.get("experiment_id"):
            owner = self.jobs.research().get(job["experiment_id"], include_deleted=True)
            if owner and job["status"] == "pending":
                return self.save(run_id, title=owner["title"], category=owner["category"], options=[])
        stage = self.series_stage(run_id)
        if not stage or not stage["parent_experiment"]:
            return None
        parent = read_archive(self.wb.archive, stage["parent_experiment"])["experiment"]
        return self.save(run_id, title=f"Stage {stage['stage']:02d} · {run_id}",
                         purpose="连续训练阶段自动追加", category=parent["category"],
                         options=[], join_series=True)

    def cache_candidates(self, days=7, gib=5):
        if type(days) is not int or type(gib) not in (int, float) or not 0 <= days <= 365 or not 0 <= gib <= 1000:
            raise ValueError("缓存保留期或容量范围无效")
        cache = self.wb.cache
        if not cache.is_dir():
            return []
        if cache.resolve() != cache.absolute():
            raise ValueError("缓存目录不可使用符号链接")
        candidates = [(path, info) for path, info in files(cache)
                      if path.parent == cache and CACHE_FILE.fullmatch(path.name) and info.st_nlink == 1]
        total = sum(info.st_blocks * 512 for _, info in candidates)
        cutoff = time.time() - days * 86400
        expired = []
        for path, info in sorted(candidates, key=lambda pair: (pair[1].st_mtime_ns, pair[0].name)):
            overdue = days == 0 or info.st_mtime <= cutoff
            if overdue or gib == 0 or total > gib * 2**30:
                released = info.st_blocks * 512
                expired.append(dict(name=path.name, bytes=released, stamp=str(info.st_mtime_ns), inode=str(info.st_ino),
                                    changed=str(info.st_ctime_ns), reason="达到保留天数" if overdue else "超过容量上限"))
                total -= released
        return expired

    def cleanup(self, days=7, gib=5, expected=None):
        if expected is None:
            candidates = self.cache_candidates(days, gib)
            return dict(candidates=candidates, bytes=sum(item["bytes"] for item in candidates),
                        digest=digest([days, gib, candidates]))
        try:
            scene_lock = lock(self.wb.runs / ".preview-cache.lock", blocking=False)
            with scene_lock, lock(self.jobs.root / ".evaluation-cache.lock", blocking=False):
                preview = self.cleanup(days, gib)
                candidates = preview["candidates"]
                if expected != preview["digest"] and expected != candidates:
                    raise ValueError("缓存状态已变化，请重新预览")
                removed = released = 0
                for item in candidates:
                    try:
                        path = local_child(self.wb.cache, item["name"])
                        info = path.lstat()
                        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                                or str(info.st_ino) != item["inode"] or str(info.st_ctime_ns) != item["changed"]):
                            raise ValueError("文件已变化")
                        path.unlink()
                    except (OSError, ValueError) as error:
                        raise ValueError(f"清理中断，已移除 {removed} 个文件，请重新预览") from error
                    removed += 1
                    released += item["bytes"]
                return dict(removed=removed, bytes=released)
        except LockBusy as error:
            raise ValueError("试听或评测正在使用缓存，请稍后重新预览") from error

    def set_run_invalidation(self, run_id, invalidated, reason=""):
        if type(invalidated) is not bool or not isinstance(reason, str):
            raise ValueError("无效的运行状态")
        reason = reason.strip()
        if invalidated and not 1 <= len(reason) <= 300:
            raise ValueError("请填写失效原因（1–300 字）")
        with lock(self.jobs.root / ".jobs.lock"):
            path = local_child(self.jobs.directory(run_id), "job.json")
            job = read(path)
            if job["kind"] != "train" or job["status"] not in ("archived", "pending", "failed", "publication_failed"):
                raise ValueError("只能标记已结束的训练运行")
            previous = job.get("invalidation")
            if invalidated and previous:
                return previous
            if not invalidated and not previous:
                return None
            timestamp = datetime.now(timezone.utc).isoformat()
            if invalidated:
                job["invalidation"] = dict(status="invalidated", reason=reason, at=timestamp)
            else:
                job["last_invalidation"] = dict(job.pop("invalidation"), restored_at=timestamp)
            dump(path, job)
            return job.get("invalidation")

    def discard(self, run_id, confirm=False):
        with lock(self.jobs.root / ".jobs.lock"):
            job = self.jobs.get(run_id)
            if job["status"] not in ("pending", "failed"):
                raise ValueError("只能丢弃已结束的未归档运行")
            refs = self.reference_details()
            checks = self.checkpoint_dir(run_id)
            if any(ident.startswith(run_id + ".") and owners - {run_id}
                   for ident, owners in refs.items()):
                raise ValueError("运行仍被续训、评测或正式档案引用")
            if job.get("archive_failure") or (self.jobs.directory(run_id) / COMPLETION).exists():
                raise ValueError("已完成训练的检查点受保护，请先归档")
            directory = self.jobs.directory(run_id)
            targets = [local_child(directory, name) for name in ("tensorboard", "publication", "training_history.csv",
                                                                  "per_scene_metrics.csv")]
            targets.extend(path for path, _ in files(checks) if path.parent == checks and path.suffix == ".pt")
            preview = [dict(name=path.name, bytes=size(path) if path.is_dir() else path.stat().st_size)
                       for path in targets if path.exists()]
            if confirm is not True:
                return dict(candidates=preview, bytes=sum(item["bytes"] for item in preview))
            for path in targets:
                if path.is_dir():
                    shutil.rmtree(path)
                else:
                    path.unlink(missing_ok=True)
            raw = read(directory / "job.json")
            dump(directory / "job.json", dict(raw, status="discarded"))
            return dict(status="discarded", run_id=run_id)

    def historical_checkpoints(self, expected=None):
        with lock(self.jobs.root / ".jobs.lock"):
            managed = {job["run_id"]: job["status"] for job in self.jobs.list()}
            ref = self.reference_details()
            active = "running" in managed.values()
            for progress, _ in files(self.jobs.root):
                if progress.name == "progress.json":
                    data = read(progress)
                    from zonepick.training.progress import process_started
                    if (data.get("status") == "running" and data.get("pid") and data.get("process_started")
                            and process_started(data["pid"]) == data["process_started"]):
                        active = True
            rows = []
            for path, info in files(self.wb.project / "checkpoints"):
                if path.parent.parent != self.wb.project / "checkpoints" or path.suffix != ".pt":
                    continue
                run_id = path.parent.name
                ident = f"{run_id}.{path.name}"
                protected = (ident in ref or run_id.startswith("archived-")
                             or managed.get(run_id) not in (None, "discarded"))
                # 保守保护整个被旧归档或续训引用的目录，包含检查点内部旧 best 路径。
                protected |= any(check.startswith(run_id + ".") for check in ref)
                sources = sorted({source for key, owners in ref.items() if key.startswith(run_id + ".")
                                  for source in owners})
                eligible = not (active or protected) and info.st_nlink == 1
                rows.append(dict(id=ident, bytes=info.st_blocks * 512, stamp=str(info.st_mtime_ns),
                                 inode=str(info.st_ino), protected=protected, eligible=eligible,
                                 source="历史权重，删除后须重新训练", references=sources,
                                 reclaimable_bytes=info.st_blocks * 512 if eligible else 0))
            rows.sort(key=lambda row: row["id"])
            if expected is None:
                return rows
            if (not isinstance(expected, list) or not expected
                    or any(row not in rows or not row["eligible"] for row in expected)
                    or len({row["id"] for row in expected}) != len(expected)):
                raise ValueError("检查点状态已变化或仍受保护")
            for row in expected:
                self.jobs.checkpoint(row["id"]).unlink()
            return dict(removed=len(expected), bytes=sum(row["bytes"] for row in expected))

    def inventory(self):
        root = self.wb.project
        labels = {"原始数据": root / "data/raw", "Smoke V2": self.wb.scenes / "smoke_v2",
                  "Pilot V2": self.wb.scenes / "pilot_v2", "Small V2": self.wb.scenes / "small_v2",
                  "RIR 缓存": root / "data/rir", "模型检查点": root / "checkpoints",
                  "正式实验": self.wb.archive, "试听与评测缓存": self.wb.cache}
        jobs = self.jobs.list()
        runs = []
        for job in jobs:
            run_id = job["run_id"]
            runs.append(dict(run_id=run_id, state=job["status"], dataset=job["config"]["dataset"],
                             model=job["config"]["model_name"], date=job["date"], saved=job.get("experiment_id"),
                             bytes=size(self.jobs.directory(run_id)) + size(self.checkpoint_dir(run_id))))
        areas = {name: size(path) for name, path in labels.items()}
        managed_ids = {job["run_id"] for job in jobs}
        published = {}
        if (self.wb.archive / "INDEX.csv").is_file():
            for entry in read_archive(self.wb.archive):
                for item in read_archive(self.wb.archive, entry["experiment_id"])["runs"]:
                    published[item["metadata"]["run_id"]] = entry["experiment_id"]
        for directory in sorted(self.jobs.root.iterdir()) if self.jobs.root.is_dir() else []:
            if directory == self.wb.cache or not directory.is_dir() or directory.is_symlink() or directory.name in managed_ids:
                continue
            meta = directory / "publication/metadata.json"
            progress = directory / "progress.json"
            if meta.is_file() and not meta.is_symlink():
                data = read(meta)
                model = (data.get("model") or {}).get("name")
                dataset = data.get("dataset_version")
            elif progress.is_file() and not progress.is_symlink():
                data = read(progress)
                model, dataset = data.get("model"), data.get("dataset")
            else:
                data, model, dataset = {}, None, None
            runs.append(dict(run_id=directory.name, state="historical", dataset=dataset,
                             model=model, date=data.get("date"), saved=published.get(directory.name),
                             bytes=size(directory)))
        for title, state in (("正在运行", "running"), ("待处理运行", "pending")):
            areas[title] = sum(size(self.jobs.directory(job["run_id"])) for job in jobs if job["status"] == state)
        duplicates = {}
        for directory in (self.jobs.root, self.wb.archive):
            for path, info in files(directory):
                if path.suffix.lower() in (".png", ".svg", ".wav") and info.st_size <= 8 * 2**20:
                    digest = hashlib.sha256(path.read_bytes()).hexdigest()
                    duplicates.setdefault(digest, []).append(dict(name=str(path.relative_to(root)) if path.is_relative_to(root)
                                                                  else path.name, bytes=info.st_size,
                                                                  source="正式档案" if path.is_relative_to(self.wb.archive) else "本地运行",
                                                                  rebuildable=path.parent.name == "figures" and
                                                                  any((path.parent.parent / filename).is_file() for filename in
                                                                      ("summary.csv", "training_history.csv"))))
        cache = self.cleanup(days=0)
        return dict(areas=areas, runs=runs, checkpoints=self.historical_checkpoints(), cache=cache,
                    duplicates=[group for group in duplicates.values() if len(group) > 1])
