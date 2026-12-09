"""由真实续训检查点构建训练系列预览。"""
import csv
from collections import defaultdict
from math import ceil, isfinite

from zonepick.experiments import read_archive
from zonepick.workbench.jobs import local_child, read


def training_series(jobs, *, history=True, include_invalidated=False):
    aliases = jobs.archive / "training-series.json"
    names = read(aliases) if aliases.is_file() else {}
    groups, stages = {}, {}
    entries = read_archive(jobs.archive) if (jobs.archive / "INDEX.csv").is_file() else []
    visibility = {entry["experiment_id"]: entry["visibility"] for entry in entries}
    local = {job["run_id"]: (job, jobs.directory(job["run_id"]) / "publication") for job in jobs.list()}
    for entry in entries:
        if not entry["evaluation_protocol"].startswith("neural-training") and not entry["experiment_id"].startswith("R-"):
            continue
        experiment_id = entry["experiment_id"]
        for run in read_archive(jobs.archive, experiment_id)["runs"]:
            meta, stats = run["metadata"], run.get("statistics.json") or {}
            if not meta["evaluation_protocol"].startswith("neural-training"):
                continue
            run_id = meta["run_id"]
            if run_id in local or (run_id not in names and not stats.get("training_series_id")):
                continue
            directory = jobs.archive / entry["result_path"] / "repetitions" / run_id
            resolved = read(local_child(directory, "config.json"))
            config = dict(resolved.get("train", {}), dataset=meta["dataset_version"],
                          model_name=meta["model"]["name"], mic_count=meta["mic_counts"][0],
                          device=meta["environment"]["device"])
            job = dict(kind="train", run_id=run_id, date=meta["date"], status="archived",
                       experiment_id=experiment_id, config=config, result=stats, group_id=stats.get("group_id"),
                       series_id=stats.get("training_series_id"))
            review = local_child(directory, "stage_review.md")
            if review.is_file():
                job["archive_note"] = review.read_text(encoding="utf-8")
            local[run_id] = (job, directory)
    def chronology(item):
        job, _ = item
        start = (job.get("result") or {}).get("start_step", job.get("initial_step", 0))
        return start, job["date"], job["run_id"]

    for job, publication in sorted(local.values(), key=chronology):
        if job["kind"] != "train" or job["status"] == "discarded":
            continue
        config = job["config"]
        run_id = job["run_id"]
        statistics = job.get("result") or {}
        progress = job.get("progress", {})
        start = statistics.get("start_step", job.get("initial_step", 0))
        end = statistics.get("end_step", progress.get("step", start))
        resume = statistics.get("resume_checkpoint_id") or config.get("resume")
        parent_id = resume.partition(".")[0].removeprefix("archived-") if resume else None
        parent = stages.get(parent_id)
        checkpoint_sha = statistics.get("resume_checkpoint_sha256") or job.get("resume_sha256")
        role = next((name for name in ("latest", "best") if resume and resume.endswith(f".{name}.pt")), None)
        continuous = bool(parent and job.get("group_id") == parent.get("group_id") and (not job.get("experiment_id") or not parent.get("experiment_id")
                          or job["experiment_id"] == parent["experiment_id"]) and role and start == parent["end_step"] and checkpoint_sha and
                          checkpoint_sha == parent[role]["sha256"])
        series_id = parent["series_id"] if continuous else (job.get("series_id") or names.get(run_id, run_id))
        group = groups.get(series_id)
        if group and group["stages"][-1] is not parent:
            # 从较早检查点分叉，保留原始父引用，避免合并重叠步数。
            series_id = run_id
            group = None
            continuous = False
        if group is None:
            group = groups[series_id] = dict(id=series_id, stages=[], history=[],
                dataset=config["dataset"], model=config["model_name"], mic_count=config["mic_count"],
                visibility=visibility.get(job.get("experiment_id"), "development" if
                config["dataset"].startswith("smoke_") or config["device"] == "cpu" else "research"))
        meta_path = publication / "metadata.json"
        config_path = publication / "config.json"
        meta = read(meta_path) if meta_path.is_file() else {}
        resolved = read(config_path) if config_path.is_file() else {}
        checkpoint = meta.get("checkpoint") or {}
        per_epoch = job.get("steps_per_epoch")
        if not per_epoch and resolved.get("counts", {}).get("train") and config.get("batch_size"):
            samples, batch = resolved["counts"]["train"], config["batch_size"]
            per_epoch = (samples + batch - 1) // batch
        stage = dict(run_id=run_id, series_id=series_id, number=len(group["stages"])+1,
            start_step=start, end_step=end, steps_per_epoch=per_epoch, date=job["date"],
            epoch=statistics.get("epoch", end/per_epoch if per_epoch else None), status=job["status"],
            experiment_id=job.get("experiment_id"), group_id=job.get("group_id"), parent_run=parent_id, continuous=continuous,
            invalidation=job.get("invalidation"),
            parent_checkpoint=resume, parent_sha256=checkpoint_sha, config=config,
            precision=meta.get("environment", {}).get("precision"),
            validation_indices=resolved.get("validation_indices"),
            note=(job.get("archive_failure") or job.get("publication_failure") or job.get("archive_note")
                  or job.get("failure") or statistics.get("stop_reason")),
            best=dict(id=statistics.get("best_checkpoint_id"), sha256=checkpoint.get("sha256"),
                      loss=statistics.get("best_val_loss"), step=statistics.get("best_checkpoint_step")),
            latest=dict(id=statistics.get("latest_checkpoint_id"), step=end, sha256=statistics.get("latest_checkpoint_sha256")
                        or statistics.get("ending_checkpoint_sha256")))
        stages[run_id] = stage
        group["stages"].append(stage)
        if history and (include_invalidated or not job.get("invalidation")):
            path = local_child(publication, "training_history.csv")
            if not path.is_file() and publication.name == "publication":
                path = local_child(publication.parent, "training_history.csv")
            if path.is_file() and not path.is_symlink():
                stride = max(1, ceil((end - start) / 1000))
                with path.open(encoding="utf-8", newline="") as stream:
                    for row in csv.DictReader(stream):
                        step = int(row["step"])
                        if not start <= step <= end:
                            continue
                        if (row["split"] == "train" and not row.get("record_kind")
                                and step not in (start + 1, end) and (step - start) % stride):
                            continue
                        group["history"].append(dict(row, step=step, run_id=run_id))
    from zonepick.workbench.groups import Groups

    group_records = Groups(jobs).records()
    sequence = defaultdict(int)
    ordered = sorted(groups.values(), key=lambda item: (item["stages"][0]["date"], item["stages"][0]["run_id"]))
    for series in ordered:
        first = series["stages"][0]
        parent = first["experiment_id"], first["group_id"]
        sequence[parent] += 1
        series["number"] = sequence[parent]
        series["group_name"] = group_records.get(first["group_id"], {}).get("name")
    visible = []
    for group in groups.values():
        if not include_invalidated:
            group["stages"] = [stage for stage in group["stages"] if not stage["invalidation"]]
        if not group["stages"]:
            continue
        visible.append(group)
        last = group["stages"][-1]
        group.update(step=last["end_step"], epoch=last["epoch"])
        candidates = [s for s in group["stages"] if s["best"]["id"] and
                      s["validation_indices"] == last["validation_indices"] and
                      s["best"]["loss"] is not None and isfinite(s["best"]["loss"])]
        best = min(candidates, key=lambda s: s["best"]["loss"], default=None)
        group["best"] = best["best"] if best else None
        group["latest"] = next((s["latest"] for s in reversed(group["stages"]) if s["latest"]["id"]), None)
        unique = {}
        for row in group["history"]:
            # 同一边界的原阶段验证优先，保留原始阶段 CSV 供核对。
            unique.setdefault((row["step"], row["split"]), row)
        group["history"] = [unique[key] for key in sorted(unique)]
    return sorted(visible, key=lambda group: group["stages"][-1]["date"], reverse=True)
