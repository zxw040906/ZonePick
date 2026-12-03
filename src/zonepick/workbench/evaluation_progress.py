"""由实际评测事件驱动的原子任务快照。"""
from collections import Counter, deque
import time

from zonepick.datasets.generate import dump
from zonepick.evaluation.incremental import BASE_FIELDS


class EvaluationProgress:
    def __init__(self, directory, plan, started_at):
        self.path = directory / "progress.json"
        self.started_at = started_at
        self.last_write = -float("inf")
        self.samples = deque(maxlen=16)
        self.remaining = Counter()
        self.active = {}
        identity = plan["identity"]
        self.data = {key: identity[key] for key in ("experiment", "stage", "weight_sha256", "dataset",
                                                     "split", "scene_ids")}
        self.data.update(run_id=directory.name, role=plan.get("role"), step=plan.get("step"),
                         requested_metrics=plan["metrics"], status="running", phase="planning",
                         algorithms={}, scenes_done=0, scenes_total=len(identity["scene_ids"]),
                         units_done=0, units_total=0, percent=0, prediction_hits=0, prediction_misses=0,
                         metrics=dict(ok=0, failed=0, not_applicable=0), speed=None, eta=None)
        self.save(force=True)

    def plan(self, names, wanted, base):
        self.phase("planning")
        for name in names:
            active = name in wanted
            self.data["algorithms"][name] = dict(status="pending" if active else "reused",
                                                  metrics=wanted.get(name, []), base=name in base,
                                                  scenes_done=0 if active else self.data["scenes_total"],
                                                  failures=0)
        self.add_work(wanted, base)

    def add_work(self, wanted, base):
        for name, metrics in wanted.items():
            item = self.data["algorithms"][name]
            item.update(status="pending", metrics=metrics, base=name in base, scenes_done=0)
            self.data["units_total"] += self.data["scenes_total"] * (len(metrics) + (name in base))
        for scene in self.data["scene_ids"]:
            self.remaining[scene] += len(wanted)
        self.samples.clear()
        self.samples.append((time.monotonic(), self.data["units_done"]))
        self.save(force=True)

    def phase(self, name):
        self.data.update(phase=name, algorithm=None, scene=None)
        self.save(force=True)

    def event(self, phase, name, scene, payload):
        item = self.data["algorithms"][name]
        key = (name, scene)
        self.active.pop(key, None)
        if phase != "scored":
            self.active[key] = "prediction_cache" if phase == "base" and payload else phase
        if phase == "base":
            key = "prediction_hits" if payload else "prediction_misses"
            self.data[key] += 1
            item["status"] = "metrics"
        elif phase == "inference":
            item["status"] = "inference"
        elif phase == "scored":
            fields = [*item["metrics"], *(BASE_FIELDS if item["base"] else ())]
            for row in payload:
                for field in fields:
                    status = row.get(f"{field}_status") or (
                        "failed" if row["failure"] else "not_applicable" if row[field] is None else "ok")
                    self.data["metrics"][status] += 1
                    item["failures"] += status == "failed"
            self.data["units_done"] += len(item["metrics"]) + item["base"]
            item["scenes_done"] += 1
            self.remaining[scene] -= 1
            self.data["scenes_done"] = max(self.data["scenes_done"], sum(v == 0 for v in self.remaining.values()))
            if item["scenes_done"] == self.data["scenes_total"]:
                item["status"] = "failed" if item["failures"] else "completed"
            self.samples.append((time.monotonic(), self.data["units_done"]))
        if self.active:
            algorithm, current_scene = next(reversed(self.active))
            self.data.update(phase=self.active[algorithm, current_scene], algorithm=algorithm, scene=current_scene)
        else:
            self.data.update(phase="metrics", algorithm=None, scene=None)
        self.save()

    def finish(self, *, record=None, error=None, reused=False):
        if error:
            status = "archive_failed" if self.data["phase"] == "archiving" else "failed"
            self.data.update(status=status, failure=str(error))
            name = self.data.get("algorithm")
            if name:
                self.data["algorithms"][name]["status"] = "failed"
        else:
            self.data.update(status="reused" if reused else "completed", phase="complete",
                             percent=100, scenes_done=self.data["scenes_total"],
                             evaluation_id=record["evaluation_id"], revision=record["revision"],
                             algorithm=None, scene=None)
        self.save(force=True)

    def save(self, *, force=False):
        now = time.monotonic()
        if not force and now - self.last_write < 0.7:
            return
        self.last_write = now
        wall = time.time()
        done, total = self.data["units_done"], self.data["units_total"]
        speed = None
        if len(self.samples) >= 4:
            first, count = self.samples[0]
            last, completed = self.samples[-1]
            if last > first:
                speed = (completed - count) / (last - first)
                previous = self.data["speed"]
                if previous:
                    speed = 0.35 * speed + 0.65 * previous
        if total:
            self.data["percent"] = max(self.data["percent"], min(99, 100 * done // total))
        self.data.update(updated=wall, elapsed=max(0, wall - self.started_at), speed=speed,
                         eta=(total - done) / speed if speed and total > done and
                         self.data["status"] == "running" else None)
        dump(self.path, self.data)
