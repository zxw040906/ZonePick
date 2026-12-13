"""实验内的增量评测修订。正式索引仅记录科研实验。"""
import json
import re
from math import isfinite
from pathlib import Path
from statistics import mean

import numpy as np

from zonepick.datasets.generate import digest
from zonepick.evaluation.benchmark import summarize
from zonepick.evaluation.incremental import CLASSICAL, METRICS, prediction_keys, row_key
from zonepick.experiments import _atomic_write, _public, read_archive
from zonepick.regions.car_zones import ZONE_ORDER


TIMING_FIELDS = ("rtf", "inference_rtf", "postprocess_rtf", "cache_seconds", "metric_seconds")


def timing_status_for(part, rows):
    if any(row.get("rtf") is not None for row in rows):
        return "measured"
    if any(value is not None for value in part.get("rtf", {}).values()):
        return "legacy_unverified"
    if any(row.get("postprocess_rtf") is not None for row in rows):
        return "postprocess_only"
    if any((row.get("cache_seconds") or 0) > 0 and not row.get("failure") for row in rows):
        return "cache_only"
    return "unmeasured"


def evaluation_id(identity):
    return "EVAL-" + digest(identity)


def _child(root, name):
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", name) or name in (".", ".."):
        raise ValueError("无效评测档案标识")
    path = root / name
    if path.resolve() != path.absolute():
        raise ValueError("评测档案不可使用符号链接")
    return path


class EvaluationArchive:
    def __init__(self, archive, experiment):
        self.archive = Path(archive).absolute()
        self.experiment = read_archive(self.archive, experiment)["experiment"]
        root = self.archive / self.experiment["result_path"]
        if not root.resolve().is_relative_to(self.archive.resolve()):
            raise ValueError("无效的实验档案目录")
        self.root = _child(root, "evaluations")

    def revisions(self, identifier):
        directory = _child(self.root, identifier)
        return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(directory.glob("*.json"))
                if path.is_file() and not path.is_symlink() and re.fullmatch(r"\d{6}-.+\.json", path.name)]

    def latest(self, identifier):
        history = self.revisions(identifier)
        # 延迟导入的原始记录也可查阅，已计算的有效字段继续由最新执行修订提供。
        if history:
            return next((revision for revision in reversed(history) if revision["note"] != "imported"), history[-1])
        return None

    def all_latest(self):
        return [latest for child in sorted(self.root.glob("EVAL-*"))
                if not child.is_symlink() and (latest := self.latest(child.name))]

    def rows(self, record, name):
        part = record["parts"][name]
        sha = part["rows_sha256"]
        path = _child(_child(self.root, "objects"), sha + ".json")
        rows = json.loads(path.read_text(encoding="utf-8"))
        if digest(rows) != sha or any(row["algorithm"] != name for row in rows):
            raise ValueError("评测结果校验失败")
        timing = part["timing"]
        suspect = (name not in CLASSICAL and timing.get("protocol") != "algorithm-wall-v2"
                   and any(record.get("identity", {}).get(key) for key in ("postprocess", "output_processing")))
        return [row | {
            "rtf": None if suspect else part["rtf"].get(row["scene_id"]),
            **{field: part.get(field, {}).get(row["scene_id"]) for field in TIMING_FIELDS[1:]},
        } for row in rows]

    def reusable(self, identity, prior):
        """同一条件的传统数值共用来源，保留其测量条件。"""
        output = dict(prior["parts"]) if prior else {}
        keys = prediction_keys(identity)
        for record in self.all_latest():
            for name in CLASSICAL:
                part = record["parts"].get(name)
                current = output.get(name)
                if part and part["key"] == keys[name] and (not current or
                        (prior is None and set(current["metrics"]) < set(part["metrics"]))):
                    output[name] = part
        return output

    def describe(self, record):
        by_algorithm = {name: self.rows(record, name) for name in record["parts"]}
        rows = [row for group in by_algorithm.values() for row in group]
        timing_status = {name: timing_status_for(record["parts"][name], group)
                         for name, group in by_algorithm.items()}
        metrics = tuple(name for name in METRICS if any(name in part["metrics"] for part in record["parts"].values()))
        summary, zones, _, _ = summarize(rows, record["parts"], (record["identity"]["mic_count"],), metrics)
        timing = {}
        for name, part in record["parts"].items():
            timing[name] = {"timing_status": timing_status[name]}
            for field in TIMING_FIELDS[1:]:
                values = [value for value in part.get(field, {}).values() if value is not None]
                timing[name][field] = mean(values) if values else None
        for row in (*summary, *zones):
            row.update(timing[row["algorithm"]])
        empty = {}
        for row in rows:
            power = row.get("empty_power")
            if not row["failure"] and power is not None and isfinite(power):
                empty.setdefault((row["algorithm"], row["zone"]), []).append((power, row["scene_id"]))
        for row in zones:
            samples = empty.get((row["algorithm"], row["zone"]), [])
            if samples:
                maximum, scene = min(samples, key=lambda item: (-item[0], item[1]))
                row.update(empty_power_p90=float(np.percentile([power for power, _ in samples], 90)),
                           empty_power_max=maximum, empty_power_max_scene=scene)
        missing = [name for name in METRICS if any(name not in part["metrics"]
                   for part in record["parts"].values())]
        return {**record, "summary": summary, "zones": zones, "metrics": list(metrics),
                "missing": [name for name in missing if name in ("stoi", "pesq_wb")],
                "timing_status": timing_status, "missing_amplitude": [name for name in missing if name not in ("stoi", "pesq_wb")]}

    def append(self, identity, run, parts, measurements, *, note, checkpoint_id, provenance=None):
        """调用者持有对应评测互斥。档案锁串行检查实验并原子发布修订。"""
        from zonepick.workbench.jobs import lock

        identifier = evaluation_id(identity)
        directory = _child(self.root, identifier)
        with lock(self.archive / ".archive.lock"):
            entry = read_archive(self.archive, self.experiment["experiment_id"])["experiment"]
            if entry["status"] == "invalidated":
                raise ValueError("已失效的实验不可更新")
            history = self.revisions(identifier)
            replay = next((item for item in history if item["run_id"] == run), None)
            if replay:
                return replay
            if not history or history[-1]["identity"] == identity:
                revision = len(history) + 1
            else:
                raise ValueError("同一编号的评测身份发生变化")
            keys = prediction_keys(identity)
            objects = _child(self.root, "objects")
            for algorithm, (rows, timing) in measurements.items():
                expected = {(scene, zone, algorithm, identity["mic_count"])
                            for scene in identity["scene_ids"] for zone in ZONE_ORDER}
                if len(rows) != len(expected) or {row_key(row) for row in rows} != expected:
                    raise ValueError("结果缺失或含重复场景键")
                scores = [{key: val for key, val in row.items() if key not in TIMING_FIELDS} for row in rows]
                sha = digest(scores)
                objects.mkdir(parents=True, exist_ok=True)
                self.write(_child(objects, sha + ".json"), scores)
                original = parts.get(algorithm)
                same_timing = original and timing == original["timing"]
                parts[algorithm] = dict(rows_sha256=sha, key=keys[algorithm],
                    metrics=[metric for metric in METRICS if all(f"{metric}_status" in row for row in scores)],
                    timing=timing, **{field: original[field] if same_timing and field in original else
                                      {row["scene_id"]: row.get(field) for row in rows}
                                      for field in TIMING_FIELDS})
            if set(parts) != set(keys) or any(part["key"] != keys[name] for name, part in parts.items()):
                raise ValueError("使用了与当前评测不一致的算法记录")
            record = dict(evaluation_id=identifier, revision=revision, identity=identity, run_id=run,
                          checkpoint_id=checkpoint_id, parts=parts, note=note, provenance=provenance or {})
            directory.mkdir(parents=True, exist_ok=True)
            self.write(_child(directory, f"{revision:06d}-{run}.json"), record)
            return record

    @staticmethod
    def write(path, value):
        _public(value)
        payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        if len(payload.encode()) > 5 * 1024 * 1024:
            raise ValueError("评测记录超过单文件公开归档上限")
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")) != value:
                raise ValueError("既有评测文件与待写内容不一致")
            return
        _atomic_write(path, (payload + "\n").encode())
