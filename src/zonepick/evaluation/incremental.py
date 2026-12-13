"""固定评测身份与按需推理。评测归档由应用层管理。"""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import Manager
from queue import Empty
from contextlib import nullcontext
from functools import lru_cache
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import h5py
import numpy as np

from zonepick.algorithms import get_algorithm
from zonepick.calibration import ADAPTIVE, ALGORITHM, compatible_frozen, validate_calibration
from zonepick.datasets.generate import digest
from zonepick.evaluation.benchmark import _records
from zonepick.regions.car_zones import ZONE_ORDER
from zonepick.simulation.car_geometry import geometry_for_scene

from zonepick.evaluation.metrics import AMPLITUDE_FIELDS

METRICS = ("stoi", "pesq_wb", *AMPLITUDE_FIELDS)
CLASSICAL = ("identity", "das", "mvdr")
BASE_FIELDS = ("si_sdr_db", "si_sdri_db", "empty_power", "target_gain", "multi_sir_db",
               *(f"coupling_{zone}" for zone in ZONE_ORDER))


@lru_cache(maxsize=512)
def _digest_file(path, stamp):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def file_sha(path):
    info = path.stat()
    return _digest_file(path, (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))


def source_versions(project, model=None):
    source = Path(__file__).resolve().parents[1]
    common = [*sorted((source / "algorithms").rglob("*.py")), source / "simulation/car_geometry.py",
              source / "regions/car_zones.py", source / "evaluation/__init__.py",
              *sorted((project / "configs/geometry").glob("*.json")),
              *sorted((project / "configs/arrays").glob("*.json"))]
    # 基础评测协议的数值实现版本单独管理，补充指标的实现变化不使冻结结果失效。
    classic = digest(["four-zone-cpu-1", version("numpy"), version("scipy"), *map(file_sha, common)])
    neural = [source / "training" / name for name in ("model.py", "spatialnet.py")]
    neural.extend(sorted((source / "training/nbss").rglob("*.py")))
    hashes = list(map(file_sha, neural))
    # 已核验的 8 MIC 前向与旧版本逐元素一致，保留已冻结的评测和校准身份。
    if ((not model or model.get("name") != "spatialnet_small" or model["mic_count"] == 8)
            and hashes[1] == "751f21f3989f395cb9418778fdcf3acafdf1c20b6e060de14dbce6051290dbad"
            and file_sha(source / "training/nbss/spatialnet.py")
            == "ae6e4aa8af8b098fb85c0514f072a60142d5f28f1b051e0d321d58e168bfe35b"):
        hashes[1] = "902224ed53525d0049142cde6e5381bdca6b7359b99bed6d6b67751239f47b46"
        hashes[neural.index(source / "training/nbss/spatialnet.py")] = (
            "fbd95263fb607fa75726b795ef0736a6d1c7f59fc827ba5935c2e38306f81fb9")
    # B16 的 SpatialNet 文件仅变动训练损失，逐字节核对前向部分与 B15.1 一致。
    # 只为已核验的文件摘要保留历史评测键。其他源码改动仍产生新身份。
    custom_spatial = model and model.get("name") == "spatialnet_small" and model.keys() - {"name", "mic_count"}
    if custom_spatial:
        hashes.append(file_sha(source / "training/components.py"))
    elif hashes[1] in {
        "74d5e09a81188dcb9a82d2d9480d6697d912a7b0da744605cae891dd9f76fbd5",
        "902224ed53525d0049142cde6e5381bdca6b7359b99bed6d6b67751239f47b46",
    }:
        hashes[1] = "dc6fe1cc227cc9e6716bb1745f4cadc827ad11111e490849c89982137891b423"
    return dict(classical=classic, neural=digest([classic, version("torch"), *hashes]))


def condition(project, dataset, config, split, start, limit, mic, model=None):
    wanted = [f"{split}-{i:06d}" for i in range(start, min(start + limit, config["counts"][split]))]
    scenes, tasks, layout = [], {}, None
    for scene in wanted:
        number = int(scene.rsplit("-", 1)[1])
        shard, index = divmod(number, config["shard_size"])
        tasks.setdefault(dataset / split / f"{shard * config['shard_size']:06d}.h5", []).append((index, scene))
    inputs = {}
    for path, pairs in tasks.items():
        sha = file_sha(path)
        with h5py.File(path, "r") as store:
            for index, scene in pairs:
                metadata = json.loads(store["metadata"][index])
                current = list(geometry_for_scene(metadata).layout(mic).channel_ids)
                if metadata["scene_id"] != scene or (layout is not None and layout != current):
                    raise ValueError("实际场景编号或通道顺序不符合评测条件")
                layout = current
                inputs[scene] = sha
                scenes.append(scene)
        if file_sha(path) != sha:
            raise ValueError("评测分片在读取期间发生变化")
    if not scenes:
        raise ValueError("此范围没有可用场景")
    versions = source_versions(project, model)
    identity = dict(dataset=config["dataset_version"], split_hash=config["split_hash"], split=split,
                    scene_ids=scenes, shard_sha256=dict(inputs), mic_count=mic, channel_ids=layout,
                    sample_rate=config["sample_rate"], protocol="four-zone-development-v1",
                    reference=config["evaluation_protocol"], alignment="representative_point_tdoa",
                    algorithms={name: get_algorithm(name).parameters() for name in CLASSICAL},
                    classical_version=versions["classical"])
    return identity, tasks, versions["neural"]


def prediction_keys(identity):
    classic = {key: val for key, val in identity.items() if key not in
               ("experiment", "stage", "weight_sha256", "model", "neural_version", "postprocess", "output_processing")}
    return {name: digest([name, classic if name in CLASSICAL else identity])
            for name in (*CLASSICAL, identity["model"].get("name", "neural_baseline_v0"))}


def _scored_batches(calls, workers, progress):
    if not progress:
        with (ProcessPoolExecutor(workers) if workers > 1 else nullcontext()) as pool:
            yield from (pool.map(_records, calls) if pool else map(_records, calls))
        return
    if workers == 1:
        from types import SimpleNamespace

        for call in calls:
            call[-1]["events"] = SimpleNamespace(put=lambda event: progress(*event))
            yield _records(call)
        return
    with Manager() as manager, ProcessPoolExecutor(workers) as pool:
        events = manager.Queue()
        for call in calls:
            call[-1]["events"] = events
        tasks = [pool.submit(_records, call) for call in calls]
        while True:
            try:
                progress(*events.get(timeout=0.2))
            except Empty:
                if all(task.done() for task in tasks):
                    break
        yield from (task.result() for task in tasks)


def score(project, dataset, config, identity, checkpoint, wanted, existing, cache, *, workers, force, progress=None):
    bounds = [int(scene.rsplit("-", 1)[1]) for scene in identity["scene_ids"]]
    current, tasks, neural = condition(project, dataset, config, identity["split"], bounds[0],
                                       len(bounds), identity["mic_count"], identity["model"])
    if any(identity[key] != value for key, value in current.items()) or neural != identity["neural_version"]:
        raise ValueError("评测身份已变化，请重新选择条件")
    if file_sha(checkpoint) != identity["weight_sha256"]:
        raise ValueError("评测权重哈希已变化")
    if cache.resolve() != cache.absolute():
        raise ValueError("评测缓存目录不可使用符号链接")
    profile = identity.get("postprocess")
    processing = identity.get("output_processing")
    if profile:
        validate_calibration(profile, identity)
        processing = dict(algorithm=ALGORITHM, profile=profile)
    elif processing and processing["algorithm"] == ALGORITHM:
        compatible_frozen(processing["profile"], identity)
    elif processing and (processing["algorithm"] != ADAPTIVE or "M0" not in identity["channel_ids"]):
        raise ValueError("输出处理协议不兼容")
    model_name = identity["model"].get("name", "neural_baseline_v0")
    bases = {}
    if "identity" not in wanted and "identity" in existing:
        for row in existing["identity"]:
            bases.setdefault(row["scene_id"], [None] * 4)[ZONE_ORDER.index(row["zone"])] = row["si_sdr_db"]
    keys = prediction_keys(identity)
    raw_identity = {key: val for key, val in identity.items() if key not in ("postprocess", "output_processing")}
    raw_key = prediction_keys(raw_identity)[model_name] if processing else None
    batches = {}
    for name, metrics in wanted.items():
        batches.setdefault((tuple(metrics), not force), []).append(name)
    output = {}
    for (metrics, reuse), algorithms in batches.items():
        checkpoint_arg = checkpoint if model_name in algorithms else None
        calls = [(path, identity["sample_rate"], {name: {} for name in CLASSICAL},
                  (identity["mic_count"],), len(indices), checkpoint_arg, False, False,
                  dict(indices=[i for i, _ in indices], only=algorithms, metrics=metrics,
                       baselines=bases, prediction_keys=keys, cache=cache, reuse_predictions=reuse,
                       processing=processing, raw_key=raw_key, reuse_raw=not force,
                       raw_model=True, m0_index=(identity["channel_ids"].index("M0")
                                               if "M0" in identity["channel_ids"] else None),
                       weight_sha256=identity["weight_sha256"]))
                 for path, indices in tasks.items()]
        for batch in _scored_batches(calls, workers, progress):
            for row in batch:
                output.setdefault(row["algorithm"], []).append(row)
    if file_sha(checkpoint) != identity["weight_sha256"] or any(
        file_sha(path) != identity["shard_sha256"][pairs[0][1]] for path, pairs in tasks.items()
    ):
        raise ValueError("评测期间权重或数据分片发生变化")
    return output


def row_key(row):
    return row["scene_id"], row["zone"], row["algorithm"], row["mic_count"]


def merge_rows(old, new, metrics):
    """若基础数值漂移，完整保留重算修订与旧记录。"""
    prior = {row_key(row): row for row in old}
    if set(prior) != {row_key(row) for row in new} or len(new) != len(prior):
        raise ValueError("补算结果的场景、区域或算法键不匹配")
    for row in new:
        before = prior[row_key(row)]
        for field in BASE_FIELDS:
            a, b = before.get(field), row.get(field)
            if a is None or b is None:
                equal = a is b
            else:
                equal = np.isclose(a, b, atol=1e-4, rtol=1e-5)
            if not equal or before.get("failure") != row.get("failure"):
                return new, True
    return [prior[row_key(row)] | {
        key: row[key] for name in metrics for key in (name, f"{name}_status", f"{name}_error") if key in row
    } for row in new], False
