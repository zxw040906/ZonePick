"""Read-only checks on the saved dataset and device used by a training plan."""
from functools import lru_cache
import json
import shutil

from zonepick.datasets.generate import digest


@lru_cache(maxsize=16)
def _manifest(path, stamp):
    document = json.loads(path.read_text())
    if not isinstance(document, dict) or not isinstance(document.get("speakers", {}), dict):
        raise ValueError("无效的划分清单")
    corpora = sorted({identity.split(":", 1)[0] for split in document.get("speakers", {}).values() if isinstance(split, dict)
                      for identity in split if ":" in identity})
    return dict(sha256=digest(document), corpora=corpora, dataset_version=document.get("dataset_version"))


def inspect_manifest(path):
    stat = path.stat()
    return _manifest(path, (stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size))


def training_checks(jobs, directory, info, plan):
    config, quality = info["config"], info.get("quality", {})
    checks = []

    def add(key, state, detail):
        checks.append(dict(key=key, state=state, detail=detail))

    manifest = directory / "split_manifest.json"
    expected = config.get("split_hash")
    if manifest.is_file() and expected:
        try:
            recorded = inspect_manifest(manifest)
            valid = recorded["sha256"] == expected and recorded["dataset_version"] in (None, config["dataset_version"])
        except (OSError, ValueError):
            valid = False
        if not valid:
            raise ValueError("划分清单无法读取或与登记摘要不符，请核对数据版本")
        add("split", "verified", f"划分清单 SHA-256 {expected}")
    else:
        add("split", "unknown", "划分清单或登记摘要缺失，无法重新核验")

    size = config.get("shard_size")
    if isinstance(size, int) and size > 0:
        for split in ("train", "val"):
            shards = directory / split
            expected_names = {f"{i:06d}.h5" for i in range(0, config["counts"][split], size)}
            actual_names = {path.name for path in shards.glob("*.h5") if path.is_file()}
            if actual_names != expected_names:
                raise ValueError(f"{split} 分片文件清单不完整或与数据版本不符")
        add("shards", "verified", "训练与验证分片文件清单匹配，训练时读取分片内容")
    else:
        add("shards", "unknown", "缺少分片粒度，无法核验分片文件清单")

    overlap = ("speaker_overlap", "speech_path_overlap", "noise_recording_overlap",
               "observed_identities_overlap", "observed_locations_overlap", "observed_noise_groups_overlap",
               "observed_rir_ids_overlap")
    if any(isinstance(quality.get(key), int) and quality[key] > 0 for key in overlap):
        raise ValueError("数据质检记录中存在跨划分资源交集")
    if all(quality.get(key) == 0 for key in overlap[:3]):
        add("overlap", "recorded", "数据质检记录的说话人、语音和噪声录音交集均为零")
    else:
        add("overlap", "unknown", "质检记录不足，无法确认全部跨划分资源交集")

    target = jobs.root
    while not target.exists():
        target = target.parent
    free = shutil.disk_usage(target).free
    if free == 0:
        raise ValueError("运行目录所在磁盘没有剩余空间")
    add("storage", "recorded", f"运行磁盘剩余 {free / 1024**3:.2f} GiB，实际用量取决于检查点与归档策略")

    gpu = plan.get("physical_gpu")
    if gpu and not gpu["available"]:
        add("gpu", "warning", f"已授权 GPU {gpu['index']} 正忙，剩余 {gpu['free']} MiB；GPU 队列按可用资源调度")
    elif gpu:
        add("gpu", "recorded", f"已授权 GPU {gpu['index']} 当前空闲，启动时复核物理设备")
    else:
        add("gpu", "recorded", "使用 CPU")

    if plan["planned_steps"] <= 0:
        raise ValueError("剩余训练预算为零，请增加新增步数或 Epoch 上限")
    val_count = config["counts"]["val"]
    wanted = plan["config"]["validation_samples"] or 4 * plan["config"]["batch_size"]
    if wanted > val_count:
        add("validation", "warning", f"验证集有 {val_count} 个场景，实际验证范围小于配置的 {wanted} 个")
    if config.get("development_validation"):
        add("scope", "recorded", "使用开发划分，训练内验证按所选版本执行")
    if config.get("evaluation_protocol"):
        add("reference", "recorded", f"数据参考协议 {config['evaluation_protocol']}")
    else:
        add("reference", "unknown", "数据未登记参考协议")
    return checks
