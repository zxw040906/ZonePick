"""Versioned signed per-zone waveform calibration for frozen CPU models."""
import json
from pathlib import Path
import re

import numpy as np

from zonepick.regions.car_zones import ZONE_ORDER

ALGORITHM = "fixed-zone-gain-v1"
BINDINGS = ("weight_sha256", "model", "neural_version", "dataset", "split_hash",
            "mic_count", "channel_ids", "sample_rate", "reference")


def fit_zone_gains(examples):
    """Uncentered least squares pooled by zone, including zero-reference samples."""
    cross, energy = np.zeros(len(ZONE_ORDER)), np.zeros(len(ZONE_ORDER))
    for prediction, reference in examples:
        prediction, reference = map(_waveforms, (prediction, reference))
        if prediction.shape != reference.shape:
            raise ValueError("Calibration prediction and reference shapes differ")
        cross += np.einsum("zt,zt->z", prediction, reference)
        energy += np.einsum("zt,zt->z", prediction, prediction)
    gain = np.divide(cross, energy, out=np.zeros_like(cross), where=energy > 0)
    return gain, cross, energy


def _waveforms(output):
    output = np.asarray(output, dtype=np.float64)
    if (output.ndim != 2 or output.shape[0] != len(ZONE_ORDER) or not output.shape[1]
            or not np.isfinite(output).all()):
        raise ValueError("Expected finite waveforms ordered FL, FR, RL, RR")
    return output


def apply_zone_gains(output, gains):
    """Return a distinct floating-point output. The raw prediction stays intact."""
    gains = np.asarray(gains, dtype=np.float64)
    if gains.shape != (len(ZONE_ORDER),) or not np.isfinite(gains).all():
        raise ValueError("Expected four finite signed gains")
    return _waveforms(output) * gains[:, None]


def _digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def validate_calibration(profile, identity):
    binding = profile["binding"]
    scenes, shards = profile["train_scene_ids"], profile["train_shard_sha256"]
    checkpoint = profile["checkpoint_id"]
    if (profile["algorithm"] != ALGORITHM or profile["zone_order"] != list(ZONE_ORDER)
            or set(binding) != set(BINDINGS)
            or not all(_digest(binding[k]) for k in ("weight_sha256", "neural_version", "split_hash"))
            or any(binding[k] != identity.get(k) for k in BINDINGS)
            or not isinstance(checkpoint, str)
            or not re.fullmatch(r"[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.pt", checkpoint)
            or not isinstance(scenes, list) or not scenes
            or not all(isinstance(s, str) and re.fullmatch(r"train-\d{6}", s) for s in scenes)
            or scenes != sorted(set(scenes))
            or not isinstance(shards, dict) or set(shards) != set(scenes)
            or not all(map(_digest, shards.values()))):
        raise ValueError("校准配置与权重、推理条件、区域顺序或训练校准场景不兼容")
    gains = np.asarray(profile["gains"], dtype=np.float64)
    if gains.shape != (len(ZONE_ORDER),) or not np.isfinite(gains).all():
        raise ValueError("校准配置必须包含四个有限增益")
    return gains


def profiles(project):
    """Read the repository's explicit, SHA-addressed calibration profiles."""
    for path in sorted((Path(project) / "configs/calibration").glob("*.json")):
        if path.resolve() != path.absolute():
            raise ValueError("校准配置不可通过符号链接读取")
        profile = json.loads(path.read_text())
        binding = profile["binding"]
        validate_calibration(profile, binding)
        if path.stem != binding["weight_sha256"]:
            raise ValueError("校准配置文件名必须匹配权重摘要")
        yield profile


def matching_profile(project, identity):
    return next((profile for profile in profiles(project)
                 if all(profile["binding"][key] == identity.get(key) for key in BINDINGS)), None)
