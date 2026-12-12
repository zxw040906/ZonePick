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


def profiles(project, local=None):
    """Read the repository's explicit, SHA-addressed calibration profiles."""
    paths = list((Path(project) / "configs/calibration").glob("*.json"))
    if local is not None:
        paths.extend((Path(local) / ".calibration").glob("*.json"))
    seen = set()
    for path in sorted(paths):
        if path.resolve() != path.absolute():
            raise ValueError("校准配置不可通过符号链接读取")
        profile = json.loads(path.read_text())
        binding = profile["binding"]
        validate_calibration(profile, binding)
        identifier = profile_id(profile)
        if path.stem not in (binding["weight_sha256"], identifier):
            raise ValueError("校准配置文件名必须匹配权重摘要")
        if identifier not in seen:
            seen.add(identifier)
            yield profile


def matching_profile(project, identity, selected=None, local=None):
    return next((profile for profile in profiles(project, local)
                 if (selected is None or profile_id(profile) == selected)
                 and all(profile["binding"][key] == identity.get(key) for key in BINDINGS)), None)


def adaptive_gains(m0, output):
    """Ridge in unit-RMS coordinates using only public M0 and raw outputs."""
    y = m0.astype(np.float64)
    y -= y.mean()
    x = output.astype(np.float64)
    x -= x.mean(axis=1, keepdims=True)
    rms = np.sqrt(np.mean(x*x, axis=1))
    eligible = rms > max(1e-8, 0.01 * rms.max())
    coef = np.zeros(len(rms))
    if not eligible.any():
        return coef, dict(eligible=0, condition=None, clipped=0)
    u = x[eligible] / rms[eligible, None]
    gram = u @ u.T / y.size
    system = gram + 0.01 * np.eye(len(gram))
    gain = np.linalg.solve(system, u @ y / y.size) / rms[eligible]
    coef[eligible] = np.clip(gain, -1, 1)
    return coef, dict(eligible=int(eligible.sum()), condition=float(np.linalg.cond(system)),
                      clipped=int((np.abs(gain) > 1).sum()))


ADAPTIVE = "adaptive-m0-ridge-v1"
OUTPUT_MODES = {
    "deployment": "模型部署输出", "raw": "网络原始输出", "fixed": "匹配的固定分区增益",
    "frozen": "统一冻结增益对照", "adaptive_m0": "M0 自适应",
}


def profile_id(profile):
    from hashlib import sha256

    return sha256(json.dumps(profile, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def compatible_frozen(profile, identity):
    """An explicit experiment may hold gain fixed while the weight changes."""
    binding = profile["binding"]
    validate_calibration(profile, binding)
    if any(binding[k] != identity.get(k) for k in BINDINGS if k != "weight_sha256"):
        raise ValueError("冻结增益来源与本次模型结构、前向版本或数据协议不兼容")


def resolve_output(project, identity, state, mode="deployment", source=None, *, local=None):
    if mode not in OUTPUT_MODES:
        raise ValueError("未知输出策略")
    if mode == "raw":
        return {}
    if mode == "deployment":
        embedded = state.get("training_calibration")
        if not embedded:
            return {}
        compatible_frozen(embedded, identity)
        return {"output_processing": dict(algorithm=ALGORITHM, profile=embedded)}
    if mode == "fixed":
        profile = matching_profile(project, identity, source, local)
        if not profile:
            raise ValueError("所选模型缺少相同权重及推理条件绑定的固定增益")
        return {"postprocess": profile}
    if mode == "frozen":
        profile = next((p for p in profiles(project, local) if profile_id(p) == source), None)
        if profile is None:
            raise ValueError("统一冻结增益必须明确选择已登记配置")
        compatible_frozen(profile, identity)
        return {"output_processing": dict(algorithm=ALGORITHM, profile=profile)}
    if "M0" not in identity["channel_ids"] or identity["reference"] != "physical-M0-reverberant-v1":
        raise ValueError("M0 自适应需要物理 M0 观测及其源图像参考协议")
    return {"output_processing": dict(algorithm=ADAPTIVE, parameters=dict(
        ridge=0.01, relative_rms_floor=0.01, absolute_rms_floor=1e-8, gain_cap=1, channel="M0"))}


def process_output(output, processing, m0=None):
    if not processing:
        return output
    if processing["algorithm"] == ALGORITHM:
        return apply_zone_gains(output, processing["profile"]["gains"])
    if processing["algorithm"] == ADAPTIVE and m0 is not None:
        return apply_zone_gains(output, adaptive_gains(m0, output)[0])
    raise ValueError("输出处理不可用或缺少 M0 观测")


def training_gains(profile, model, dataset, source_sha256=None):
    if profile is None:
        return None
    binding = profile["binding"]
    gains = validate_calibration(profile, binding)
    if (binding["model"] != model or binding["dataset"] != dataset["dataset_version"]
            or binding["split_hash"] != dataset["split_hash"]
            or binding["sample_rate"] != dataset["sample_rate"]
            or binding["reference"] != dataset["evaluation_protocol"]
            or (source_sha256 is not None and source_sha256 != binding["weight_sha256"])):
        raise ValueError("训练内固定增益与预训练权重、模型或数据不兼容")
    return gains


def multiply_training(output, frozen):
    return output if frozen is None else output.float() * frozen
