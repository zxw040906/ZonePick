"""Explicit training component choices shared by plan validation and execution."""
from math import isfinite

LOSSES = {
    "negative_si_sdr": {"label": "Negative SI-SDR", "regions": ["active"]},
    "l1": {"label": "时域 L1", "regions": ["all", "active", "empty"]},
    "mse": {"label": "时域 MSE", "regions": ["all", "active", "empty"]},
    "empty_power": {"label": "空区输出能量", "regions": ["empty"]},
    "negative_snr": {"label": "Negative SNR", "regions": ["active"]},
    "negative_sd_sdr": {"label": "Negative SD-SDR", "regions": ["active"]},
}
OPTIMIZERS = {"adam": "Adam", "adamw": "AdamW"}
SCHEDULERS = {"exponential": "指数衰减", "constant": "固定学习率"}


OPTIMIZER_PARAMETERS = {
    "beta1": (0.9, 0, 1), "beta2": (0.999, 0, 1), "eps": (1e-8, 0, None),
    "weight_decay": (None, 0, None),
}


def optimizer_options(values):
    if values is None:
        return {}
    if not isinstance(values, dict) or values.keys() - OPTIMIZER_PARAMETERS.keys():
        raise ValueError("优化器配置含未知参数")
    for key, value in values.items():
        if (type(value) not in (int, float) or not isfinite(value) or value < 0
                or (key in {"beta1", "beta2"} and value >= 1) or (key == "eps" and value == 0)):
            raise ValueError(f"无效的优化器参数 {key}")
    return dict(values)


def torch_optimizer_options(values):
    values = optimizer_options(values)
    betas = (values.pop("beta1", 0.9), values.pop("beta2", 0.999))
    return dict(values, betas=betas)


SPATIAL_PARAMETERS = {
    "num_layers": (8, 1, 32), "dim_hidden": (96, 1, 512), "dim_ffn": (192, 1, 1024),
    "num_heads": (4, 1, 32), "dim_squeeze": (8, 1, 64), "encoder_kernel_size": (5, 1, 31),
    "kernel_size": ([5, 3], 1, 31), "conv_groups": ([8, 8], 1, 64),
    "dropout": ([0, 0, 0], 0, 0.95),
}


def spatial_options(model, supplied):
    if supplied is None:
        return {}
    if model != "spatialnet_small" or not isinstance(supplied, dict) or supplied.keys() - SPATIAL_PARAMETERS.keys():
        raise ValueError("SpatialNet 结构配置含未知参数")
    values = {}
    for key, (default, minimum, maximum) in SPATIAL_PARAMETERS.items():
        value = supplied.get(key, default)
        multiple = isinstance(default, list)
        if multiple and (not isinstance(value, list) or len(value) != len(default)):
            raise ValueError(f"{key} 需要 {len(default)} 个值")
        accepted = (int, float) if key == "dropout" else (int,)
        if any(type(item) not in accepted or not minimum <= item <= maximum
               for item in (value if multiple else [value])):
            raise ValueError(f"{key} 超出有效范围")
        values[key] = value
    frequency, temporal = values["conv_groups"]
    if (values["dim_hidden"] % values["num_heads"] or values["dim_hidden"] % frequency
            or values["dim_ffn"] % temporal or values["dim_squeeze"] > values["dim_hidden"]):
        raise ValueError("检查隐藏维度与 Attention 头数、卷积分组及压缩维度")
    return {key: value for key, value in values.items() if value != SPATIAL_PARAMETERS[key][0]}


def validate_components(model, width, loss, optimizer, scheduler, gradient_clip):
    if type(width) is not int or not 1 <= width <= 512 or (model == "spatialnet_small" and width != 16):
        raise ValueError("CNN 通道宽度须在 1–512；SpatialNet 不使用 CNN 通道宽度")
    if optimizer is not None and (not isinstance(optimizer, str) or optimizer not in OPTIMIZERS):
        raise ValueError("优化器不可用")
    if not isinstance(scheduler, str) or scheduler not in SCHEDULERS:
        raise ValueError("学习率调度器不可用")
    if type(gradient_clip) not in (int, float) or not isfinite(gradient_clip) or gradient_clip <= 0:
        raise ValueError("梯度裁剪须为有限正数")
    if loss is None:
        return
    if not isinstance(loss, list) or not 1 <= len(loss) <= 24:
        raise ValueError("请选择 1–24 项损失")
    positive = False
    for term in loss:
        if not isinstance(term, dict) or term.keys() != {"id", "region", "weight"}:
            raise ValueError("损失项需要 ID、区域及权重")
        name, region, weight = term["id"], term["region"], term["weight"]
        if not isinstance(name, str) or name not in LOSSES or region not in LOSSES[name]["regions"]:
            raise ValueError("损失函数与区域不匹配")
        if type(weight) not in (int, float) or not isfinite(weight) or weight < 0:
            raise ValueError("损失权重须为有限非负数")
        positive |= weight > 0
    if not positive:
        raise ValueError("至少一项损失权重须大于零")


def combined_loss(estimate, reference, terms):
    import torch
    from zonepick.training.spatialnet import LOSS_EPSILON as eps

    estimate, reference = estimate.float(), reference.float()
    target = reference - reference.mean(dim=-1, keepdim=True)
    prediction = estimate - estimate.mean(dim=-1, keepdim=True)
    power = target.square().mean(dim=-1)
    active = power > eps
    projected = (prediction * target).mean(dim=-1, keepdim=True) * target / power[..., None].clamp_min(eps)
    error = (prediction - target).square().mean(dim=-1)
    metrics = {
        "negative_si_sdr": -10 * torch.log10((projected.square().mean(dim=-1) + eps) /
                                            ((prediction - projected).square().mean(dim=-1) + eps)),
        "negative_snr": -10 * torch.log10((power + eps) / (error + eps)),
        "negative_sd_sdr": -10 * torch.log10((projected.square().mean(dim=-1) + eps) / (error + eps)),
        "l1": (estimate - reference).abs().mean(dim=-1),
        "mse": (estimate - reference).square().mean(dim=-1),
        "empty_power": estimate.square().mean(dim=-1),
    }
    masks = {"all": torch.ones_like(active), "active": active, "empty": ~active}
    result = {}
    total = estimate.new_zeros(())
    for index, term in enumerate(terms):
        name, region = term["id"], term["region"]
        mask = masks[region]
        value = (metrics[name] * mask).sum() / mask.sum().clamp_min(1)
        weighted = value * term["weight"]
        result[f"loss_{index}_{name}"] = value
        result[f"weighted_{index}_{name}"] = weighted
        total = total + weighted
    return total, result
