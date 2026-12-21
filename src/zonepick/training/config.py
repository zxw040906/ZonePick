"""训练命令和工作台共用的参数合同。"""
from dataclasses import asdict, dataclass, fields
from datetime import datetime
import math
import json
import re
from uuid import uuid4
from zoneinfo import ZoneInfo

from zonepick.training.components import optimizer_options, spatial_options, validate_components

TIMEZONE = "Asia/Hong_Kong"
MODELS = {"neural_baseline_v0": (8, 6, 4, 3, 2), "spatialnet_small": (8, 6)}
SPATIALNET_RANDOM_INITIALIZATION = "spatialnet-shared-layers-first-v1"


def step_budget(steps, epochs, steps_per_epoch, batch_size, *, epoch=0, consumed=0):
    if epochs is None:
        return steps
    remaining = (epochs - epoch) * steps_per_epoch - consumed // batch_size
    if remaining <= 0:
        raise ValueError("检查点已达到累计 Epoch 上限")
    return min(steps, remaining)


def run_name(model, mic, dataset, budget):
    stamp = datetime.now(ZoneInfo(TIMEZONE)).strftime("%Y-%m-%d_%H%M%S")
    display = {"spatialnet_small": "SpatialNet-small", "neural_baseline_v0": "CNN"}.get(model, model)
    name = re.sub(r"[^A-Za-z0-9_-]", "-", dataset)[:40]
    return f"{stamp}_{display}_{mic}MIC_{name}_{budget}_{uuid4().hex[:8]}"


@dataclass(frozen=True)
class TrainingConfig:
    dataset: str
    model_name: str = "neural_baseline_v0"
    mic_count: int = 8
    batch_size: int = 2
    steps: int = 12
    epochs: int | None = None
    lr: float = 0.001
    lr_decay: float | None = None
    crop_seconds: float | None = None
    workers: int = 0
    seed: int = 42
    device: str = "cpu"
    amp: bool = False
    validation_interval: int | None = None
    validation_samples: int | None = None
    validate_initial: bool = False
    time_budget: float | None = None
    resume: str | None = None
    warm_start: str | None = None
    source_sha256: str | None = None
    l1_weight: float = 0.1
    keep_recent: int = 0
    keep_every: int | None = None

    width: int = 16
    spatial_parameters: dict | None = None
    loss: list | None = None
    optimizer: str | None = None
    optimizer_parameters: dict | None = None
    scheduler: str = "exponential"
    gradient_clip: float = 5.0
    training_calibration: dict | None = None

    def architecture(self):
        return (dict(name=self.model_name, mic_count=self.mic_count, **spatial_options(self.model_name, self.spatial_parameters))
                if self.model_name == "spatialnet_small"
                else dict(mic_count=self.mic_count, width=self.width))

    @classmethod
    def parse(cls, payload):
        if not isinstance(payload, dict) or payload.keys() - {field.name for field in fields(cls)}:
            raise ValueError("训练配置含未知字段")
        if "spatial_parameters" in payload:
            payload = payload | {"spatial_parameters": spatial_options(
                payload.get("model_name", "neural_baseline_v0"), payload["spatial_parameters"]) or None}
        if "optimizer_parameters" in payload:
            payload = payload | {"optimizer_parameters": optimizer_options(payload["optimizer_parameters"]) or None}
        config = cls(**payload)
        config.validate()
        return config

    def validate(self):
        if not isinstance(self.dataset, str) or not self.dataset.strip():
            raise ValueError("请选择数据集")
        if self.model_name not in MODELS or self.mic_count not in MODELS[self.model_name]:
            raise ValueError("模型与 MIC 配置不兼容")
        for name in ("batch_size", "steps", "epochs", "workers", "seed", "validation_interval",
                     "validation_samples", "keep_recent", "keep_every"):
            value = getattr(self, name)
            minimum = 0 if name in ("workers", "seed", "keep_recent") else 1
            optional = name in ("epochs", "validation_interval", "validation_samples", "keep_every")
            if value is None and optional:
                continue
            if type(value) is not int or value < minimum or (name == "seed" and value >= 2**32):
                raise ValueError(f"无效的整数参数 {name}")
        for name in ("lr", "lr_decay", "crop_seconds", "time_budget"):
            value = getattr(self, name)
            if value is None and name != "lr":
                continue
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"无效的数值参数 {name}")
        if self.lr_decay is not None and self.lr_decay > 1:
            raise ValueError("学习率衰减系数须在 (0, 1] 内")
        if not isinstance(self.device, str) or not self.device:
            raise ValueError("无效设备")
        if type(self.amp) is not bool or type(self.validate_initial) is not bool:
            raise ValueError("无效开关")
        if self.amp and not self.device.startswith("cuda"):
            raise ValueError("AMP 需要 CUDA")
        if not isinstance(self.l1_weight, (int, float)) or isinstance(self.l1_weight, bool) or not math.isfinite(self.l1_weight) or self.l1_weight < 0:
            raise ValueError("L1 权重须为有限非负数")
        spatial_options(self.model_name, self.spatial_parameters)
        optimizer_options(self.optimizer_parameters)
        validate_components(self.model_name, self.width, self.loss, self.optimizer, self.scheduler, self.gradient_clip)
        if self.scheduler == "constant" and self.lr_decay not in (1, None):
            raise ValueError("固定学习率不使用衰减系数")
        for source in (self.resume, self.warm_start):
            if source is not None and (not isinstance(source, str) or not source):
                raise ValueError("无效检查点")
        if self.resume and self.warm_start:
            raise ValueError("预训练初始化与断点续训只能选择一种")
        if self.training_calibration is not None:
            from zonepick.calibration import validate_calibration

            if not isinstance(self.training_calibration, dict) or not (self.resume or self.warm_start):
                raise ValueError("训练内固定增益需要已登记的预训练来源或同配置续训")
            try:
                validate_calibration(self.training_calibration, self.training_calibration["binding"])
            except (TypeError, KeyError) as error:
                raise ValueError("无效的训练内固定增益配置") from error
        if self.warm_start and not self.source_sha256:
            raise ValueError("请选择含 SHA-256 的预训练检查点")
        if self.source_sha256 is not None and (
            not (self.resume or self.warm_start) or not isinstance(self.source_sha256, str)
            or not re.fullmatch(r"[0-9a-f]{64}", self.source_sha256)
        ):
            raise ValueError("无效检查点摘要")

    def kwargs(self):
        values = asdict(self)
        del values["dataset"]
        return values

    def argv(self):
        args = ["train", self.dataset]
        for name, value in self.kwargs().items():
            flag = "--model" if name == "model_name" else "--" + name.replace("_", "-")
            if type(value) is bool:
                if value:
                    args.append(flag)
            elif value is not None:
                args.extend((flag, json.dumps(value) if name in ("loss", "spatial_parameters", "optimizer_parameters", "training_calibration") else str(value)))
        return args


def add_train_arguments(parser):
    defaults = TrainingConfig("")
    parser.add_argument("dataset")
    parser.add_argument("--model", dest="model_name", choices=MODELS, default=defaults.model_name)
    for name in ("mic_count", "batch_size", "steps", "epochs", "workers", "seed",
                 "validation_interval", "validation_samples", "keep_recent", "keep_every"):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(defaults, name),
                            help={"steps": "本次新增优化步数", "epochs": "累计 Epoch 上限"}.get(name))
    for name in ("lr", "lr_decay", "crop_seconds", "time_budget", "l1_weight"):
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(defaults, name))
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument("--resume")
    parser.add_argument("--warm-start")
    parser.add_argument("--source-sha256")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--validate-initial", action="store_true")
    parser.add_argument("--width", type=int, default=defaults.width)
    parser.add_argument("--loss", type=json.loads)
    parser.add_argument("--spatial-parameters", type=json.loads)
    parser.add_argument("--training-calibration", type=json.loads)
    parser.add_argument("--optimizer")
    parser.add_argument("--optimizer-parameters", type=json.loads)
    parser.add_argument("--scheduler", default=defaults.scheduler)
    parser.add_argument("--gradient-clip", type=float, default=defaults.gradient_clip)
