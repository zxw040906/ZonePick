"""训练命令和工作台共用的参数合同。"""
from dataclasses import asdict, dataclass, fields
from datetime import datetime
import math
import re
from uuid import uuid4
from zoneinfo import ZoneInfo

TIMEZONE = "Asia/Hong_Kong"
MODELS = {"neural_baseline_v0": (8, 6, 4, 3, 2), "spatialnet_small": (8,)}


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
    keep_recent: int = 0
    keep_every: int | None = None

    @classmethod
    def parse(cls, payload):
        if not isinstance(payload, dict) or payload.keys() - {field.name for field in fields(cls)}:
            raise ValueError("训练配置含未知字段")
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
        if self.resume is not None and (not isinstance(self.resume, str) or not self.resume):
            raise ValueError("无效检查点")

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
                args.extend((flag, str(value)))
        return args


def add_train_arguments(parser):
    defaults = TrainingConfig("")
    parser.add_argument("dataset")
    parser.add_argument("--model", dest="model_name", choices=MODELS, default=defaults.model_name)
    for name in ("mic_count", "batch_size", "steps", "epochs", "workers", "seed",
                 "validation_interval", "validation_samples", "keep_recent", "keep_every"):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(defaults, name),
                            help="本次新增优化步数" if name == "steps" else None)
    for name in ("lr", "lr_decay", "crop_seconds", "time_budget"):
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(defaults, name))
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument("--resume")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--validate-initial", action="store_true")
