"""用于验证基准训练接口的轻量波形卷积网络。"""
from torch import nn


class NeuralBaseline(nn.Module):
    def __init__(self, mic_count, width=16):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(mic_count, width, 15, padding=7),
            nn.GELU(),
            nn.Conv1d(width, width, 15, padding=7),
            nn.GELU(),
            nn.Conv1d(width, 4, 1),
        )

    def forward(self, mixture):
        return self.layers(mixture)


def build_model(name="neural_baseline_v0", **config):
    if name == "neural_baseline_v0":
        return NeuralBaseline(**config)
    if name == "spatialnet_small":
        from .spatialnet import SpatialNetSmall
        return SpatialNetSmall(**config)
    raise ValueError(f"Unknown model: {name}")
