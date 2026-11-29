"""Small waveform CNN used to verify the Benchmark training interface."""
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
