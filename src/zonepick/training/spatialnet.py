"""ZonePick waveform and fixed-zone adapter to the NBSS SpatialNet backbone."""

import torch
from torch import nn

from .nbss.spatialnet import SpatialNet


UPSTREAM = "cc42fc8ad2e6642c09b8f4169a85b4766dc22b7e"
ARCHITECTURE = dict(dim_input=16, dim_output=8, num_layers=8, dim_hidden=96, dim_ffn=192,
                    num_heads=4, dim_squeeze=8, encoder_kernel_size=5, num_freqs=257,
                    kernel_size=[5, 3], conv_groups=[8, 8], full_share=0,
                    dropout=[0, 0, 0], norms=["LN", "LN", "GN", "LN", "LN", "LN"])


class SpatialNetSmall(nn.Module):
    def __init__(self, mic_count=8):
        super().__init__()
        if mic_count != 8:
            raise ValueError("SpatialNet-small currently requires the 8-MIC layout")
        self.network = SpatialNet(**ARCHITECTURE)
        self.register_buffer("window", torch.hann_window(512), persistent=False)

    def analysis(self, waveform):
        """Section II: [B,C,N] to one-sided complex [B,C,F,T]."""
        b, c, n = waveform.shape
        with torch.autocast(waveform.device.type, enabled=False):
            bins = torch.stft(waveform.reshape(b*c, n).float(), 512, 256,
                              window=self.window, return_complex=True, pad_mode="reflect" if n > 256 else "constant")
        return bins.reshape(b, c, *bins.shape[1:])

    def synthesis(self, bins, length):
        b, c, f, t = bins.shape
        with torch.autocast(bins.device.type, enabled=False):
            wave = torch.istft(bins.reshape(b*c, f, t), 512, 256,
                               window=self.window, length=length)
        return wave.reshape(b, c, length)

    def forward(self, waveform):
        if waveform.ndim != 3 or waveform.shape[1] != 8:
            raise ValueError("Expected [B, 8, N] waveforms")
        bins = self.analysis(waveform)
        # Shared offline frequency normalization preserves MIC ratios and phase.
        scale = bins[:, :1].abs().mean(dim=-1, keepdim=True) + 1e-6
        features = torch.view_as_real((bins / scale).permute(0, 2, 3, 1)).flatten(-2)
        # Figure 1(a): interleaved real/imaginary MIC inputs, four ordered outputs.
        prediction = self.network(features).float().unflatten(-1, (4, 2)).contiguous()
        bins = torch.view_as_complex(prediction).permute(0, 3, 1, 2) * scale
        return self.synthesis(bins, waveform.shape[-1])


def fixed_zone_loss(estimate, reference):
    """Mean negative SI-SDR over active targets, plus scale-sensitive terms."""
    estimate, reference = estimate.float(), reference.float()
    target = reference - reference.mean(dim=-1, keepdim=True)
    prediction = estimate - estimate.mean(dim=-1, keepdim=True)
    energy = target.square().mean(dim=-1)
    active = energy > 1e-10
    projection = (prediction * target).mean(dim=-1, keepdim=True) * target / energy[..., None].clamp_min(1e-10)
    ratio = (projection.square().mean(dim=-1) + 1e-10) / ((prediction-projection).square().mean(dim=-1) + 1e-10)
    scores = 10 * torch.log10(ratio)
    inactive = ~active
    loss = -(scores * active).sum()/active.sum().clamp_min(1)
    empty = (estimate.square().mean(dim=-1) * inactive).sum()/inactive.sum().clamp_min(1)
    return loss + .1 * (estimate-reference).abs().mean() + empty
