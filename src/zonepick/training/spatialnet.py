"""将 ZonePick 多通道波形和固定四区输出接入 NBSS SpatialNet 主干。"""

import torch
from torch import nn

from .nbss.spatialnet import SpatialNet


UPSTREAM = "cc42fc8ad2e6642c09b8f4169a85b4766dc22b7e"
FFT_SIZE = 512
HOP_SIZE = 256
LOSS_EPSILON = 1e-10
ARCHITECTURE = dict(
    dim_output=8,
    num_layers=8,
    dim_hidden=96,
    dim_ffn=192,
    num_heads=4,
    dim_squeeze=8,
    encoder_kernel_size=5,
    num_freqs=257,
    kernel_size=[5, 3],
    conv_groups=[8, 8],
    full_share=0,
    dropout=[0, 0, 0],
    norms=["LN", "LN", "GN", "LN", "LN", "LN"],
)


class SpatialNetSmall(nn.Module):
    def __init__(self, mic_count=8, **parameters):
        super().__init__()
        if mic_count not in (8, 6):
            raise ValueError("SpatialNet-small requires the 8-MIC or 6-MIC layout")
        from zonepick.training.components import spatial_options

        self.mic_count = mic_count
        self.network = SpatialNet(dim_input=2 * mic_count,
                                  **(ARCHITECTURE | spatial_options("spatialnet_small", parameters)))
        self.register_buffer("window", torch.hann_window(FFT_SIZE), persistent=False)

    def analysis(self, waveform):
        """对应论文第二节，将 [B,C,N] 波形变换为 [B,C,F,T] 单边复数频谱。"""
        batch, channels, samples = waveform.shape
        flat_waveform = waveform.reshape(batch * channels, samples).float()
        # 反射填充需要输入长于半个分析窗，短片段使用零填充。
        pad_mode = "reflect" if samples > FFT_SIZE // 2 else "constant"
        with torch.autocast(waveform.device.type, enabled=False):
            spectrum = torch.stft(
                flat_waveform, FFT_SIZE, HOP_SIZE,
                window=self.window, return_complex=True, pad_mode=pad_mode,
            )
        return spectrum.reshape(batch, channels, *spectrum.shape[1:])

    def synthesis(self, spectrum, length):
        batch, channels, frequencies, frames = spectrum.shape
        flat_spectrum = spectrum.reshape(batch * channels, frequencies, frames)
        with torch.autocast(spectrum.device.type, enabled=False):
            waveform = torch.istft(
                flat_spectrum, FFT_SIZE, HOP_SIZE, window=self.window, length=length,
            )
        return waveform.reshape(batch, channels, length)

    def forward(self, waveform):
        if waveform.ndim != 3 or waveform.shape[1] != self.mic_count:
            raise ValueError(f"Expected [B, {self.mic_count}, N] waveforms")
        bins = self.analysis(waveform)
        # 所有通道共用 M0 的逐频时间均值，保留通道间幅度比例和相位差。
        scale = bins[:, :1].abs().mean(dim=-1, keepdim=True) + 1e-6
        features = torch.view_as_real((bins / scale).permute(0, 2, 3, 1)).flatten(-2)
        # 对应论文图 1(a)。输入按通道交错排列实部与虚部，输出遵循 FL、FR、RL、RR。
        prediction = self.network(features).float().unflatten(-1, (4, 2)).contiguous()
        bins = torch.view_as_complex(prediction).permute(0, 3, 1, 2) * scale
        return self.synthesis(bins, waveform.shape[-1])


def fixed_zone_loss(estimate, reference, l1_weight=0.1):
    """对活跃区取平均负 SI-SDR，并加上重建误差与空区输出能量。"""
    total, _ = fixed_zone_loss_components(estimate, reference, l1_weight)
    return total


def fixed_zone_loss_components(estimate, reference, l1_weight):
    """共用同一组损失张量，便于按训练日志频率记录各项。"""
    estimate, reference = estimate.float(), reference.float()
    target = reference - reference.mean(dim=-1, keepdim=True)
    prediction = estimate - estimate.mean(dim=-1, keepdim=True)
    target_power = target.square().mean(dim=-1)
    active = target_power > LOSS_EPSILON
    cross_power = (prediction * target).mean(dim=-1, keepdim=True)
    projected_target = cross_power * target / target_power[..., None].clamp_min(LOSS_EPSILON)
    residual = prediction - projected_target
    projected_power = projected_target.square().mean(dim=-1)
    residual_power = residual.square().mean(dim=-1)
    scores = 10 * torch.log10(
        (projected_power + LOSS_EPSILON) / (residual_power + LOSS_EPSILON)
    )
    active_loss = -(scores * active).sum() / active.sum().clamp_min(1)

    inactive = ~active
    output_power = estimate.square().mean(dim=-1)
    empty_zone_loss = (output_power * inactive).sum() / inactive.sum().clamp_min(1)
    reconstruction_loss = (estimate - reference).abs().mean()
    weighted = l1_weight * reconstruction_loss
    return active_loss + weighted + empty_zone_loss, dict(
        negative_si_sdr=active_loss, reconstruction_l1=reconstruction_loss,
        weighted_l1=weighted, empty_zone_loss=empty_zone_loss,
    )
