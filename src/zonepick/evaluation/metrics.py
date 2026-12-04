"""公平评价指标集合。

所有函数为零新依赖（numpy），输入均为单声道 [N]。
口径冻结：指标函数有独立单元测试（合成已知信号验证数值），避免评分口径漂移。
"""

import warnings

import numpy as np

from zonepick.evaluation import si_sdr


def _vectors(estimate, target):
    e = np.asarray(estimate, dtype=float)
    t = np.asarray(target, dtype=float)
    if e.shape != t.shape or t.ndim != 1 or not t.size:
        raise ValueError("指标需要同长非空单通道")
    if not np.isfinite(e).all() or not np.isfinite(t).all():
        raise ValueError("指标输入须为有限值")
    return e, t


def _db(numerator, denominator):
    """返回 10log10(num/den)；定义不清时返回 None。"""
    if min(numerator, denominator) <= 0:
        return None
    return float(10 * (np.log10(numerator) - np.log10(denominator)))


def sd_sir_sar(estimate, target, interference):
    """BSS-Eval 风格分解：SDR / SIR / SAR（dB）。

    分解 e = s_target + e_interf + e_artif：
    - s_target：e 在目标方向上的投影；
    - e_interf：残差在（与目标正交化后的）干扰方向上的投影；
    - e_artif：剩余伪影。
    SDR 衡量总体失真，SIR 衡量残余干扰，SAR 衡量伪影/音乐噪声。
    """
    e, t = _vectors(estimate, target)
    i = np.asarray(interference, dtype=float)
    if i.shape != t.shape or not np.isfinite(i).all():
        raise ValueError("干扰参考须与目标同长且有限")
    power_t = np.dot(t, t)
    if power_t <= 0:
        return {"sdr_db": None, "sir_db": None, "sar_db": None}
    target_proj = (np.dot(e, t) / power_t) * t
    residual = e - target_proj
    # 将干扰正交化到目标子空间之外。
    interf_orth = i - (np.dot(i, t) / power_t) * t
    power_i = np.dot(interf_orth, interf_orth)
    if power_i <= 0:
        interf_proj = np.zeros_like(e)
    else:
        interf_proj = (np.dot(residual, interf_orth) / power_i) * interf_orth
    artif = residual - interf_proj
    p_target = np.dot(target_proj, target_proj)
    p_interf = np.dot(interf_proj, interf_proj)
    p_artif = np.dot(artif, artif)
    return {
        "sdr_db": _db(p_target, p_interf + p_artif),
        "sir_db": _db(p_target, p_interf),
        "sar_db": _db(p_target + p_interf, p_artif),
    }


def delta_si_sdr(estimate, target, baseline):
    """相对未增强基线的 SI-SDR 提升（dB）。"""
    out, base = si_sdr(estimate, target), si_sdr(baseline, target)
    if out is None or base is None:
        return None
    return out - base


def region_selectivity(target_response_db, interferer_response_db):
    """区域选择性（dB）：指向区内/区外的响应增益比。

    参数为算法对区内目标方向与区外干扰方向的响应增益（dB），
    由工作台用同一算法、把导向点分别指向两声源方向测得。
    """
    if target_response_db is None or interferer_response_db is None:
        return None
    return float(target_response_db - interferer_response_db)


def rtf(processing_seconds, audio_seconds):
    """实时因子：处理耗时 / 音频时长；小于 1 表示可实时。"""
    if not np.isfinite(processing_seconds) or not np.isfinite(audio_seconds) or audio_seconds <= 0:
        raise ValueError("RTF 需有限处理时长与正音频时长")
    return float(processing_seconds / audio_seconds)


def aggregate(values):
    """汇总一组数值：均值 ± 标准差（总体标准差），None 自动跳过。"""
    clean = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not clean:
        return {"mean": None, "std": None, "count": 0}
    array = np.asarray(clean)
    return {"mean": float(array.mean()), "std": float(array.std()), "count": len(clean)}


def evaluate_all(estimate, target, baseline, interference, processing_seconds, audio_seconds):
    """计算单个算法的完整指标字典。"""
    e, t = _vectors(estimate, target)
    scores = {
        "si_sdr_db": si_sdr(e, t),
        "delta_si_sdr_db": delta_si_sdr(e, t, baseline),
    }
    scores.update(sd_sir_sar(e, t, interference))
    scores["rtf"] = rtf(processing_seconds, audio_seconds)
    return scores


OPTIONAL_METRICS = ("stoi", "pesq")


def perceptual_scores(metrics, target, estimate, rate, *, on_metric=None):
    """分别登记每个感知指标的结果，保留未计算与不可评分的区别。"""
    result = {}
    for name in metrics:
        if on_metric:
            on_metric(name)
        value = None
        if estimate is None:
            status = "failed"
        elif not target.any() or not estimate.any():
            status = "not_applicable"
        else:
            try:
                if name == "stoi":
                    from pystoi import stoi
                    with warnings.catch_warnings():
                        warnings.filterwarnings("error", message="Not enough STFT frames", category=RuntimeWarning)
                        value = float(stoi(target, estimate, rate))
                else:
                    from pesq import pesq
                    value = float(pesq(rate, target, estimate, "wb"))
                if not np.isfinite(value):
                    raise ValueError("Nonfinite perceptual score")
                status = "ok"
            except (ValueError, RuntimeError, RuntimeWarning, ArithmeticError) as error:
                result[f"{name}_error"] = type(error).__name__
                value, status = None, "failed"
        result.update({name: value, f"{name}_status": status})
    return result


AMPLITUDE_PROTOCOL = "zone-amplitude-v1"


def amplitude_diagnostics(estimate, target, *, active=True, playback_gain=0.25, epsilon=1e-10):
    """逐区幅度诊断。投影与比值去直流，浮点峰值及空区功率保留直流。"""
    output, reference = _vectors(estimate, target)
    prediction = output - output.mean()
    centered = reference - reference.mean()
    target_power = float(np.mean(centered**2))
    valid = bool(active and target_power > epsilon)
    result = dict(valid_target=valid, peak=float(np.max(np.abs(output))),
                  clip_fraction=float(np.mean(np.abs(output * playback_gain) > 1)),
                  empty_power=float(np.mean(output**2)) if not active else None,
                  signed_gain=None, rms_ratio=None, gain_error_db=None,
                  polarity_reversed=None, snr_db=None, sd_sdr_db=None)
    if valid:
        gain = float(np.mean(prediction * centered) / target_power)
        rms_ratio = float(np.sqrt(np.mean(prediction**2) / target_power))
        noise = float(np.mean((prediction - centered)**2))
        result.update(signed_gain=gain, rms_ratio=rms_ratio, polarity_reversed=gain < 0,
                      gain_error_db=20 * np.log10(max(rms_ratio, np.sqrt(epsilon))),
                      snr_db=10 * np.log10((target_power + epsilon) / (noise + epsilon)),
                      sd_sdr_db=10 * np.log10((gain**2 * target_power + epsilon) / (noise + epsilon)))
    return result


# Optional fields preserve the frozen base results. The input mixture SNR already
# occupies snr_db in historical rows.
AMPLITUDE_FIELDS = {
    "rms_ratio": "rms_ratio", "rms_error": "gain_error_db",
    "signed_gain": "signed_gain", "projection_error": "signed_gain",
    "polarity_reversed": "polarity_reversed", "output_snr_db": "snr_db",
    "sd_sdr_db": "sd_sdr_db", "output_peak": "peak", "clip_fraction": "clip_fraction",
}


def amplitude_scores(metrics, target, estimate):
    keys = [key for key in metrics if key in AMPLITUDE_FIELDS]
    if not keys:
        return {}
    measures = amplitude_diagnostics(estimate, target, active=bool(np.any(target))) if estimate is not None else {}
    output = {}
    for key in keys:
        value = measures.get(AMPLITUDE_FIELDS[key])
        if value is not None:
            value = float(value)
            if key == "projection_error":
                value = abs(value - 1)
            if key == "rms_error":
                value = abs(value)
        output[key] = value
        output[key + "_status"] = ("failed" if estimate is None else
                                   "not_applicable" if value is None else "ok")
    return output
