import {num} from './ui.js';

export const baseMetrics = [
  ['si_sdr_db','SI-SDR (dB)'],['si_sdri_db','SI-SDRi (dB)'],['empty_power','空区功率'],
  ['rtf','完整算法 RTF（CPU）'],['target_gain','目标联合投影系数'],['multi_sir_db','多参考 SIR (dB)'],
];
export const optionalMetrics = [
  ['stoi','STOI'],['pesq_wb','PESQ-WB'],['rms_ratio','RMS 比值'],
  ['rms_error','RMS 幅度偏差 (dB)'],['signed_gain','有符号投影系数'],['projection_error','|α−1|'],
  ['polarity_reversed','极性反转率'],['output_snr_db','输出 SNR (dB)'],['sd_sdr_db','SD-SDR (dB)'],
  ['output_peak','浮点峰值'],['clip_fraction','PCM 削波比例'],
];
export const timingMetrics = [
  ['inference_rtf','推理 RTF'],['postprocess_rtf','后处理 RTF'],
  ['cache_seconds','缓存 I/O（秒）'],['metric_seconds','指标计算（秒）'],
];
export const metrics = [...baseMetrics,...optionalMetrics];
export const metricLabels = Object.fromEntries(metrics);
export const metricStates = {missing:'未评测', not_applicable:'不适用', failed:'计算失败'};
export const timingLabels = {
  measured:'实测',
  legacy_unverified:'历史计时待核实',
  postprocess_only:'缓存派生，仅记录后处理',
  cache_only:'复用缓存，无完整计时',
  unmeasured:'无完整计时',
};

export function displayMetric(key, value) {
  if (value == null || value === '') return '—';
  if (key === 'polarity_reversed' || key === 'clip_fraction')
    return new Intl.NumberFormat('zh-CN',{style:'percent',maximumFractionDigits:6}).format(value);
  return Number(value)!==0 && Math.abs(value)<0.0001 ? Number(value).toExponential(3) : num(value,4);
}

export function summaryMetric(row,key) {
  if (row[key]!=null) return displayMetric(key,row[key]);
  if (key==='rtf') return timingLabels[row.timing_status] || timingLabels.unmeasured;
  if (row[key+'_failed']) return `计算失败（${row[key+'_failed']}）`;
  if (row[key+'_not_applicable'] && !row[key+'_missing']) return metricStates.not_applicable;
  return Object.hasOwn(row,key+'_missing') || !Object.hasOwn(row,key) ? metricStates.missing : '无有效样本';
}
