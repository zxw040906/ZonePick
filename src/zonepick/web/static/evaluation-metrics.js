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

export function displayMetric(key, value, digits = 4) {
  if (value == null || String(value).trim()==='' || !Number.isFinite(Number(value))) return '—';
  const percent=key==='polarity_reversed'||key==='clip_fraction';
  const magnitude=Math.abs(Number(value))*(percent?100:1);
  if(magnitude>0 && magnitude<10**-(percent?6:digits))
    return (Number(value)*(percent?100:1)).toExponential(Math.max(1,digits-1))+(percent?'%':'');
  if (key === 'polarity_reversed' || key === 'clip_fraction')
    return new Intl.NumberFormat('zh-CN',{style:'percent',maximumFractionDigits:6}).format(value);
  return num(value,digits);
}

// Compact readouts have no decimal selector. Preserve true zero and meaningful tiny powers.
export function monitorPower(value) {
  if ((typeof value!=='number' && typeof value!=='string') || !String(value).trim()) return '—';
  const power=Number(value);
  if (!Number.isFinite(power)) return '—';
  if (power===0) return '0';
  return Math.abs(power)<0.001 ? power.toExponential(2) : num(power,6);
}

export function summaryMetric(row,key,digits) {
  if(key==='rtf'&&row.timing_status&&row.timing_status!=='measured')return timingLabels[row.timing_status]||timingLabels.unmeasured;
  if (row[key]!=null) return displayMetric(key,row[key],digits);
  if (key==='rtf') return timingLabels[row.timing_status] || timingLabels.unmeasured;
  if (row[key+'_failed']) return `计算失败（${row[key+'_failed']}）`;
  if (row[key+'_not_applicable'] && !row[key+'_missing']) return metricStates.not_applicable;
  return Object.hasOwn(row,key+'_missing') || !Object.hasOwn(row,key) ? metricStates.missing : '无有效样本';
}

export const targets={target_gain:1,signed_gain:1,rms_ratio:1,polarity_reversed:0,rms_error:0,projection_error:0};
const families={
  '语音分离':['si_sdr_db','si_sdri_db','multi_sir_db','output_snr_db','sd_sdr_db'],
  '语音质量':['stoi','pesq_wb'],
  '区域拾音':['empty_power','target_gain'],
  '信号保真':['rms_ratio','rms_error','signed_gain','projection_error','polarity_reversed','output_peak','clip_fraction'],
  '计算效率':['rtf',...timingMetrics.map(([key])=>key)]
};
export function metricInfo(key){
  const category=Object.keys(families).find(group=>families[group].includes(key));
  const direction=Object.hasOwn(targets,key)?'接近 '+targets[key]:
    key==='output_peak'||!category?'诊断值':
    category==='计算效率'||['empty_power','clip_fraction'].includes(key)?'越低越好':'越高越好';
  return {category,direction};
}
