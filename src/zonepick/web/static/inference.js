import {outputLabel} from './calibration.js';
import {esc} from './ui.js';

export function inferenceFlow(network, module) {
  const stages=['输入',network||'主体网络',module,'四区输出'].filter(Boolean);
  return `<ol class="inference-flow" aria-label="推理流程">${stages.map(stage=>`<li>${esc(stage)}</li>`).join('')}</ol>`;
}

export function variantName(variant) {
  if (variant.operation==='ablate') return '消融内置固定增益';
  const name=outputLabel(variant.output_mode);
  return variant.operation==='replace'?'替换内置固定增益 · '+name:'附加 · '+name;
}
