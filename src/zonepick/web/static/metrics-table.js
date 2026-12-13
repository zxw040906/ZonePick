import {$,esc,options,note} from './ui.js';
import {metrics,metricInfo,metricLabels,summaryMetric} from './evaluation-metrics.js';

const storage='zonepick.core.v1';
const defaults={keys:['si_sdri_db','si_sdr_db','empty_power','rtf'],precision:'auto'};
function preferences(){
  try{
    const value=JSON.parse(localStorage.getItem(storage));
    if(value?.keys?.length===4&&value.keys.every(key=>Object.hasOwn(metricLabels,key))&&
      ['auto','2','3','4','6','8'].includes(value.precision))return value;
  }catch{}
  return defaults;
}
async function copy(value,output){
  output.textContent=value;
  try{await navigator.clipboard.writeText(value);output.textContent='已复制 · '+value}
  catch{output.textContent='请手动复制 · '+value}
}
export function coreMetrics(host,row){
  if(!row){host.innerHTML=note('此算法暂无汇总');return}
  const {keys,precision}=preferences();
  host.innerHTML=`<div class="metric-cards">${keys.map(key=>{
    const {category,direction}=metricInfo(key);
    const digits=precision==='auto'?(key.endsWith('_db')?2:key==='rtf'?5:4):Number(precision);
    const raw=key==='rtf'&&row.timing_status&&row.timing_status!=='measured'?null:row[key];
    return `<button type="button" data-key="${key}" title="${esc(raw??'无有效值')}" ${raw==null?'disabled':''}>
      <small>${esc(category)} · ${esc(direction)}</small>
      <strong>${esc(summaryMetric(row,key,digits))}</strong>${esc(metricLabels[key])}</button>`;
  }).join('')}</div>
  <output aria-live="polite"></output>
  <details><summary>自定义核心指标</summary><div class="toolbar">
  ${keys.map((key,i)=>`<label>位置 ${i+1}<select data-slot>${options(metrics,key)}</select></label>`).join('')}
  <label>小数位<select data-digits>${options([['auto','自动'],2,3,4,6,8],precision)}</select></label>
  <button data-save-core>保存显示方案</button></div></details>`;
  host.onclick=event=>{
    const button=event.target.closest('button');if(!button)return;
    if(button.hasAttribute('data-save-core')){
      const keys=[...host.querySelectorAll('[data-slot]')].map(el=>el.value);
      if(new Set(keys).size!==keys.length){$('output',host).textContent='请选择四个不同的指标';return}
      localStorage.setItem(storage,JSON.stringify({keys,precision:$('[data-digits]',host).value}));
      coreMetrics(host,row);
      $('output',host).textContent='显示方案已保存';
    }else if(button.dataset.key)copy(String(row[button.dataset.key]),$('output',host));
  };
}

export function rowInspector(host,raw,fields){
  const wrap=$('.table-wrap',host);
  if(!wrap)return;
  wrap.tabIndex=0;
  wrap.insertAdjacentHTML('beforebegin','<div class="row"><button data-expand>全屏</button><button data-page-copy>复制本页 JSON</button><small>点击数值查看并复制原始精度</small></div><output aria-live="polite"></output>');
  const output=$('output',host);
  $('thead tr',wrap).insertAdjacentHTML('beforeend','<th>原始记录</th>');
  wrap.querySelectorAll('tbody tr').forEach((tr,i)=>{
    const row=raw[i];
    [...tr.cells].forEach((cell,j)=>{
      const value=row[fields[j][0]];
      if(value==null||value===''||!Number.isFinite(Number(value)))return;
      const button=document.createElement('button');
      button.type='button';button.textContent=cell.textContent;button.title=String(value);
      button.onclick=()=>copy(String(value),output);
      cell.replaceChildren(button);
    });
    const button=document.createElement('button');button.textContent='复制行';
    button.onclick=()=>copy(JSON.stringify(row),output);
    tr.insertCell().append(button);
  });
  $('[data-page-copy]',host).onclick=()=>copy(JSON.stringify(raw),output);
  const expand=$('[data-expand]',host);
  if(!host.requestFullscreen)expand.hidden=true;
  expand.onclick=async()=>{
    try{if(document.fullscreenElement)await document.exitFullscreen();else await host.requestFullscreen()}
    catch{output.textContent='浏览器未允许全屏'}
  };
  host.onfullscreenchange=()=>{expand.textContent=document.fullscreenElement?'退出全屏':'全屏'};
}
