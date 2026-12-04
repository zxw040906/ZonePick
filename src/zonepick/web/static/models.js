import { $, api, esc, hero, note, options, post, table, uri } from './ui.js';
import { envelope } from './time-series.js';

const metricLabels = {
  si_sdr_db:'SI-SDR (dB)', si_sdri_db:'SI-SDRi (dB)', stoi:'STOI', pesq_wb:'PESQ-WB',
  output_snr_db:'SNR (dB)', sd_sdr_db:'SD-SDR (dB)', rms_error:'RMS 幅度偏差 (dB)',
  polarity_reversed:'极性反转率', empty_power:'空区功率', rtf:'CPU RTF'
};
const family = row => ({spatialnet_small:'SpatialNet-small', neural_baseline_v0:'CNN'})[row.model] || row.model;
const loss = row => Array.isArray(row.configuration?.loss)
  ? row.configuration.loss.filter(item=>item.weight>0).map(item=>`${item.weight} × ${item.id} [${item.region}]`).join(' + ')
  : row.l1_weight == null ? '' : `L1=${row.l1_weight}`;
const structure = row => {
  const spec=row.model_config || {};
  return row.model==='spatialnet_small' ? `${spec.num_layers??8} 层 / 隐藏维度 ${spec.dim_hidden??96}`
    : spec.width ? `宽度 ${spec.width}` : '';
};
const owner = row => [row.experiment_number || row.experiment_id, row.group_name || row.group_id].filter(Boolean).join(' / ');
const seriesKey = row => JSON.stringify([row.experiment_id, row.group_id, row.series_id || row.run_id || row.stage]);
const usable = row => row.exists && !row.integrity_error;
const stepLabel = row => row.step == null ? '步数未记录' : `${row.step.toLocaleString()} 步`;
const valueLabel = value => value.toLocaleString(undefined,{maximumSignificantDigits:6});
const status = row => row.integrity_error ? '摘要异常' : row.exists ? '本地可用' : '文件缺失';

export function modelLabel(row) {
  return [owner(row),family(row),stepLabel(row),row.role,loss(row)].filter(Boolean).join(' · ');
}

export function groupModels(rows) {
  const series = new Map();
  for (const row of rows) {
    const key = seriesKey(row);
    if (!series.has(key)) series.set(key,{key,row,weights:new Map()});
    const item = series.get(key);
    const weight = row.verified_sha256 || JSON.stringify([row.id,row.sha256]);
    if (!item.weights.has(weight)) item.weights.set(weight,{aliases:[],key:weight});
    item.weights.get(weight).aliases.push(row);
  }
  return [...series.values()].map(item=>({...item,weights:[...item.weights.values()]}));
}

// The original control retains the exact form value. The series control changes
// the available choices and explicitly clears the checkpoint on series changes.
export function mountModelPicker(select, rows, {empty='选择检查点', value=select.value, key=row=>row.id}={}) {
  const previous = select.parentElement.querySelector('.series-picker');
  const priorSeries=previous?.value;
  previous?.remove();
  const bySeries = groupModels(rows);
  const byValue = new Map(rows.map(row=>[String(key(row)),row]));
  const series = document.createElement('select');
  series.className='series-picker';
  series.setAttribute('aria-label','训练系列');
  series.innerHTML=options([['','选择训练系列'],...bySeries.map(item=>[item.key,
    [owner(item.row),family(item.row),loss(item.row),item.row.series_id || item.row.run_id].filter(Boolean).join(' · ')])]);
  if(bySeries.some(item=>item.key===priorSeries))series.value=priorSeries;
  select.before(series);
  const summary = document.createElement('small');
  summary.className='checkpoint-summary';
  select.parentElement.querySelector('.checkpoint-summary')?.remove();
  select.after(summary);
  function update(next) {
    const chosen=byValue.get(next);
    if(chosen)series.value=seriesKey(chosen);
    const item=bySeries.find(item=>item.key===series.value);
    select.innerHTML=options([['',empty],...(item?.weights || []).flatMap(weight=>weight.aliases.map(row=>[
      key(row),`${stepLabel(row)} · ${row.role.split(':')[0]} · ${row.sha256.slice(0,12)}`
    ]))],next);
    summary.textContent=chosen?`SHA-256 ${chosen.sha256.slice(0,12)}… · ${loss(chosen)}`:'';
    summary.title=chosen?JSON.stringify(chosen.configuration || chosen.model_config || {},null,2):'';
  }
  series.onchange=()=>{update('');select.dispatchEvent(new Event('change',{bubbles:true}));};
  select.addEventListener('change',()=>update(select.value),{signal:pickerSignal(select)});
  update(value);
  return update;
}

const pickerControllers = new WeakMap();
function pickerSignal(select) {
  pickerControllers.get(select)?.abort();
  const controller=new AbortController();
  pickerControllers.set(select,controller);
  return controller.signal;
}

function trend(points, metric) {
  if(points.length<2)return '';
  const rows=points.filter(row=>Number.isFinite(row.step)).sort((a,b)=>a.step-b.step);
  if(rows.length<2)return '';
  const first=rows[0].step,last=rows.at(-1).step;
  if(last===first)return '';
  const values=rows.map(r=>r.value), min=Math.min(...values), max=Math.max(...values);
  const coords=envelope(rows,'step','value',first,last,700).map(row=>
    `${52+620*(row.step-first)/(last-first)},${105-92*(row.value-min)/(max-min||1)}`).join(' ');
  return `<svg class="model-trend" viewBox="0 0 720 135" role="img" aria-label="${esc(metricLabels[metric])} 随实际训练步数变化">
    <path d="M52 10V108H672" fill="none" stroke="currentColor"/><polyline points="${coords}" fill="none" stroke="var(--blue)" stroke-width="2"/>
    <text x="48" y="122">${first}</text><text x="672" y="122" text-anchor="end">${last} 步</text>
    <text x="0" y="16">${valueLabel(max)}</text><text x="0" y="108">${valueLabel(min)}</text></svg>`;
}

export async function models(view) {
  const rows=await api('models');
  const series=groupModels(rows);
  const saved=JSON.parse(sessionStorage.getItem('zonepick.models') || '{}');
  const comparison=new Set(saved.comparison||[]);
  let active=series.find(item=>item.key===saved.series), checkpoint=saved.checkpoint, page=0, seriesPage=0;
  view.innerHTML=hero('模型库','','')+`<div class="panel toolbar">
    <label>搜索系列 <input type="search" id="model-search" value="${esc(saved.search||'')}"></label>
    <label>视图 <select id="model-layout">${options([['list','紧凑列表'],['cards','卡片']],saved.layout)}</select></label>
    <label>评价指标 <select id="model-metric">${options(Object.entries(metricLabels),saved.metric||'si_sdri_db')}</select></label>
    <label>排序 <select id="model-order">${options([['desc','指标降序'],['asc','指标升序'],['step','训练步数']],saved.order)}</select></label>
    </div><div id="model-list" class="stack"></div><div id="model-series-nav" class="row"></div>
    <section id="model-series-detail" class="panel" hidden></section>
    <section id="model-comparison" class="panel" hidden></section>`;
  const el = selector=>$(selector,view);
  const metric=()=>el('#model-metric').value;
  const detail=el('#model-series-detail');
  function store() {
    sessionStorage.setItem('zonepick.models',JSON.stringify({series:active?.key,checkpoint,comparison:[...comparison],
      search:el('#model-search').value,layout:el('#model-layout').value,metric:metric(),order:el('#model-order').value}));
  }
  function comparisons(item) {
    const cohorts=new Map();
    for(const weight of item.weights) {
      const row=weight.aliases[0];
      for(const evaluation of row.evaluations || []) {
        const score=evaluation.metrics[metric()];
        if(!score)continue;
        if(!cohorts.has(score.condition))cohorts.set(score.condition,{evaluation,points:[]});
        cohorts.get(score.condition).points.push({...score,step:row.step,key:weight.key});
      }
    }
    return [...cohorts.values()].sort((a,b)=>b.points.length-a.points.length||b.evaluation.scenes-a.evaluation.scenes);
  }
  function renderList() {
    const list=el('#model-list'), search=el('#model-search').value.trim().toLowerCase();
    const matches=series.filter(({row})=>[owner(row),family(row),row.dataset,loss(row),row.series_id].join(' ').toLowerCase().includes(search));
    list.classList.toggle('model-cards',el('#model-layout').value==='cards');
    list.innerHTML=matches.slice(seriesPage*20,seriesPage*20+20).map((item,index)=>{
      const {row,weights}=item;
      const lastEvaluation=weights.flatMap(weight=>weight.aliases.flatMap(row=>row.evaluations.map(ev=>ev.date))).filter(Boolean).sort().at(-1);
      const cohort=comparisons(item)[0];
      const scores=cohort?.points.map(point=>point.value) || [];
      const best=scores.length?(el('#model-order').value==='asc'?Math.min(...scores):Math.max(...scores)):null;
      return `<section class="panel model-row"><button data-series="${seriesPage*20+index}" aria-pressed="${active===item}">${esc(family(row))} · ${esc(owner(row)||'待归档')}</button>
        <small>${esc(row.dataset)} · ${row.mic_count} MIC · ${esc(structure(row))} · ${esc(loss(row))} · ${esc(row.series_status||'已归档')} ·
        ${stepLabel({step:row.series_step ?? weights.reduce((maximum,weight)=>Math.max(maximum,weight.aliases[0].step||0),0)})}
        ${row.configuration?.seed==null?'':` · Seed ${row.configuration.seed}`}
        ${row.pretrained_source?.sha256?` · 预训练 ${esc(row.pretrained_source.sha256.slice(0,8))}`:''}
        ${row.parameters==null?'':` · ${row.parameters.toLocaleString()} 参数`}
        ${row.series_epoch==null?'':` · Epoch ${row.series_epoch}`} · 检查点 ${weights.length} · 已评测 ${weights.filter(w=>w.aliases.some(r=>r.evaluations?.length)).length}
        · 最近训练 ${esc(row.series_date||row.date)}${lastEvaluation?` · 最近正式评测 ${esc(lastEvaluation)}`:''}
        ${best==null?'':` · ${esc(metricLabels[metric()])} ${valueLabel(best)}（${cohort.evaluation.scenes} 场景）`}</small></section>`;
    }).join('')||note('没有符合搜索条件的训练系列');
    list.onclick=event=>{
      const button=event.target.closest('[data-series]');
      if(!button)return;
      active=matches[Number(button.dataset.series)];
      checkpoint=''; page=0; store(); renderList(); renderSeries();
      detail.scrollIntoView({block:'nearest'});
    };
    const nav=el('#model-series-nav');
    nav.innerHTML=`<button data-prev ${seriesPage===0?'disabled':''}>上一页</button><span>${matches.length} 个训练系列</span>
      <button data-next ${(seriesPage+1)*20>=matches.length?'disabled':''}>下一页</button>`;
    $('[data-prev]',nav).onclick=()=>{seriesPage--;renderList();};
    $('[data-next]',nav).onclick=()=>{seriesPage++;renderList();};
  }
  function renderSeries() {
    detail.hidden=!active;
    if(!active)return;
    detail.innerHTML=`<h2>${esc(family(active.row))} · ${esc(owner(active.row)||'待归档')}</h2>
      <div class="toolbar"><label>搜索检查点 <input id="checkpoint-search" type="search" placeholder="步数、身份、摘要"></label>
      <label>正式评测条件 <select id="model-cohort"></select></label></div>
      <div id="model-trend"></div><div id="model-checkpoints"></div><div id="model-checkpoint-detail"></div>`;
    const cohorts=comparisons(active), cohort=el('#model-cohort');
    cohort.innerHTML=options(cohorts.map(({evaluation,points},i)=>[i,
      `${evaluation.split} · ${evaluation.scenes} 场景 · ${points[0].count} 有效 · ${evaluation.channels.join('/')} · ${evaluation.reference} · ${points[0].condition.slice(0,8)}`]));
    cohort.disabled=!cohorts.length;
    function renderWeights() {
      const table=el('#model-checkpoints'), selected=cohorts[Number(cohort.value)];
      const scores=new Map(selected?.points.map(point=>[point.key,point.value]));
      const values=[...scores.values()];
      const best=values.length?(el('#model-order').value==='asc'?Math.min(...values):Math.max(...values)):null;
      el('#model-trend').innerHTML=selected
        ? `<p>正式评测 · ${esc(selected.evaluation.protocol)}${cohorts.length>1?' · 条件按数据划分、场景、布局、参考、指标协议及有效样本分组':''}</p>${trend(selected.points,metric())}`
        : note('所选指标暂无正式评测记录');
      const order=el('#model-order').value, search=el('#checkpoint-search').value.trim().toLowerCase();
      const sort=(a,b)=>order==='step'?0:
        !scores.has(a.key)||!scores.has(b.key)?Number(scores.has(b.key))-Number(scores.has(a.key)):
          (scores.get(a.key)-scores.get(b.key))*(order==='asc'?1:-1);
      const weights=active.weights.filter(w=>w.aliases.some(r=>[r.id,r.role,r.step,r.sha256].join(' ').toLowerCase().includes(search)))
        .sort((a,b)=>sort(a,b)||(a.aliases[0].step??Infinity)-(b.aliases[0].step??Infinity));
      if(page*15>=weights.length)page=0;
      const visible=weights.slice(page*15,page*15+15);
      table.innerHTML=`<ul class="checkpoint-list">${visible.map((weight,index)=>{
        const row=weight.aliases[0], matches=weight.aliases.some(r=>r.id===checkpoint);
        return `<li><button data-weight="${index}" aria-pressed="${matches}">${stepLabel(row)} · ${esc([...new Set(weight.aliases.map(r=>r.role))].join(' / '))}
        · ${row.sha256.slice(0,12)}</button><span>${esc(status(row))} · ${row.evaluations.length?'已评测':'未评测'}
        ${weight.aliases.some(r=>r.references.length)?' · 受保护':''}${weight.aliases.some(r=>r.pinned)?' · 已固定':''}
        ${scores.has(weight.key)?' · '+valueLabel(scores.get(weight.key))+(scores.get(weight.key)===best?' · 本条件指标最优':''):''}</span></li>`;
      }).join('')}</ul><div class="row"><button data-prev ${page===0?'disabled':''}>上一页</button>
      <span>${weights.length} 个检查点</span><button data-next ${(page+1)*15>=weights.length?'disabled':''}>下一页</button></div>`;
      table.onclick=event=>{
        const button=event.target.closest('[data-weight]');
        if(button){checkpoint=visible[Number(button.dataset.weight)].aliases[0].id;store();renderWeights();renderCheckpoint();}
        if(event.target.matches('[data-prev],[data-next]')){page+=event.target.matches('[data-next]')?1:-1;renderWeights();}
      };
    }
    cohort.onchange=()=>{page=0;renderWeights();};
    el('#checkpoint-search').oninput=()=>{page=0;renderWeights();};
    renderWeights();
    renderCheckpoint();
  }
  function renderComparison() {
    const host=el('#model-comparison');
    host.hidden=!comparison.size;
    if(host.hidden)return;
    const cohorts=new Map();
    const selected=rows.filter(row=>comparison.has(JSON.stringify([seriesKey(row),row.id,row.sha256])));
    for(const row of selected) {
      for(const ev of row.evaluations) {
        const score=ev.metrics[metric()];
        if(!score)continue;
        if(!cohorts.has(score.condition))cohorts.set(score.condition,{ev,rows:[]});
        cohorts.get(score.condition).rows.push({model:modelLabel(row),sha:row.sha256.slice(0,12),
          score:valueLabel(score.value),median:valueLabel(score.median),
          choice:{experiment:row.experiment_id,id:row.id,sha256:row.sha256,evaluation:ev.id}});
      }
    }
    host.innerHTML=`<div class="row between"><h2>实验组对照</h2><button id="model-clear-compare">清空对照</button></div>
      <ul>${selected.map(row=>`<li>${esc(modelLabel(row))} · ${esc(row.sha256.slice(0,12))}</li>`).join('')}</ul>
      ${[...cohorts.values()].map(({ev,rows})=>`<p>${esc(ev.split)} · ${ev.scenes} 场景 · ${esc(ev.reference)} · ${esc(ev.channels.join('/'))}</p>
        ${table(rows,[['model','检查点'],['sha','SHA-256'],['score',metricLabels[metric()]],['median','中位数']])}`).join('')||note('所选检查点暂无该指标的正式评测')}`;
    const paired=[...cohorts.values()].filter(({rows})=>rows.length>=2&&rows.length<=8);
    for(const {rows} of paired) {
      const output=document.createElement('div');
      output.innerHTML='<button type="button">计算逐场景配对差</button><div role="status"></div>';
      host.append(output);
      const result=$('[role=status]',output);
      $('button',output).onclick=async event=>{
        const button=event.currentTarget;
        button.disabled=true;
        try{
          const values=await post('research-model-comparison',{metric:metric(),choices:rows.map(row=>row.choice)});
          result.innerHTML=`<p>同场景的有效区域差值取均值，再汇总场景间分布。基线为该组第一个检查点。</p>${
            table(values,[['checkpoint','检查点'],['scenes','配对场景'],['p10','P10',valueLabel],['median','中位数',valueLabel],['p90','P90',valueLabel]])}`;
        }catch(error){result.textContent=error.message;}
        finally{button.disabled=false;}
      };
    }
    el('#model-clear-compare').onclick=()=>{comparison.clear();store();renderComparison();};
  }
  function renderCheckpoint() {
    const host=el('#model-checkpoint-detail');
    const weight=active.weights.find(w=>w.aliases.some(r=>r.id===checkpoint));
    const row=weight?.aliases.find(r=>r.id===checkpoint);
    if(!row){host.innerHTML='';return;}
    const scene=uri('/scene',{dataset:row.dataset,mic:row.mic_count,algorithm:row.model,checkpoint:row.id,split:'val'});
    const evaluation=uri('/experiments',{id:row.experiment_id||'',stage:row.run_id,checkpoint:row.id});
    const train=uri('/training',{pretrained:row.id});
    const resume=uri('/training',{resume:row.id,experiment:row.experiment_id||'',group:row.group_id||''});
    const comparisonKey=JSON.stringify([active.key,row.id,row.sha256]);
    host.innerHTML=`<h3>检查点详情 · ${stepLabel(row)}</h3>
      <label>文件身份 <select id="model-alias">${options([...new Map(weight.aliases.map(r=>[r.id,`${r.role} · ${r.local_path}`]))],row.id)}</select></label>
      <p>SHA-256 <code>${esc(row.sha256)}</code> · ${esc(status(row))}</p>
      <div class="row">${usable(row)?`<a data-nav href="${esc(scene)}">场景试听</a><a data-nav href="${esc(train)}">预训练初始化</a>
      <button id="model-pin">${row.pinned?'取消固定':'固定常用模型'}</button>`:''}
      ${row.experiment_id?`<a data-nav href="${esc(evaluation)}">CPU 评测 / 补充指标</a>`:''}
      ${usable(row)&&row.role==='latest'?`<a data-nav href="${esc(resume)}">加载断点续训配置</a>`:''}
      <button id="model-compare">${comparison.has(comparisonKey)?'移出对照':'加入实验组对照'}</button>
      <button id="model-copy">复制 ID 和路径</button><span role="status" id="model-action"></span></div>
      ${row.evaluations.map(ev=>`<p>${ev.scenes} 场景 · ${esc(ev.split)} · ${esc(ev.reference)} · 修订 ${ev.revision}</p>
        <p>${Object.entries(ev.metrics).map(([key,result])=>`${esc(metricLabels[key])} ${valueLabel(result.value)}（${result.count} 有效，中位数 ${valueLabel(result.median)}）`).join(' · ')}</p>`).join('')}
      <details><summary>训练配置与权重引用</summary><pre>${esc(JSON.stringify(row,null,2))}</pre></details>`;
    el('#model-alias').onchange=event=>{checkpoint=event.target.value;store();renderCheckpoint();};
    el('#model-copy').onclick=async()=>{
      try {await navigator.clipboard.writeText(`${row.id}\n${row.local_path}`);el('#model-action').textContent='已复制';}
      catch(error){el('#model-action').textContent=error.message;}
    };
    el('#model-compare').onclick=()=>{
      if(comparison.has(comparisonKey))comparison.delete(comparisonKey);
      else comparison.add(comparisonKey);
      store();renderCheckpoint();renderComparison();
    };
    const pin=el('#model-pin');
    if(pin)pin.onclick=async()=>{
      pin.disabled=true;
      try {
        const result=await post('model-pin',{id:row.id,sha256:row.sha256,pinned:!row.pinned});
        for(const item of rows.filter(item=>item.id===row.id&&item.sha256===row.sha256)){
          item.pinned=result.pinned;
          item.references=item.references.filter(ref=>ref!=='用户固定');
          if(item.pinned)item.references.push('用户固定');
        }
        renderSeries();
      }catch(error){el('#model-action').textContent=error.message;pin.disabled=false;}
    };
  }
  view.querySelector('.toolbar').oninput=()=>{seriesPage=0;page=0;store();renderList();renderSeries();renderComparison();};
  renderList();
  renderSeries();
  renderComparison();
}
