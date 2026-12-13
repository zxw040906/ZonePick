import {metricLabels, displayMetric, timingLabels} from './evaluation-metrics.js';
import {zoneGrid} from './zones.js';
import {inferenceFlow, variantName} from './inference.js';
import { calibrationPanel, outputLabel } from './calibration.js';
import { $, api, chart, compareSeries, esc, experimentLabel, groupedOptions, hero, note, options, post, table, uri } from './ui.js';
import { envelope } from './time-series.js';

const validationMetrics = {loss:'验证 Loss',si_sdr_db:'验证 SI-SDR (dB)',si_sdri_db:'验证 SI-SDRi (dB)',empty_power:'验证空区功率'};
const lowerIsBetter=new Set(['rms_error','projection_error','polarity_reversed','empty_power','rtf','clip_fraction']);
const diagnosticMetrics=new Set(['rms_ratio','signed_gain','target_gain','output_peak']);
function bestScore(values,key) {
  if (!values.length || diagnosticMetrics.has(key)) return null;
  return lowerIsBetter.has(key)?Math.min(...values):Math.max(...values);
}
export const checkpointRole = role => ({best:'训练内验证最优',latest:'最新训练状态',keep:'历史保留节点',snapshot:'固定科研快照'})[role?.split(':')[0]] || role;
const family = row => {
  const model=row.model||row.model_config?.name;
  return ({spatialnet_small:'SpatialNet-small', neural_baseline_v0:'CNN'})[model]||model;
};
const loss = row => Array.isArray(row.configuration?.loss)
  ? row.configuration.loss.filter(item=>item.weight>0).map(item=>`${item.weight} × ${item.id} [${item.region}]`).join(' + ')
  : row.l1_weight == null ? '' : `L1=${row.l1_weight}`;
const structure = row => {
  const spec=row.model_config || {};
  return row.model==='spatialnet_small' ? [spec.num_layers&&`${spec.num_layers} 层`,spec.dim_hidden&&`隐藏维度 ${spec.dim_hidden}`].filter(Boolean).join(' · ')
    : spec.width ? `宽度 ${spec.width}` : '';
};
const experimentNumber = row => row.experiment_number || row.experiment_name || '未归属实验';
const seriesSubject = row => row.group_name || (row.group_id?'未命名实验组':row.experiment_title);
const owner = row => [experimentNumber(row),seriesSubject(row)].filter(Boolean).join(' · ');
const seriesName = number => number==null?'':`系列 ${String(number).padStart(2,'0')}`;
const seriesKey = row => JSON.stringify([row.experiment_id, row.group_id, row.series_id || row.run_id || row.stage]);
const usable = row => row.exists && !row.integrity_error;
const stepLabel = row => row.step == null ? '步数未记录' : `${row.step.toLocaleString()} 步`;
const valueLabel = value => value==null?'—':value.toLocaleString(undefined,{maximumSignificantDigits:6});
const status = row => row.integrity_error ? '摘要异常' : row.exists ? '本地可用' : '文件缺失';

export function seriesLabel(row) {
  const date=row.series_date||row.date;
  return [seriesSubject(row),experimentNumber(row),row.is_evaluation_reference?'历史评测引用':seriesName(row.series_number),
    family(row),row.series_step==null?'':stepLabel({step:row.series_step}),
    row.training_calibration?'内置固定增益':'',date?.slice(0,10)].filter(Boolean).join(' · ');
}

export function modelLabel(row) {
  return [owner(row),seriesName(row.series_number),family(row),stepLabel(row),checkpointRole(row.role),loss(row),row.training_calibration?'训练内固定增益':''].filter(Boolean).join(' · ');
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
  return [...series.values()].sort((a,b)=>compareSeries(a.row,b.row))
    .map(item=>({...item,weights:[...item.weights.values()]}));
}

// The original control retains the exact form value. The series control changes
// the available choices and explicitly clears the checkpoint on series changes.
export function mountModelPicker(select, rows, {empty='选择检查点', value=select.value, key=row=>row.id, scope=()=>'', seriesSelect}={}) {
  const previous = seriesSelect || select.parentElement.querySelector('.series-picker');
  const priorSeries=previous?.value;
  if(!seriesSelect)previous?.remove();
  const bySeries = groupModels(rows);
  const byValue = new Map(rows.map(row=>[String(key(row)),row]));
  const series = seriesSelect || document.createElement('select');
  series.className='series-picker';
  series.setAttribute('aria-label','训练系列');
  series.innerHTML=options([['','选择训练系列']])+
    groupedOptions(bySeries.map(({key,row})=>[experimentLabel(row),key,seriesLabel(row)]));
  if(bySeries.some(item=>item.key===priorSeries))series.value=priorSeries;
  if(!seriesSelect)select.before(series);
  const summary = document.createElement('small');
  summary.className='checkpoint-summary';
  select.parentElement.querySelector('.checkpoint-summary')?.remove();
  select.after(summary);
  function update(next, resetSeries=false) {
    if(resetSeries)series.value='';
    const chosen=byValue.get(next);
    if(chosen)series.value=seriesKey(chosen);
    const item=bySeries.find(item=>item.key===series.value);
    const aliases=new Map();
    for (const weight of item?.weights || []) for (const row of weight.aliases) {
      const identity=JSON.stringify([scope(row),weight.key]);
      if(!aliases.has(identity))aliases.set(identity,[]);
      aliases.get(identity).push(row);
    }
    const choices=[...aliases.values()].sort((a,b)=>(b[0].step??-1)-(a[0].step??-1)).map(rows=>{
      const row=rows.find(row=>String(key(row))===next)||rows[0];
      return [key(row),`${stepLabel(row)} · ${[...new Set(rows.map(item=>checkpointRole(item.role)))].join(' / ')} · ${row.sha256.slice(0,12)}`];
    });
    select.innerHTML=options([['',empty],...choices],next);
    summary.textContent=chosen?[chosen.group_name,stepLabel(chosen),checkpointRole(chosen.role),loss(chosen),
      chosen.training_calibration?'内置固定增益':''].filter(Boolean).join(' · '):'';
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
  const rows=points.filter(row=>Number.isFinite(row.step)).sort((a,b)=>a.step-b.step);
  if(!rows.length)return '';
  const first=rows[0].step,last=rows.at(-1).step;
  const values=rows.map(r=>r.value), min=Math.min(...values), max=Math.max(...values);
  const x=row=>first===last?362:52+620*(row.step-first)/(last-first);
  const y=row=>min===max?60:105-92*(row.value-min)/(max-min);
  const plotted=envelope(rows,'step','value',first,last,700);
  const coords=plotted.map(row=>`${x(row)},${y(row)}`).join(' ');
  return `<svg class="model-trend" viewBox="0 0 720 135" role="img" aria-label="${esc(metricLabels[metric])} 随实际训练步数变化">
    <path d="M52 10V108H672" fill="none" stroke="currentColor"/>
    ${first===last?'':`<polyline points="${coords}" fill="none" stroke="var(--blue)" stroke-width="2"/>`}
    ${plotted.map(row=>`<circle data-point="${esc(row.key)}" cx="${x(row)}" cy="${y(row)}" r="5" fill="var(--blue)"><title>${row.step} 步 · ${valueLabel(row.value)}</title></circle>`).join('')}
    <text x="${first===last?362:52}" y="127">${first} 步</text>${first===last?'':`<text x="672" y="127" text-anchor="end">${last} 步</text>`}
    ${min===max?`<text x="3" y="63">${valueLabel(min)}</text>`: `<text x="3" y="16">${valueLabel(max)}</text><text x="3" y="108">${valueLabel(min)}</text>`}</svg>`;
}

export async function models(view, query = new URLSearchParams()) {
  const trash=query.get('trash')==='1';
  const catalog=await api('models',trash?{invalidated:1}:null);
  const rows=trash?catalog.filter(row=>row.invalidation).sort((a,b)=>
    b.invalidation.at.localeCompare(a.invalidation.at)):catalog;
  const series=groupModels(rows);
  const saved=JSON.parse(sessionStorage.getItem('zonepick.models') || '{}');
  const group=query.get('group');
  const comparison=new Set(saved.comparison||[]);
  let historyRequest;
  let validationMetric='loss';
  let checkpointFilter='all';
  let active=series.find(item=>item.key===saved.series), checkpoint=saved.checkpoint, page=0, seriesPage=0;
  const run=query.get('run');
  if(group||run){
    active=series.find(item=>item.weights.some(weight=>weight.aliases.some(row=>
      run?row.run_id===run:row.group_id===group)));
    const aliases=active?.weights.flatMap(weight=>weight.aliases).filter(row=>row.run_id===run)||[];
    checkpoint=run?(aliases.find(row=>row.id===query.get('checkpoint'))||aliases[0])?.id:'';
  }
  const filters=[
    ['experiment','实验',row=>row.experiment_number],['group','实验组',row=>row.group_name],
    ['model','模型结构',row=>family(row)],['dataset','数据版本',row=>row.dataset],
    ['mic','MIC',row=>String(row.mic_count)],['status','检查点状态',status],
    ['protocol','评测协议',null],['output','输出策略',null],
  ];
  const choices=(key,get)=>[...new Set(rows.flatMap(row=>get?[get(row)]:row.evaluations.map(
    ev=>key==='protocol'?ev.protocol:ev.output_mode)))].filter(Boolean).sort();
  view.innerHTML=hero(trash?'运行回收站':'模型库','',trash?'已失效的训练运行，可查看原因并恢复。':'')+`<div class="panel toolbar">
    <a data-nav href="${esc(uri('/models',{...(group?{group}:{}),...(trash?{}:{trash:1})}))}">${trash?'返回模型库':'运行回收站'}</a>
    <label>搜索系列 <input type="search" id="model-search" value="${esc(group||run||trash?'':saved.search||'')}"></label>
    <label>视图 <select id="model-layout">${options([['list','紧凑列表'],['cards','卡片']],saved.layout)}</select></label>
    <label>评价指标 <select id="model-metric">${options(Object.entries(metricLabels),saved.metric||'si_sdri_db')}</select></label>
    ${group?'<a data-nav href="/models">查看全部训练系列</a>':''}
    <label>排序 <select id="model-order">${options([['desc','指标降序'],['asc','指标升序'],['step','训练步数']],saved.order)}</select></label>
    <details class="model-filters"><summary>更多筛选</summary><div class="toolbar">
      ${filters.map(([key,label,get])=>`<label>${label}<select data-model-filter="${key}">${options([['','全部'],
        ...choices(key,get).map(value=>[value,key==='output'?outputLabel(value):value])],saved.filters?.[key]||'')}</select></label>`).join('')}
    </div></details></div>${trash?'':`<details class="panel" data-calibration-panel><summary>尺度恢复配置</summary>
      <div data-calibration-list class="stack"></div>
      <form><div class="toolbar calibration-source">
      <label>训练系列 <select name="series" required></select></label>
      <label>来源检查点 <select name="checkpoint" aria-label="来源检查点" required></select></label></div>
      <div class="toolbar"><label>训练起始序号 <input name="start" type="number" min="0" value="0" required></label>
      <label>训练场景数量 <input name="count" type="number" min="1" max="128" value="16" required></label>
      <button type="submit" disabled>预览训练校准范围</button></div></form><div data-calibration-preview></div><p role="status"></p></details>`}
    <div id="model-list" class="stack"></div><div id="model-series-nav" class="row"></div>
    <section id="model-series-detail" class="panel" hidden></section>
    <section id="model-comparison" class="panel" hidden></section>`;
  const el = selector=>$(selector,view);
  const metric=()=>el('#model-metric').value;
  const selectedFilters=()=>Object.fromEntries([...view.querySelectorAll('[data-model-filter]')].map(input=>[input.dataset.modelFilter,input.value]));
  const profiles=trash?[]:await api('calibrations').catch(()=>[]);
  const detail=el('#model-series-detail');
  const calibration=view.querySelector('[data-calibration-panel]');
  if(calibration)await calibrationPanel(calibration,rows,modelLabel,mountModelPicker);
  function store() {
    sessionStorage.setItem('zonepick.models',JSON.stringify({series:active?.key,checkpoint,comparison:[...comparison],
      search:group||run||trash?saved.search:el('#model-search').value,filters:selectedFilters(),layout:el('#model-layout').value,metric:metric(),order:el('#model-order').value}));
  }
  function comparisons(item) {
    const cohorts=new Map();
    const selection=selectedFilters();
    for(const weight of item.weights) {
      const row=weight.aliases[0];
      for(const evaluation of row.evaluations || []) {
        if(selection.protocol&&evaluation.protocol!==selection.protocol)continue;
        if(selection.output?evaluation.output_mode!==selection.output:!evaluation.model_output)continue;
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
    const selection=selectedFilters();
    const matches=series.filter(({row,weights})=>(!group||row.group_id===group)
      && [owner(row),experimentLabel(row),seriesName(row.series_number),
        row.series_number==null?'':`S${String(row.series_number).padStart(2,'0')}`,
        family(row),row.dataset,loss(row)].join(' ').toLowerCase().includes(search)
      && weights.some(weight=>weight.aliases.some(checkpoint=>
        filters.every(([key,,get])=>!get||!selection[key]||get(checkpoint)===selection[key])
        && ((!selection.protocol&&!selection.output)||checkpoint.evaluations.some(ev=>
          (!selection.protocol||ev.protocol===selection.protocol)&&(!selection.output||ev.output_mode===selection.output))))));
    if(list.contains(detail))list.after(detail);
    list.classList.toggle('model-cards',el('#model-layout').value==='cards');
    list.innerHTML=matches.slice(seriesPage*20,seriesPage*20+20).map((item,index)=>{
      const {row,weights}=item;
      const lastEvaluation=weights.flatMap(weight=>weight.aliases.flatMap(row=>row.evaluations.map(ev=>ev.date))).filter(Boolean).sort().at(-1);
      const cohort=comparisons(item)[0];
      const scores=cohort?.points.map(point=>point.value) || [];
      const best=bestScore(scores,metric());
      return `<section class="panel model-row"><div class="row between"><h2>${esc([owner(row),seriesName(row.series_number),family(row)].filter(Boolean).join(' · '))}${row.invalidation?' · 已失效':''}</h2>
        <button data-series="${seriesPage*20+index}" aria-expanded="${active===item}" aria-controls="model-series-detail">${active===item?'收起检查点':'展开检查点与图表'}</button></div>
        <div class="model-row-summary">
          <span>${esc(row.dataset)} · ${row.mic_count} MIC</span>
          <span>训练 ${stepLabel({step:row.series_step ?? weights.reduce((maximum,weight)=>Math.max(maximum,weight.aliases[0].step||0),0)})}</span>
          <span>检查点 ${weights.length} · 已评测 ${weights.filter(w=>w.aliases.some(r=>r.evaluations?.length)).length}</span>
          ${best==null?'':`<strong>${esc(metricLabels[metric()])} ${valueLabel(best)} · ${cohort.evaluation.scenes} 场景</strong>`}
        </div>
        ${inferenceFlow(family(row),row.training_calibration?'内置固定增益':null)}
        <details><summary>训练条件</summary><small>${esc(structure(row)||'结构细节未记录')} · ${esc(loss(row)||'训练损失未记录')}
          ${row.parameters==null?'':` · ${esc(row.parameters.toLocaleString())} 参数`}
          ${row.configuration?.seed==null?'':` · 随机种子 ${row.configuration.seed}`}
          · 最近训练 ${esc(row.series_date||row.date)}${lastEvaluation?` · 最近正式评测 ${esc(lastEvaluation)}`:''}</small></details>
      </section>`;
    }).join('')||note('没有符合搜索条件的训练系列');
    list.onclick=event=>{
      const button=event.target.closest('[data-series]');
      if(!button)return;
      const index=button.dataset.series;
      const clicked=matches[Number(index)];
      active=active===clicked?null:clicked;
      checkpoint=''; checkpointFilter='all'; page=0; store(); renderList(); renderSeries();
      list.querySelector(`[data-series="${index}"]`)?.focus({preventScroll:true});
      if(active)detail.scrollIntoView({block:'nearest'});
    };
    const index=matches.indexOf(active);
    const anchor=list.querySelector(`[data-series="${index}"]`);
    if(anchor)anchor.closest('.model-row').after(detail);
    else list.after(detail);
    const nav=el('#model-series-nav');
    nav.innerHTML=`<button data-prev ${seriesPage===0?'disabled':''}>上一页</button><span>${matches.length} 个训练系列</span>
      <button data-next ${(seriesPage+1)*20>=matches.length?'disabled':''}>下一页</button>`;
    $('[data-prev]',nav).onclick=()=>{seriesPage--;renderList();};
    $('[data-next]',nav).onclick=()=>{seriesPage++;renderList();};
  }
  function renderSeries() {
    detail.hidden=!active;
    if(!active)return;
    const selectedSeries=active;
    detail.innerHTML=`<div class="toolbar">
      <label>检查点身份 <select id="checkpoint-role">${options([['all','全部'],['best','训练验证最佳 (best)'],['latest','最新检查点 (latest)'],['other','快照与其他']],checkpointFilter)}</select></label>
      <label>搜索检查点 <input id="checkpoint-search" type="search" placeholder="步数或摘要"></label>
      <label>正式评测指标 <select id="checkpoint-metric">${options(Object.entries(metricLabels),metric())}</select></label>
      <label>正式评测条件 <select id="model-cohort"></select></label></div>
      <p class="muted">best 由训练内验证 Loss 选出。latest 指最近保存的训练状态。正式评测指标按同条件、同权重摘要展示。</p>
      <div id="model-trend"></div><div id="model-checkpoints"></div><div id="model-checkpoint-detail"></div>
      <details class="model-validation"><summary>查看训练内验证曲线</summary>
      <div class="toolbar"><label>训练内指标 <select>${options(Object.entries(validationMetrics),validationMetric)}</select></label></div>
      <p class="muted">固定裁剪验证的观测按训练步数展示。正式评测结果见上方。</p><div data-validation-chart></div></details>`;
    const validation=el('.model-validation'), validationSelect=$('select',validation);
    async function renderValidation() {
      const target=$('[data-validation-chart]',validation);
      target.innerHTML=note('正在读取训练内验证观测…');
      try {
        historyRequest ||= api('training-series').catch(error=>{historyRequest=null;throw error;});
        const histories=await historyRequest;
        if(!validation.isConnected || selectedSeries!==active)return;
        const series=histories.find(series=>series.id===(active.row.series_id || active.row.run_id));
        const rows=series?.history.filter(row=>row.split==='val') || [];
        if(!rows.length){target.innerHTML=note('该系列没有可用的训练内验证观测');return;}
        const selected=validationSelect.value;
        target.innerHTML=chart(rows,{x:'step',y:selected,group:'split',label:'累计步数',unit:validationMetrics[selected],numeric:true,breakBy:'run_id'});
      }catch(error){target.innerHTML=note(error.message,true);}
    }
    validation.ontoggle=()=>{if(validation.open)renderValidation();};
    validationSelect.onchange=()=>{validationMetric=validationSelect.value;renderValidation();};
    el('#checkpoint-metric').onchange=event=>{
      el('#model-metric').value=event.target.value;
      page=0; store(); renderSeries(); renderComparison();
      el('#checkpoint-metric').focus();
    };
    el('#checkpoint-role').onchange=event=>{checkpointFilter=event.target.value;page=0;renderWeights();};
    const cohorts=comparisons(active), cohort=el('#model-cohort');
    cohort.innerHTML=options(cohorts.map(({evaluation,points},i)=>[i,
      `${evaluation.split} · ${evaluation.scenes} 场景 · ${points[0].count} 有效 · ${evaluation.channels.join('/')} · ${evaluation.reference} · ${points[0].condition.slice(0,8)}`]));
    cohort.disabled=!cohorts.length;
    function renderWeights() {
      const table=el('#model-checkpoints'), selected=cohorts[Number(cohort.value)];
      const scores=new Map(selected?.points.map(point=>[point.key,point.value]));
      const values=[...scores.values()];
      const best=bestScore(values,metric());
      const order=el('#model-order').value, search=el('#checkpoint-search').value.trim().toLowerCase();
      const sort=(a,b)=>order==='step'?0:
        !scores.has(a.key)||!scores.has(b.key)?Number(scores.has(b.key))-Number(scores.has(a.key)):
          (scores.get(a.key)-scores.get(b.key))*(order==='asc'?1:-1);
      const weights=active.weights.filter(w=>w.aliases.some(r=>{
        const role=r.role.split(':')[0];
        const matches=checkpointFilter==='all'||checkpointFilter===role||
          (checkpointFilter==='other'&&!['best','latest'].includes(role));
        return matches && [r.id,r.role,checkpointRole(r.role),r.step,r.sha256].join(' ').toLowerCase().includes(search);
      }))
        .sort((a,b)=>sort(a,b)||(a.aliases[0].step??Infinity)-(b.aliases[0].step??Infinity));
      const keys=new Set(weights.map(weight=>weight.key));
      const points=selected?.points.filter(point=>keys.has(point.key)) || [];
      const plot=el('#model-trend');
      plot.innerHTML=points.length
        ? `<p>正式评测 · ${esc(selected.evaluation.protocol)} · 点击数据点查看检查点</p>${trend(points,metric())}`
        : note(selected?'筛选范围内暂无该条件的正式评测数据':'所选指标暂无正式评测记录');
      function selectWeight(weight) {
        const aliases=weight.aliases;
        checkpoint=(aliases.find(row=>row.role===checkpointFilter)||aliases[0]).id;
        store();
        renderWeights();
        renderCheckpoint();
      }
      plot.onclick=event=>{
        const point=event.target.closest('[data-point]');
        const index=weights.findIndex(weight=>weight.key===point?.dataset.point);
        if(index<0)return;
        page=Math.floor(index/15);
        selectWeight(weights[index]);
        el('#model-checkpoint-detail').scrollIntoView({block:'nearest'});
      };
      if(page*15>=weights.length)page=0;
      const visible=weights.slice(page*15,page*15+15);
      table.innerHTML=`<div class="table-wrap"><table class="checkpoint-table"><thead><tr><th>训练步数与摘要</th><th>检查点身份</th>
        <th>${esc(metricLabels[metric()])}</th><th>文件状态</th></tr></thead><tbody>${visible.map((weight,index)=>{
        const row=weight.aliases[0], matches=weight.aliases.some(r=>r.id===checkpoint);
        const roles=[...new Set(weight.aliases.map(r=>checkpointRole(r.role)))];
        return `<tr><td><button data-weight="${index}" aria-pressed="${matches}">${stepLabel(row)} · ${esc(row.sha256.slice(0,12))}</button></td>
          <td>${esc(roles.join(' / '))}</td>
          <td>${scores.has(weight.key)?valueLabel(scores.get(weight.key))+(scores.get(weight.key)===best?' · 同条件最优':''):
            row.evaluations.length?'当前条件无该指标':'未评测'}</td>
          <td>${esc(status(row))}${weight.aliases.some(r=>r.references.length)?' · 受保护':''}
          ${weight.aliases.some(r=>r.pinned)?' · 已固定':''}</td></tr>`;
      }).join('')}</tbody></table></div>${weights.length?'':note('没有符合筛选条件的检查点')}
      <div class="row"><button data-prev ${page===0?'disabled':''}>上一页</button>
      <span>${weights.length} 个检查点</span><button data-next ${(page+1)*15>=weights.length?'disabled':''}>下一页</button></div>`;
      table.onclick=event=>{
        const button=event.target.closest('[data-weight]');
        if(button){
          selectWeight(visible[Number(button.dataset.weight)]);
          table.querySelector(`[data-weight="${button.dataset.weight}"]`)?.focus();
        }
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
    host.hidden=trash||!comparison.size;
    if(host.hidden)return;
    const cohorts=new Map();
    const selected=rows.filter(row=>comparison.has(JSON.stringify([seriesKey(row),row.id,row.sha256])));
    if(!selected.length){host.hidden=true;return;}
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
    const evaluation=uri('/evaluations',{id:row.experiment_id||'',stage:row.run_id,checkpoint:row.id});
    const train=uri('/training',{pretrained:row.id});
    const resume=uri('/training',{resume:row.id,experiment:row.experiment_id||'',group:row.group_id||''});
    const comparisonKey=JSON.stringify([active.key,row.id,row.sha256]);
    const keyMetrics=Object.keys(metricLabels);
    const evaluationRows=row.evaluations.map(ev=>({
      label:ev.model_output?'完整模型':outputLabel(ev.output_mode), scope:`${ev.split} · ${ev.scenes} 场景 · 修订 ${ev.revision}`,
      ...Object.fromEntries(keyMetrics.map(key=>[key,ev.metrics[key]?displayMetric(key,ev.metrics[key].value):
        key==='rtf'&&ev.timing_status!=='measured'?timingLabels[ev.timing_status]:'—'])),
    }));
    host.innerHTML=`<h3>检查点详情 · ${stepLabel(row)}</h3>
      <label>文件身份 <select id="model-alias">${options([...new Map(weight.aliases.map(r=>[r.id,`${checkpointRole(r.role)} · ${stepLabel(r)}`]))],row.id)}</select></label>
      <p>${esc(status(row))} · ${row.training_calibration?'训练内固定增益已启用':'模型默认输出来自主体网络'}</p>
      <dl class="exp-facts model-facts">
        <div><dt>模型与阵列</dt><dd>${esc(family(row))} · ${esc(row.mic_count)} MIC</dd></div>
        <div><dt>网络结构</dt><dd>${esc(structure(row)||'未记录结构细节')}</dd></div>
        <div><dt>参数量</dt><dd>${esc(row.parameters?.toLocaleString())}</dd></div>
        <div><dt>训练数据</dt><dd><a data-nav href="${esc(uri('/datasets',{id:row.dataset}))}">${esc(row.dataset)}</a></dd></div>
        <div><dt>本阶段配置预算</dt><dd>${row.configuration?.steps==null?'—':`${esc(row.configuration.steps.toLocaleString())} 步`}</dd></div>
        <div><dt>初始化来源</dt><dd>${esc(row.pretrained_source?.id||row.configuration?.warm_start||row.configuration?.resume||'无登记来源')}</dd></div>
      </dl>
      ${inferenceFlow(family(row),row.training_calibration?'内置固定增益':null)}
      ${row.training_calibration?`<details><summary>内置四区增益 · 冻结参数</summary>
        ${zoneGrid((_,index)=>esc(row.training_calibration.gains[index]))}</details>`:''}
      ${row.inference_variants?.length?`<details><summary>独立推理方案（${row.inference_variants.length}）</summary>
        ${row.inference_variants.map(variant=>`<div><strong>${esc(({ablate:'消融内置固定增益',append:'附加模块',replace:'替换内置固定增益'})[variant.operation])}</strong>
          ${inferenceFlow(family(row),variant.operation==='ablate'?null:variantName(variant,rows))}
          <a data-nav href="${esc(scene+'&output_mode='+encodeURIComponent(variant.id))}">试听此方案</a></div>`).join('')}</details>`:''}
      ${row.invalidation?note('已失效 · '+row.invalidation.reason):''}
      <div class="row">${!trash&&usable(row)?`<a data-nav href="${esc(scene)}">场景试听</a><a data-nav href="${esc(train)}">预训练初始化</a>
      <button id="model-pin">${row.pinned?'取消固定':'固定常用模型'}</button>`:''}
      ${!trash&&row.experiment_id?`<a data-nav href="${esc(evaluation)}">CPU 评测 / 补充指标</a>
        <a data-nav href="${esc(uri('/experiments',{id:row.experiment_id,tab:'training'}))}">实验训练记录</a>`:''}
      ${!trash&&usable(row)&&row.role==='latest'?`<a data-nav href="${esc(resume)}">加载断点续训配置</a>`:''}
      ${trash?'':`<button id="model-compare">${comparison.has(comparisonKey)?'移出对照':'加入实验组对照'}</button>`}
      ${row.can_invalidate?`<button id="model-invalidate" ${trash?'':'class="destructive"'}>${trash?'恢复运行…':'移入运行回收站…'}</button>`:''}
      <span role="status" id="model-action"></span></div>
      <details><summary>当前检查点的尺度恢复</summary>
      <p>默认部署 · ${row.training_calibration?'应用训练内固定增益':'输出主体网络预测'}</p>
      <p>${profiles.some(profile=>profile.profile.binding.weight_sha256===row.sha256)
        ?'存在权重相同的固定增益配置。正式评测根据数据和推理合同核对兼容性。'
        :'暂无绑定此权重的固定增益配置。'}</p></details>
      <section class="model-evaluation"><h3>正式科研评测</h3>
      ${table(evaluationRows,[['label','输出策略'],['scope','评测范围'],...keyMetrics.map(key=>[key,metricLabels[key]])])}
      ${row.evaluations.map(ev=>`<details><summary>${esc(outputLabel(ev.output_mode))} · ${ev.scenes} 场景 · 指标分布</summary>
      ${table(Object.entries(ev.metrics).map(([key,result])=>({metric:metricLabels[key]||key,
        mean:displayMetric(key,result.value),median:displayMetric(key,result.median),count:result.count})),
        [['metric','指标'],['mean','均值'],['median','中位数'],['count','有效样本']])}</details>`).join('')}</section>
      <details><summary>训练配置与权重引用</summary><button id="model-copy">复制 ID 和路径</button><pre>${esc(JSON.stringify(row,null,2))}</pre></details>`;
    el('#model-alias').onchange=event=>{checkpoint=event.target.value;store();renderCheckpoint();};
    el('#model-copy').onclick=async()=>{
      try {await navigator.clipboard.writeText(`${row.id}\n${row.local_path}`);el('#model-action').textContent='已复制';}
      catch(error){el('#model-action').textContent=error.message;}
    };
    const compare=el('#model-compare');
    if(compare)compare.onclick=()=>{
      if(comparison.has(comparisonKey))comparison.delete(comparisonKey);
      else comparison.add(comparisonKey);
      store();renderCheckpoint();renderComparison();
    };
    const manage=el('#model-invalidate');
    if(manage)manage.onclick=()=>{
      const dialog=document.createElement('dialog');
      dialog.className='research-dialog';
      dialog.setAttribute('aria-labelledby','run-trash-title');
      dialog.innerHTML=`<form>
        <h2 id="run-trash-title">${trash?'恢复训练运行':'移入运行回收站'}</h2>
        <p>${esc(owner(row))} · ${stepLabel(row)}</p><small>${esc(row.run_id)}</small>
        <p>${trash?'恢复后，该运行的检查点会重新出现在模型选择中。':'这次运行的全部检查点会退出日常模型选择。权重、日志和正式归档保留，可以从运行回收站恢复。'}</p>
        ${trash?'':`<label>失效原因 <textarea name="reason" maxlength="300" rows="3" required></textarea></label>`}
        <div class="row"><button type="button" autofocus>取消</button>
        <button type="submit" class="${trash?'':'destructive'}">${trash?'恢复运行':'移入回收站'}</button></div>
        <p role="status"></p></form>`;
      dialog.onclose=()=>dialog.remove();
      $('button[type=button]',dialog).onclick=()=>dialog.close();
      $('form',dialog).onsubmit=async event=>{
        event.preventDefault();
        event.submitter.disabled=true;
        try {
          await post('training-invalidation',{id:row.run_id,invalidated:!trash,reason:$('textarea',dialog)?.value||''});
          dialog.close();
          await models(view,query);
        }catch(error){
          $('[role=status]',dialog).textContent=error.message;
          event.submitter.disabled=false;
        }
      };
      view.append(dialog);
      dialog.showModal();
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
  view.querySelectorAll('[data-model-filter]').forEach(select=>{
    select.onchange=()=>{seriesPage=0;store();renderList();renderSeries();};
  });
  renderList();
  renderSeries();
  renderComparison();
}
