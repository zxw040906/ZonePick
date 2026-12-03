import { evaluationPanel } from './evaluations.js';
import {trainingConsole, storageConsole} from './console.js';
import { $, api, badge, chart, esc, hero, icon, note, num, options, panel, request, table, units, uri } from './ui.js';

const displayNames={aishell3:'AISHELL-3',librispeech:'LibriSpeech',dns_noise:'DNS 噪声',dns_rirs:'DNS RIR',mcvampire:'McVAMPIRE',cavemove:'CAVEMOVE'};
const experimentNames={
  'cabin-rir-cache':'车厢 RIR 与缓存验证','smoke-quality':'Smoke 数据质量检查','pilot-quality':'Pilot 数据质量检查',
  'pilot-classical-five-layouts':'五档 MIC 传统算法对照','pilot-neural-training':'四区 CNN 训练验证','pilot-neural-inference':'四区 CNN 推理验证'
};
const title = entry => experimentNames[entry.name] || entry.name;
const expLink = entry => uri('/experiments',{id:entry.experiment_id});
const metrics = [
  ['algorithm','算法'],['mic_count','MIC'],['si_sdr_db','SI-SDR (dB)',num],['si_sdri_db','SI-SDRi (dB)',num],
  ['rtf','RTF',v=>num(v,4)],['failures','失败行']
];
const empty = '当前归档没有保存该内容';
const card = (name, label, value, detail) => `<section class="panel tint summary"><span class="tile-icon">${icon(name)}</span><div><h3>${esc(label)}</h3><strong class="value">${esc(value)}</strong><small>${esc(detail)}</small></div></section>`;
const expCard = (entry, selected=false) => `<a class="experiment-card ${selected?'selected':''}" data-nav href="${esc(expLink(entry))}"><div class="row between"><strong>${esc(entry.experiment_id)}</strong>${badge(entry.status)}</div><h3>${esc(title(entry))}</h3><small>${esc(entry.dataset_version)} · ${esc(entry.category)} · ${esc(entry.date)}</small></a>`;
const memo = new Map();
async function archive(id, refresh=false) {
  if (!id) return null;
  if (refresh || !memo.has(id)) memo.set(id, await api('experiment',{id}));
  return memo.get(id);
}
const archiveList = () => request('/api/experiments');
const research = entry => entry.visibility !== 'development';
const newest = rows => [...rows].sort((a,b)=>b.experiment_id.localeCompare(a.experiment_id));
function compareRun(item) { return item?.runs.find(run=>new Set((run['summary.csv']||[]).map(row=>row.mic_count)).size>1); }
function datasetProgress(data) {
  const ids=[...new Set(['smoke_v1','pilot_v1',...data.versions.map(v=>v.id),...Object.keys(data.development_plans || {}),data.plan.version])];
  return ids.map(id=>{
    const actual=data.versions.find(v=>v.id===id);
    const planned=actual ? Object.values(actual.config.counts).reduce((a,b)=>a+b,0) : id===data.plan.version ? data.plan.counts.reduce((a,b)=>a+b,0) : data.development_plans?.[id];
    return `<div class="progress"><strong>${esc(id)}</strong>${planned?`<progress max="${planned}" value="${actual?.quality.scenes || 0}" aria-label="${esc(id)}"></progress>`:'<span></span>'}<small>${actual?`${actual.quality.scenes} / ${planned}`:planned?`未开始 / ${planned}`:'未开始'}</small></div>${actual?`<small>${actual.quality.scenes===planned?'质量报告齐备':'生成未完成'} · ${actual.config.development_validation?'开发划分':'正式划分'}</small>`:''}`;
  }).join('');
}
export async function dashboard(view) {
  const [data,entries,sys]=await Promise.all([api('datasets'),archiveList(),api('system')]);
  const list=entries.filter(research);
  const comparison=newest(list).find(e=>e.category==='comparisons'&&e.status==='completed'&&e.mic_counts.includes('|'));
  const trainingEntry=newest(list).find(e=>e.evaluation_protocol.startsWith('neural-training'));
  const latestEvaluation=newest(list).find(e=>e.evaluation_protocol.startsWith('four-zone'));
  const [comparisonDetail,trainingDetail]=await Promise.all([archive(comparison?.experiment_id),archive(trainingEntry?.experiment_id)]);
  const mainRun=compareRun(comparisonDetail);
  const history=trainingDetail?.runs.filter(r=>r.history?.length && r.metadata.environment.device?.startsWith('cuda')).flatMap(r=>r.history) || [];
  const count=data.versions.reduce((sum,v)=>sum+(v.quality.scenes || 0),0);
  view.innerHTML=hero('ZonePick','车载区域拾音科研平台','真实场景、实验档案与模型训练的统一科研工作台。',true)+
  `<div class="grid four">${card('db','数据集状态',`${count.toLocaleString()} 场景`,`${data.versions.length} 个生成版本 · ${data.resources.filter(r=>r.available).length} 个原始资源目录可用`)}
  ${card('layers','训练状态',sys.training?'运行中':'当前空闲',sys.training?.run_id || trainingEntry?.experiment_id || '暂无历史训练')}
  ${card('chart','最近评测',latestEvaluation?.experiment_id || '暂无',latestEvaluation?.dataset_version || '等待评测')}
  ${card('folder','实验档案',`${list.length} 条实验`,newest(list)[0]?.experiment_id || '暂无实验')}</div>
  <div class="grid dashrow">${panel('target','基准评测进展','Benchmark Progress',datasetProgress(data))}
  ${panel('flask','最近实验','Latest Experiments',`<div class="grid ${list.length>1?'three':''}">${newest(list).slice(0,3).map(item=>expCard(item)).join('') || note('暂无实验')}</div>`)}</div>
  <div class="grid dashbottom">${panel('chart','性能对比','Performance Comparison',mainRun?`<div class="row between"><small>${esc(comparison.experiment_id)} · ${esc(comparison.dataset_version)} · ${esc(comparison.evaluation_protocol)}</small><select id="dash-metric" aria-label="性能指标"><option value="si_sdr_db">SI-SDR</option><option value="si_sdri_db">SI-SDRi</option></select></div><div id="dash-chart"></div>`:note('暂无可比的多布局实验'))}
  ${panel('layers','模型验证','Model Validation',history.length?chart(history,{x:'step',y:'loss',group:'split',label:'步数',unit:'L1 Loss'}):note('暂无验证历史'))}</div>`;
  const control=$('#dash-metric',view);
  if(control) {
    const render=()=>{$('#dash-chart',view).innerHTML=chart(mainRun['summary.csv'],{y:control.value,unit:control.selectedOptions[0].text+' (dB)'});};
    control.onchange=render;render();
  }
}
function heatmap(matrix) {
  if (!matrix) return note('此运行没有串扰矩阵');
  const regions=['FL','FR','RL','RR'], values=matrix.values;
  const scale=Math.max(1e-12,...values.flat());
  return `<small>输出区 × 参考区 · ${esc(matrix.metric)}</small><div class="table-wrap"><table class="heat"><tr><th></th>${regions.map(z=>`<th style="color:var(--${z.toLowerCase()})">${z}</th>`).join('')}</tr>${values.map((row,i)=>`<tr><th style="color:var(--${regions[i].toLowerCase()})">${regions[i]}</th>${row.map(v=>`<td style="background:rgba(42,98,235,${Math.min(.65,.05+.6*v/scale)})">${num(v,3)}</td>`).join('')}</tr>`).join('')}</table></div>`;
}
export async function experiments(view, query) {
  const list=newest(await archiveList());
  const filterKeys=[['category','分类'],['dataset_version','数据版本'],['algorithm','算法'],['mic_counts','MIC'],['status','状态']];
  const linked=list.find(entry=>entry.experiment_id===query.get('id'));
  const stored=linked ? {} : JSON.parse(sessionStorage.getItem('zonepick.experiments')||'{}');
  const scope=linked && !research(linked) ? 'development' : 'research';
  const split=(entry,key)=>entry[key]?.split('|').filter(Boolean)||[];
  view.innerHTML=hero('实验评测','Experiments','查阅实验配置、可复现结果和历史运行。')+
  `<p><a data-nav href="/training#job-select">查看本地待处理运行 →</a></p>`+
  `<div class="panel toolbar" id="filters"><label>档案范围 <select id="filter-scope">${options([['research','正式科研'],['development','开发验证']],scope)}</select></label><label>实验 ID <input id="filter-id" placeholder="EXP-…" value="${esc(stored.id||'')}"></label>
  ${filterKeys.map(([key,label])=>`<label>${label}<select id="filter-${key}">${options([['','全部'],...[...new Set(list.flatMap(e=>split(e,key)))].sort()],stored[key])}</select></label>`).join('')}
  <label>运行日期 <input id="filter-date" type="date" value="${esc(stored.date||'')}"></label><button id="filter-reset">重置</button></div>
  <div class="grid experiments"><div class="panel"><h2>实验列表 <small id="result-count"></small></h2><div class="stack" id="experiment-list"></div></div><div class="stack" id="experiment-detail"></div></div>`;
  const el=selector=>$(selector,view);
  let selected=query.get('id') || list[0]?.experiment_id;
  async function show(id) {
    selected=id;
    history.replaceState({},'',uri('/experiments',{id}));
    const target=el('#experiment-detail');
    target.innerHTML=note('正在读取实验…');
    try {
      const detail=await archive(id,true);
      if(selected!==id)return;
      const entry=detail.experiment;
      const best=compareRun(detail) || detail.runs.at(-1);
      target.innerHTML=`<section class="panel"><div class="row between"><h2>${icon('flask')} ${esc(id)} · ${esc(detail.description?.match(/^# (.+)$/m)?.[1] || title(entry))}</h2>${badge(entry.status)}</div>
      <div class="row"><span class="chip">${esc(entry.dataset_version)}</span><span class="chip">${esc(entry.evaluation_protocol)}</span><span class="chip">${esc(entry.category)}</span></div>
      <details open><summary>研究问题与实验说明</summary><pre>${esc(detail.description)}</pre></details>
      <label>运行记录 <select id="exp-run">${options(detail.runs.map(run=>[run.metadata.run_id,run.metadata.run_id]),best?.metadata.run_id)}</select></label></section>${entry.evaluation_protocol==='neural-training-validation-v1'?'<div id="experiment-eval"></div>':''}<div id="run-detail" class="stack"></div>`;
      evaluationPanel(el('#experiment-eval'),id,query.get('stage'));
      const select=el('#exp-run');
      const render=()=>{
        const run=detail.runs.find(r=>r.metadata.run_id===select.value);
        if(!run){el('#run-detail').innerHTML=note('暂无运行记录');return;}
        const rows=run['summary.csv']||[], matrix=run['crosstalk_matrix.json']||{};
        const download=name=>uri('/api/v2/export',{id,run:run.metadata.run_id,file:name});
        el('#run-detail').innerHTML=`${run.stage_review?panel('folder','阶段说明','',`<pre>${esc(run.stage_review)}</pre>`):''}<div class="grid two">
        ${panel('chart','MIC 数量与性能','Performance',`<div class="row"><select id="experiment-metric" aria-label="指标"><option value="si_sdr_db">SI-SDR</option><option value="si_sdri_db">SI-SDRi</option><option value="rtf">RTF</option></select><select id="experiment-algorithm" aria-label="算法">${options([['','全部算法'],...new Set(rows.map(r=>r.algorithm))])}</select></div><div id="experiment-chart"></div>`)}
        ${panel('chart','四区串扰','Crosstalk',`<select id="heat-condition" aria-label="串扰条件">${options(Object.keys(matrix))}</select><div id="heatmap"></div>`)}</div>
        ${panel('chart','算法对比','Summary',table(rows,metrics))}
        ${run['per_zone_metrics.csv']?panel('chart','逐区指标','Four Zones',`<details><summary>展开逐区明细</summary>${table(run['per_zone_metrics.csv'],[['zone','区域'],...metrics])}</details>`):''}
        ${run.files.includes('per_scene_metrics.csv')?panel('chart','逐场景指标','Scene Metrics',`<details id="scene-metrics-detail"><summary>展开分页明细</summary><div id="scene-metrics-table"></div><div class="row"><button id="scene-metrics-prev">上一页</button><span id="scene-metrics-page"></span><button id="scene-metrics-next">下一页</button></div></details>`):''}
        ${run.history?.length?panel('chart','训练历史','Training History',chart(run.history,{x:'step',y:'loss',group:'split',label:'步数',unit:'Loss'})):''}
        ${panel('folder','归档信息与导出','Archive',`<div class="row">${run.files.map(name=>`<a class="chip" href="${esc(download(name))}" download="${esc(name)}">${esc(name)} ↓</a>`).join('')}</div>
        <details><summary>配置、提交与检查点</summary><pre>${esc(JSON.stringify({metadata:run.metadata,config:run.config,statistics:run['statistics.json']},null,2))}</pre></details>
        <details><summary>归档图表（${run.figures.length}）</summary><div class="gallery">${run.figures.filter(f=>f.endsWith('.png')).map(name=>`<div><a href="${esc(download(name))}" target="_blank" rel="noopener"><img loading="lazy" src="${esc(download(name))}" alt="${esc(name)}"></a><a href="${esc(download(name.replace(/png$/,'svg')))}" download>SVG ↓</a></div>`).join('') || note(empty)}</div></details>`)}
        ${run.attachments?.length?panel('wave','本地实验附件','',run.attachments.map(name=>`<p><a href="${esc(uri('/api/v2/attachment',{id,run:run.metadata.run_id,file:name}))}" download="${esc(name)}">${esc(name)} ↓</a></p>`).join('')):''}
        ${run.diagnostic_listening ? panel('wave','未训练模型的 CPU 诊断试听','',`<p class="muted">随机初始化，0 步训练。只验证音频通路，无法用于性能结论。</p><div class="grid two">${['mixture','FL','FR','RL','RR','FL-reference','FR-reference','RL-reference','RR-reference'].map(name=>`<div>${esc(name)}<audio controls preload="none" src="${esc(uri('/api/v2/diagnostic-audio',{id,run:run.metadata.run_id,name}))}"></audio></div>`).join('')}</div>`) : panel('wave','试听样例','Audio',`<p class="muted">该历史归档未保存试听音频。可使用同数据版本打开场景试听。</p><a data-nav href="${esc(uri('/scene',{dataset:entry.dataset_version,mic:run.metadata.mic_counts[0] || 8,algorithm:rows[0]?.algorithm || 'identity'}))}">前往场景试听 →</a>`)}`;
        const metric=el('#experiment-metric'), algorithm=el('#experiment-algorithm'), heat=el('#heat-condition');
        const plot=()=>{el('#experiment-chart').innerHTML=chart(rows.filter(r=>!algorithm.value||r.algorithm===algorithm.value),{y:metric.value,unit:metric.selectedOptions[0].text});};
        metric.onchange=algorithm.onchange=plot;plot();
        const matrixPlot=()=>{el('#heatmap').innerHTML=heatmap(matrix[heat.value]);};
        heat.onchange=matrixPlot;matrixPlot();
        const sceneMetrics=el('#scene-metrics-detail');
        if(sceneMetrics){
          let page=1, token=0;
          const previous=el('#scene-metrics-prev'), next=el('#scene-metrics-next');
          const load=async()=>{
            if(!sceneMetrics.open)return;
            const current=++token,target=el('#scene-metrics-table');
            previous.disabled=next.disabled=true;
            try {
              const data=await api('scene-metrics',{id,run:run.metadata.run_id,page,algorithm:algorithm.value});
              if(current!==token || !target.isConnected)return;
              target.innerHTML=table(data.rows,[['scene_id','场景'],['zone','区域'],['snr_db','SNR',num],...metrics]);
              el('#scene-metrics-page').textContent=`第 ${page} 页 · ${data.total} 行`;
              previous.disabled=page<=1;next.disabled=page*data.page_size>=data.total;
            }catch(error){if(current===token)target.innerHTML=note(error.message,true);}
          };
          sceneMetrics.ontoggle=load;previous.onclick=()=>{page--;load();};next.onclick=()=>{page++;load();};
          algorithm.onchange=()=>{plot();page=1;load();};
        }
      };
      select.onchange=render;render();
    } catch(error){if(selected===id) target.innerHTML=note(error.message,true);}
  }
  function filter() {
    const id=el('#filter-id').value.trim().toUpperCase(), date=el('#filter-date').value;
    const values=Object.fromEntries(filterKeys.map(([key])=>[key,el(`#filter-${key}`).value]));
    sessionStorage.setItem('zonepick.experiments',JSON.stringify({id,date,...values}));
    const matches=list.filter(e=>(research(e)?'research':'development')===el('#filter-scope').value&&e.experiment_id.includes(id)&&(!date||e.date===date)&&Object.entries(values).every(([key,value])=>!value||split(e,key).includes(value)));
    el('#result-count').textContent=`${matches.length} 项`;
    el('#experiment-list').innerHTML=matches.map(entry=>expCard(entry,entry.experiment_id===selected)).join('')||note('没有匹配的实验');
    if(!matches.length) {selected=null;el('#experiment-detail').innerHTML=note('请选择匹配的实验');}
    else if(!matches.some(entry=>entry.experiment_id===selected)) show(matches[0].experiment_id);
  }
  el('#filters').oninput=filter;
  el('#filter-reset').onclick=()=>{el('#filters').querySelectorAll('select,input').forEach(input=>input.value='');el('#filter-scope').value='research';filter();};
  filter();
  if(selected && !el('#experiment-detail').innerHTML) await show(selected);
}
export async function training(view) {
  const list=await archiveList();
  const entries=newest(list).filter(e=>e.evaluation_protocol.startsWith('neural-training') ||
    e.evaluation_protocol==='spatialnet-cpu-contract-v1');
  let detail, archiveRequest=0;
  view.innerHTML=hero('模型训练','Training','配置并启动训练，查看指标与保存实验。')+
  `<div id="training-series"></div><div id="training-console"></div><div id="live-training" class="grid"></div><div class="panel toolbar"><label>历史训练实验 <select id="training-experiment"></select></label><label>历史运行 <select id="training-run"></select></label><button id="training-refresh">刷新状态</button></div><div id="training-content"></div>`;
  const seriesPanel=$('#training-series',view);
  seriesPanel.innerHTML=panel('layers','连续训练系列','',`<div class="toolbar">
    <label>训练用途 <select id="series-scope">${options([['research','科研训练'],['development','开发测试']],'research')}</select></label>
    <label>训练系列 <select id="series-select"></select></label>
    <button id="series-refresh">刷新系列</button>
    </div><div id="series-detail"></div>`);
  const seriesScope=$('#series-scope',seriesPanel), seriesSelect=$('#series-select',seriesPanel);
  const seriesDetail=$('#series-detail',seriesPanel);
  let seriesList=[];
  function renderSeries() {
    const series=seriesList.find(item=>item.id===seriesSelect.value);
    if(!series){seriesDetail.innerHTML=note('此筛选下暂无连续训练记录。');return;}
    const checkpoint=value=>value ? `<p>${esc(value.id)} <small>SHA-256 ${esc(value.sha256 || '—')}</small></p>` : '—';
    const validation=series.history.filter(row=>row.split==='val');
    seriesDetail.innerHTML=`<p><strong>${series.step} 累计步 · ${num(series.epoch,2)} Epoch</strong> · ${esc(series.dataset)} · ${series.mic_count} MIC</p>
      <div class="grid two">${panel('chart','训练与验证损失','train_mean 为训练窗口均值，val 为实际验证。',chart(series.history,{x:'step',y:'loss',group:'split',label:'累计步数',unit:'Loss'}))}
      ${panel('chart','验证 SI-SDRi','',chart(validation,{x:'step',y:'si_sdri_db',group:'split',label:'累计步数',unit:'SI-SDRi (dB)'}))}</div>
      ${table(validation,[['step','累计步'],['loss','Val Loss',v=>num(v,5)],['si_sdr_db','SI-SDR (dB)',num],['si_sdri_db','SI-SDRi (dB)',num],['empty_power','空区功率',v=>num(v,6)]])}
      <details><summary>最佳与最新检查点</summary><strong>最佳（同验证样本）</strong>${checkpoint(series.best)}<strong>最新</strong>${checkpoint(series.latest)}</details>
      ${series.stages.map(stage=>`<details><summary>Stage ${String(stage.number).padStart(2,'0')} · ${stage.start_step}–${stage.end_step} 步 · ${stage.experiment_id ? esc(stage.experiment_id) : esc(({pending:'待归档',running:'训练中',failed:'失败'})[stage.status] || stage.status)}</summary>
        <p>${esc(stage.run_id)} · ${esc(stage.precision || '')} · ${esc(stage.note || '')}</p>
        ${stage.parent_checkpoint?`<p>父检查点 ${esc(stage.parent_checkpoint)} <small>SHA-256 ${esc(stage.parent_sha256 || '—')}</small></p>`:''}
        <pre>${esc(JSON.stringify(stage.config,null,2))}</pre>
        ${stage.experiment_id?`<a data-nav href="${esc(uri('/experiments',{id:stage.experiment_id}))}">查看正式档案</a>`:''}
        </details>`).join('')}<div data-series-eval></div>`;
    const stage=series.stages.findLast(item=>item.experiment_id);
    if(stage) evaluationPanel($('[data-series-eval]',seriesDetail),stage.experiment_id,stage.run_id);
  }
  function filterSeries() {
    const filtered=seriesList.filter(item=>item.visibility===seriesScope.value);
    seriesSelect.innerHTML=options(filtered.map(item=>[item.id,item.id]),seriesSelect.value);
    renderSeries();
  }
  async function refreshSeries() {
    try {seriesList=await api('training-series');filterSeries();}
    catch(error){seriesDetail.innerHTML=note(error.message,true);}
  }
  seriesScope.onchange=()=>{filterSeries();filterArchives();};
  seriesSelect.onchange=renderSeries;
  $('#series-refresh',seriesPanel).onclick=refreshSeries;
  const select=$('#training-run',view), archiveSelect=$('#training-experiment',view);
  async function loadArchive() {
    const request=++archiveRequest, id=archiveSelect.value;
    try {
      const next=await archive(id,true);
      if (request!==archiveRequest) return;
      detail=next;
      const selected=detail?.runs.findLast(r=>r.history?.length && r.metadata.checkpoint) || detail?.runs.at(-1);
      select.innerHTML=options(detail?.runs.map(r=>r.metadata.run_id)||[],selected?.metadata.run_id);
      render();
    } catch(error) {
      if (request===archiveRequest) $('#training-content',view).innerHTML=note(error.message,true);
    }
  }
  function filterArchives() {
    const visible=entries.filter(item=>research(item)===(seriesScope.value==='research'));
    archiveSelect.innerHTML=options(visible.map(item=>[item.experiment_id,item.experiment_id+' · '+title(item)]),archiveSelect.value);
    return loadArchive();
  }
  archiveSelect.onchange=loadArchive;
  function render() {
    const run=detail?.runs.find(r=>r.metadata.run_id===select.value), target=$('#training-content',view);
    if(!run){target.innerHTML=note('暂无历史训练');return;}
    const meta=run.metadata, stats=run['statistics.json']||{}, history=run.history||[];
    const rows=detail.runs.filter(r=>r.metadata.checkpoint).map(r=>({id:r.metadata.checkpoint.id,step:r['statistics.json']?.best_checkpoint_step??r.metadata.training_steps,val:r['statistics.json']?.best_val_loss??r['statistics.json']?.last_val_loss,date:r.metadata.date}));
    target.innerHTML=`<div class="grid training-top">${card('folder','运行与状态',meta.run_id,meta.status)}${card('db','数据版本与布局',meta.dataset_version,`${meta.mic_counts.join('/')} MIC`)}${card('cpu','模型与设备',meta.model?.name||'—',meta.environment.gpu||meta.environment.device)}</div>
    <div class="grid two">${panel('chart','训练 / 验证损失','Train / Val Loss',chart(history,{x:'step',y:'loss',group:'split',label:'Optimizer Step',unit:'Loss'}))}
    ${panel('target','训练记录','Run Summary',table([
      {metric:'实际优化步',value:stats.train_steps ?? meta.training_steps},{metric:'验证损失',value:num(stats.last_val_loss,5)},
      {metric:'GPU 峰值显存',value:units(stats.device_memory_peak_bytes)},{metric:'参数量',value:stats.parameters},
      {metric:'耗时',value:stats.elapsed_s==null?'—':`${num(stats.elapsed_s)} s`},{metric:'失败原因',value:stats.failure}
    ],[['metric','记录'],['value','值']]))}</div>
    <div class="grid two">${panel('folder','历史检查点','Checkpoints',table(rows,[['id','检查点 ID'],['step','Step'],['val','Val Loss',v=>num(v,5)],['date','日期']]))}
    ${panel('layers','TensorBoard 与试听','Monitoring',`<p>当前历史训练未保存逐阶段试听音频。</p><p><a data-nav href="${esc(uri('/scene',{dataset:meta.dataset_version,split:'val',mic:meta.mic_counts[0],algorithm:meta.model?.name||'neural_baseline_v0',checkpoint:meta.checkpoint?.id||''}))}">在验证集试听本地检查点 →</a></p><details><summary>启动 TensorBoard 与 SSH 转发</summary><pre>tensorboard --logdir runs --host 127.0.0.1 --port 6006
在 VS Code Remote-SSH 的“端口”标签转发 6006，再访问本地 http://127.0.0.1:6006</pre></details>`)}</div>`;
  }
  async function refresh() {
    const block=$('#live-training',view);
    try {
      const {training: active}=await api('system');
      block.innerHTML=panel('target','训练进度','Training Progress',active?`<p>${esc(active.run_id)} · Step ${active.step} / ${active.target_step}</p><progress max="${active.target_step}" value="${active.step}"></progress><p>${esc(active.model)} · ${esc(active.dataset)} · GPU ${esc(active.gpu_uuid || active.device)} · ${esc(active.precision)}</p>
      <small>Epoch ${active.epoch} · ${num(active.speed)} step/s · ETA ${num(active.eta,1)} s</small>
      <p>Train Loss ${num(active.loss,5)} · Val Loss ${num(active.validation_loss,5)} · Val SI-SDR ${num(active.val_si_sdr_db)} dB · SI-SDRi ${num(active.val_si_sdri_db)} dB · 空区功率 ${num(active.val_empty_power,6)}</p>
      <p>LR ${num(active.lr,6)} · 梯度范数 ${num(active.gradient_norm)} · 峰值显存 ${units(active.device_memory_peak_bytes)} · ${num(active.step_seconds,3)} s/step</p>
      <small>最佳检查点 ${esc(active.best_checkpoint)}</small>`:note('当前未检测到 ZonePick 活动训练。下方为历史运行。'));
    }catch(error){block.innerHTML=note(error.message,true);}
  }
  select.onchange=render;await Promise.all([filterArchives(),refreshSeries()]);$('#training-refresh',view).onclick=refresh;
  await refresh();
  const disposeConsole=await trainingConsole($('#training-console',view), async()=>{await refreshSeries();await loadArchive();});
  const timer=setInterval(refresh,10000);
  return ()=>{clearInterval(timer);disposeConsole();};
}
export async function datasets(view) {
  const data=await api('datasets');
  view.innerHTML=hero('数据集管理','Datasets','检查原始资源、生成规模和划分完整性。')+
  `<div class="grid two">${panel('db','核心原始资源','Raw Resources',table(Object.entries(displayNames).map(([id,name])=>({name,state:data.resources.find(item=>item.id===id)?.available?'目录可用':'未配置或不可用'})),[['name','来源'],['state','状态']]))}
  ${panel('target','Benchmark 进度','Dataset Versions',datasetProgress(data))}</div>
  <div class="grid two">${data.versions.map(v=>{
    const q=v.quality,c=v.config;
    return panel('db',v.id,c.domain,`<p class="row"><span class="chip">${q.scenes} 场景</span><span class="chip">${c.sample_rate} Hz</span><span class="chip">${num(c.samples/c.sample_rate,1)} s / 场景</span><span class="chip">${units(q.bytes)}</span></p>
    ${table(Object.entries(c.counts).map(([split,count])=>({split,count,speakers:q.speakers?.[split]})),[['split','划分'],['count','场景数'],['speakers','说话人']])}
    <p class="muted">平均活动 ${q.activity_mean==null?'—':num(q.activity_mean*100,1)+'%'} · 平均重叠 ${q.overlap_mean==null?'—':num(q.overlap_mean*100,1)+'%'}</p><p class="muted">语言分布 ${Object.entries(q.languages||{}).map(([key,value])=>`${esc(key)} ${value}`).join(' · ')}</p>
    <p class="muted">说话人交集 ${esc(q.speaker_overlap)} · 语音交集 ${esc(q.speech_path_overlap)} · 噪声交集 ${esc(q.noise_recording_overlap)}</p>
    <a data-nav href="${esc(uri('/scene',{dataset:v.id,split:'test',scene:'test-000000'}))}">浏览场景 →</a>`);
  }).join('')}</div>`;
}
export async function system(view) {
  const state=await api('system');
  const software=[{name:'Python',version:state.python},...Object.entries(state.packages).map(([name,version])=>({name,version}))];
  view.innerHTML=hero('运行环境','System','查看主机资源、软件依赖与工作区版本。')+
  `<div class="grid four">${card('cpu','处理器',state.cpu,'服务器 CPU')}${card('layers','内存',units(state.memory.MemTotal),`可用 ${units(state.memory.MemAvailable)}`)}${card('db','磁盘',units(state.disk.total),`可用 ${units(state.disk.free)}`)}${card('folder','Git',state.git,`${state.branch || '游离 HEAD'} · 本地跟踪 ${state.upstream || '无'}`)}</div>
  <div class="grid two">${panel('cpu','物理 GPU','Host Resources',table(state.gpu,[['index','设备'],['name','型号'],['used','已用 MiB'],['total','总 MiB'],['utilization','利用率 %']])+`<p class="muted">主机总占用包含其他任务。ZonePick 默认训练预算为单卡。项目当前任务：${esc(state.training?.run_id || '未检测到')}。</p>`)}
  ${panel('layers','科研依赖','Runtime',table(software,[['name','包'],['version','已安装版本']]))}</div><div id="storage-console"></div>`;
  storageConsole($('#storage-console',view));
}
