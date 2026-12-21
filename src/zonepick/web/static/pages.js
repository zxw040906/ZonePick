import {metrics as scoreMetrics, timingMetrics, displayMetric, monitorPower} from './evaluation-metrics.js';
import {seriesLabel} from './models.js';
import { archivePanel, bindEvidence, runLabel } from './archive-evidence.js';
import { experimentGroups } from './groups.js';
import { algorithms, routes, markdown, description, editResearch, manageTags, confirmTrash } from './research.js';
import { trainingCharts } from './training-charts.js';
import { evaluationPanel, metricBars } from './evaluations.js';
import {trainingConsole, storageConsole} from './console.js';
import { activeTask, taskKinds, taskProgress, taskRows } from './tasks.js';
import { taskLink } from './shell.js';
import { $, api, archiveDownloadName, badge, chart, compareExperiments, compareSeries, esc, experimentLabel, groupedOptions, hero, icon, naturalOrder, note, num, options, panel, post, table, units, uri } from './ui.js';

const displayNames={aishell3:'AISHELL-3',librispeech:'LibriSpeech',dns_noise:'DNS 噪声',dns_rirs:'DNS RIR',mcvampire:'McVAMPIRE',cavemove:'CAVEMOVE'};
const title = entry => entry.title || entry.name;
const archiveLabels = Object.fromEntries([
  ['algorithm','算法'],['mic_count','MIC'],['scene_id','场景'],['zone','区域'],['snr_db','混合 SNR (dB)'],
  ['rows','行数'],['failures','失败行'],['failure','推理失败'],['perceptual_error','感知指标错误'],
  ...scoreMetrics,...timingMetrics,['rtf','归档 RTF'],
]);
const numericArchiveFields=new Set([...scoreMetrics,...timingMetrics].map(([key])=>key));
const archiveColumns = keys => [...new Set([
  ...Object.keys(archiveLabels).filter(key=>keys.includes(key)),...keys,
])].map(key=>[
  key,archiveLabels[key]||key,key==='algorithm'?value=>algorithms[value]||value:
    numericArchiveFields.has(key)
      ?value=>displayMetric(key,value):undefined,
]);
const keysOf = rows => rows.flatMap(Object.keys);
const empty = '当前归档没有保存该内容';
const card = (name, label, value, detail) => `<section class="panel tint summary"><span class="tile-icon">${icon(name)}</span><div><h3>${esc(label)}</h3><strong class="value">${esc(value)}</strong><small>${esc(detail)}</small></div></section>`;
const researchBadge=status=>badge(status,status==='running'?'研究中':'');
const expCard = (entry, selected=false, path='/experiments') => `<a class="experiment-card ${selected?'selected':''}" ${selected?'aria-current="page"':''} data-experiment-id="${esc(entry.experiment_id)}" data-nav href="${esc(uri(path,{id:entry.experiment_id}))}"><div class="row between"><strong>${esc(entry.number||entry.experiment_id)}</strong>${researchBadge(entry.status)}</div><h3>${esc(title(entry))}</h3><small>${esc(entry.dataset_version)} · ${esc(routes[entry.route]||'公共研究')} · ${esc(entry.date)}</small></a>`;
const memo = new Map();
async function archive(id, refresh=false) {
  if (!id) return null;
  if (refresh || !memo.has(id)) memo.set(id, await api('experiment',{id}));
  return memo.get(id);
}
const archiveList = async () => (await api('research')).experiments;
const research = entry => entry.visibility !== 'development';
const numberOf = (entries,id) => entries.find(entry=>entry.experiment_id===id)?.number||id;
const recent = rows => [...rows].sort((a,b)=>(b.date||"").localeCompare(a.date||"") || (b.created_at||"").localeCompare(a.created_at||""));
const newest = rows => [...rows].sort((a,b)=>(b.number||b.experiment_id).localeCompare(a.number||a.experiment_id));
function compareRun(item) { return item?.runs.find(run=>(run.display?.state||'active')==='active' && new Set((run['summary.csv']||[]).map(row=>row.mic_count)).size>1); }
function datasetProgress(data) {
  const ids=[...new Set(['smoke_v1','pilot_v1',...data.versions.map(v=>v.id),...Object.keys(data.development_plans || {}),data.plan.version])];
  return ids.map(id=>{
    const actual=data.versions.find(v=>v.id===id);
    const planned=actual ? Object.values(actual.config.counts).reduce((a,b)=>a+b,0) : id===data.plan.version ? data.plan.counts.reduce((a,b)=>a+b,0) : data.development_plans?.[id];
    return `<div class="progress"><strong>${esc(id)}</strong>${planned?`<progress max="${planned}" value="${actual?.quality.scenes || 0}" aria-label="${esc(id)}"></progress>`:'<span></span>'}<small>${actual?`${actual.quality.scenes} / ${planned}`:planned?`未开始 / ${planned}`:'未开始'}</small></div>${actual?`<small>${actual.quality.scenes===planned?'质量报告齐备':'生成未完成'} · ${actual.config.development_validation?'开发划分':'正式划分'}</small>`:''}`;
  }).join('');
}
export async function dashboard(view) {
  const [data,entries,models]=await Promise.all([api('datasets'),archiveList(),api('models').catch(()=>null)]);
  const list=entries.filter(research);
  const main=list.find(entry=>entry.number==='EXP-0012'&&['planned','running'].includes(entry.status))||
    newest(list).find(entry=>['running','planned'].includes(entry.status))||newest(list)[0];
  const groupsResult=main?api('research-groups',{id:main.experiment_id}).catch(()=>null):Promise.resolve([]);
  const comparison=recent(list).find(e=>e.category==='comparisons'&&e.status==='completed'&&e.mic_counts.includes('|'));
  const trainingEntry=recent(list).find(e=>e.evaluation_protocol.startsWith('neural-training'));
  const latestEvaluation=recent(list).find(e=>e.evaluation_protocol.startsWith('four-zone'));
  const [comparisonDetail,trainingDetail,groups]=await Promise.all([archive(comparison?.experiment_id),archive(trainingEntry?.experiment_id),groupsResult]);
  const mainRun=compareRun(comparisonDetail);
  const trainingRun=trainingDetail?.runs.filter(r=>r.history?.length).sort((a,b)=>b.metadata.date.localeCompare(a.metadata.date))[0];
  const history=trainingRun?.history.filter(row=>row.split==='val') || [];
  const loss=trainingRun?.config?.train?.loss;
  const lossLabel={l1:'L1 Loss',mse:'MSE Loss',zone_si_sdr:'四区联合 Loss'}[loss] || '验证 Loss';
  const weightCounts=group=>new Set((models||[]).filter(row=>row.group_id===group.id&&row.exists&&!row.integrity_error)
    .map(row=>row.verified_sha256||row.id)).size;
  const workingGroups=[...(groups||[])].filter(group=>!group.archived).sort((a,b)=>Number(b.role==='baseline')-Number(a.role==='baseline')||naturalOrder(a.name,b.name));
  const mainHref=main?uri('/experiments',{id:main.experiment_id,tab:'groups'}):'/experiments';
  const primaryVersion=data.versions.find(row=>row.id===(main?.plan?.dataset||main?.dataset_version));
  view.innerHTML=`<section class="hero overview-header">
    <div><h1>项目总览</h1><p>查看科研实验、模型训练和数据集的最新状态。</p></div>
    <nav class="toolbar quick-links" aria-label="常用操作">
      <a class="primary-link" data-nav href="/experiments">${icon('flask')}科研实验</a>
      <a data-nav href="/training">${icon('layers')}配置训练</a>
      <a data-nav href="/models">${icon('folder')}模型库</a>
      <a data-nav href="/scene">${icon('wave')}场景试听</a>
    </nav>
  </section>
  ${main?`<section class="panel overview-lead"><div class="row between"><div class="row"><span class="exp-number">${esc(main.number)}</span>${researchBadge(main.status)}</div>
    <a data-nav href="${esc(mainHref)}">打开实验组</a></div><h2>${esc(title(main))}</h2>
    ${(main.plan?.dataset||main.dataset_version)?`<a data-nav href="${esc(uri('/datasets',{id:main.plan?.dataset||main.dataset_version}))}">${esc(main.plan?.dataset||main.dataset_version)} · ${primaryVersion?.quality?.scenes==null?'待核对场景规模':`${primaryVersion.quality.scenes.toLocaleString()} 场景`}</a>`:''}
    <div class="overview-arrays">${workingGroups.map(group=>{
      const count=weightCounts(group);
      return `<article class="overview-array" data-overview-group="${esc(group.id)}"><small>${esc(group.name)}</small><strong>${group.config.mic_count} MIC · ${esc(algorithms[group.config.model_name]||group.config.model_name)}</strong>
        <p>计划新增 ${esc(group.config.steps)} 步 · ${models?(count?`${count} 份可用权重`:'无已登记权重'):'检查点状态不可用'}</p>
        <a data-nav href="${esc(uri('/training',{experiment:main.experiment_id,group:group.id}))}">配置训练</a>
        ${count?`<a data-nav href="${esc(uri('/models',{group:group.id}))}">查看模型</a>`:''}</article>`;
    }).join('')||note(groups?'尚无已保存的实验组。':'实验组状态读取失败。')}</div></section>`:''}
  <div class="grid two overview-operations"><div id="overview-tasks">${panel('layers','任务与近期完成','',note('正在读取任务…'))}</div><div id="overview-resources">${panel('cpu','运行资源','',note('正在读取主机状态…'))}</div></div>
  <div class="grid dashrow overview-work">${panel('target','数据集生成进度','',datasetProgress(data))}
  ${panel('flask','最近实验','Latest Experiments',`<div class="overview-recent">${recent(list).slice(0,3).map(item=>expCard(item)).join('') || note('暂无实验')}</div>`)}</div>
  <div class="grid dashbottom">${panel('chart','性能对比','Performance Comparison',mainRun?`<div class="row between"><small>${esc(comparison.number||comparison.experiment_id)} · ${esc(comparison.dataset_version)} · ${esc(comparison.evaluation_protocol)}</small><select id="dash-metric" aria-label="性能指标"><option value="si_sdr_db">SI-SDR</option><option value="si_sdri_db">SI-SDRi</option></select></div><div id="dash-chart"></div>`:note('暂无可比的多布局实验'))}
  ${panel('layers','模型验证','Model Validation',history.length?
    `<p class="muted">${esc(trainingEntry.number||trainingEntry.experiment_id)} · ${esc(trainingRun.metadata.mic_counts?.join('/')||'—')} MIC · 训练内验证</p>`+
    chart(history,{x:'step',y:'loss',group:'split',label:'步数',unit:lossLabel,numeric:true}):note('暂无验证历史'))}</div>`;
  let refreshingOperations=false;
  async function refreshOperations() {
    if(refreshingOperations||document.hidden||!view.isConnected)return;
    refreshingOperations=true;
    const [taskResult,resourceResult]=await Promise.allSettled([api('tasks',{compact:1}),api('system',{view:'summary'})]);
    refreshingOperations=false;
    if(!view.isConnected)return;
    const resources=resourceResult.value;
    const tasks=taskRows(taskResult.value);
    const active=tasks.filter(activeTask);
    const completed=tasks.filter(row=>['archived','completed','reused'].includes(row.status)).slice(0,2);
    const describe=row=>{
      const ref=taskLink(row);
      const exp=list.find(entry=>entry.experiment_id===row.experiment_id);
      return `<div class="overview-task"><div class="row between"><strong>${esc(taskKinds[row.kind]||row.kind)}</strong>${badge(row.status)}</div>
        <p>${esc([exp?.number,row.group_name,row.config?.dataset,row.config?.mic_count&&`${row.config.mic_count} MIC`].filter(Boolean).join(' · ')||row.key)}</p>
        ${taskProgress(row)}${row.waiting_reason?note(row.waiting_reason):''}${ref?`<a data-nav href="${esc(ref)}">查看详情</a>`:''}</div>`;
    };
    const taskHost=$('#overview-tasks',view), recentOpen=$('details',taskHost)?.open;
    if(!taskHost.contains(document.activeElement))taskHost.innerHTML=panel('layers','任务与近期完成','',
      (taskResult.status==='rejected'?note(taskResult.reason.message,true):active.map(describe).join('')||note('当前没有正在执行或排队的项目任务。'))+
      (completed.length?`<details ${recentOpen?'open':''}><summary>最近完成的任务</summary>${completed.map(describe).join('')}</details>`:'')+
      '<button type="button" data-open-tasks>打开任务中心</button>');
    const resourceHost=$('#overview-resources',view);
    if(!resourceHost.contains(document.activeElement))resourceHost.innerHTML=panel('cpu','运行资源','',resources?
      `<p>主机 GPU 占用包含其他项目。ZonePick 活跃和排队任务见任务中心。</p>${resources.gpu.length?table(resources.gpu,[['index','GPU'],['used','主机已用 MiB'],['free','主机余量 MiB'],['utilization','利用率 %'],['authorized','训练授权',value=>value?'已授权':'未授权']]):note('未报告可见 GPU。')}
      <p>可用内存 ${units(resources.memory.MemAvailable)} · 磁盘余量 ${units(resources.disk.free)}</p>
      <div class="overview-models"><a data-nav href="/models">模型库 · ${models?`${new Set(models.filter(row=>row.exists&&!row.integrity_error).map(row=>row.verified_sha256||row.id)).size} 份已核对的本地权重`:'状态不可用'}</a>
        ${latestEvaluation?`<a data-nav href="${esc(uri('/evaluations',{id:latestEvaluation.experiment_id}))}">最近评测档案 · ${esc(latestEvaluation.number)}</a>`:''}</div>`:
      note(resourceResult.reason.message,true));
  }
  const control=$('#dash-metric',view);
  if(control) {
    const render=()=>{$('#dash-chart',view).innerHTML=chart(mainRun['summary.csv'],{y:control.value,unit:control.selectedOptions[0].text+' (dB)'});};
    control.onchange=render;render();
  }
  refreshOperations();
  const timer=setInterval(()=>{if(!document.hidden)refreshOperations();},5000);
  return ()=>clearInterval(timer);
}
function heatmap(matrix) {
  if (!matrix) return note('此运行没有串扰矩阵');
  const regions=['FL','FR','RL','RR'], values=matrix.values;
  const scale=Math.max(1e-12,...values.flat());
  return `<small>输出区 × 参考区 · ${esc(matrix.metric)}</small><div class="table-wrap"><table class="heat"><tr><th></th>${regions.map(z=>`<th style="color:var(--${z.toLowerCase()})">${z}</th>`).join('')}</tr>${values.map((row,i)=>`<tr><th style="color:var(--${regions[i].toLowerCase()})">${regions[i]}</th>${row.map(v=>`<td style="background:rgba(42,98,235,${Math.min(.65,.05+.6*v/scale)})">${num(v,3)}</td>`).join('')}</tr>`).join('')}</table></div>`;
}
export async function experiments(view, query, {evaluation=false}={}) {
  const path=evaluation?'/evaluations':'/experiments';
  const trash=query.get('trash')==='1';
  const catalog=await api('research',trash?{trash:1}:null);
  const list=[...catalog.experiments].sort(compareExperiments);
  const refresh=(id='')=>{const args=new URLSearchParams(id?{id}:{});if(trash)args.set('trash','1');
    if(id&&id===new URLSearchParams(location.search).get('id')) {
      const current=new URLSearchParams(location.search);
      for(const key of ['tab','stage','checkpoint','gain','workflow'])if(current.has(key))args.set(key,current.get(key));
    }
    history.replaceState({},'',uri(path,args));return experiments(view,args,{evaluation});};
  const filterKeys=[['route','科研路线'],['dataset_version','数据版本'],['algorithm','算法'],['mic_counts','MIC'],['status','状态']];
  const linked=list.find(entry=>entry.experiment_id===query.get('id'));
  const storageKey=trash?'zonepick.experiments.trash':'zonepick.experiments';
  const split=(entry,key)=>entry[key]?.split('|').filter(Boolean)||[];
  function matchesFilter(entry,filters){
    const keyword=(filters.id||'').trim().toUpperCase();
    const number=entry.number||entry.experiment_id;
    // Old internal EXP numbers can differ from the current display number.
    const fields=keyword.startsWith('ID:')?[entry.experiment_id]:
      /^(EXP-[0-9]*|[0-9]+)$/.test(keyword)?[number]:
      [number,title(entry),entry.dataset_version,entry.algorithm,routes[entry.route],
        ...split(entry,'algorithm').map(key=>algorithms[key]),...(entry.tags||[]).map(tag=>catalog.tags[tag])];
    return fields.some(value=>String(value||'').toUpperCase().includes(keyword.replace(/^ID:/,'').trim()))&&
      (filters.tags||[]).every(tag=>entry.tags?.includes(tag))&&(!filters.date||entry.date===filters.date)&&
      filterKeys.every(([key])=>!filters[key]||split(entry,key).includes(filters[key]));
  }
  const prior=JSON.parse(sessionStorage.getItem(storageKey)||'{}');
  const stored=linked&&!matchesFilter(linked,prior)?{}:prior;
  view.innerHTML=hero(evaluation?'科研评测':'科研实验','','')+
  `<div class="toolbar exp-catalog-tools" ${evaluation?'hidden':''}><button id="research-new" class="primary">新建实验</button><button id="research-tags">管理标签</button><a data-nav href="${trash?'/experiments':'/experiments?trash=1'}">${trash?'正式科研':'回收站'}</a></div>`+
  `<div class="grid experiments exp-workspace"><section class="panel exp-catalog" aria-labelledby="experiment-list-title"><div class="row between"><h2 id="experiment-list-title">${trash?'实验回收站':'实验列表'} <small id="result-count" role="status"></small></h2>
  <button id="toggle-catalog" aria-controls="experiment-catalog" aria-expanded="${!linked}">${linked?'展开':'收起'}</button></div>
  <div id="experiment-catalog"><div id="filters"><div class="row">
  <label>搜索实验 <input type="search" id="filter-id" placeholder="编号、名称、算法或数据集" title="按显示编号搜索，或用 id: 搜索内部 ID" value="${esc(stored.id||'')}"></label><button id="filter-reset">重置筛选</button>
  </div><details ${stored.date||stored.tags?.length||filterKeys.some(([key])=>stored[key])?'open':''}><summary>更多筛选</summary>
  <div class="toolbar"><label>实验标签 <select id="filter-tags" multiple size="3">${Object.entries(catalog.tags).map(([key,value])=>`<option value="${esc(key)}" ${stored.tags?.includes(key)?'selected':''}>${esc(value)}</option>`).join('')}</select></label>
  ${filterKeys.map(([key,label])=>`<label>${label}<select id="filter-${key}">${options([['','全部'],...[...new Set(list.flatMap(e=>split(e,key)))].sort().filter(v=>key!=='algorithm'||!['free_field','shoebox'].includes(v)).map(v=>[v,routes[v]||algorithms[v]||({completed:'已完成',planned:'计划中',running:'研究中',paused:'暂停',invalidated:'已失效'})[v]||v])],stored[key])}</select></label>`).join('')}
  <label>运行日期 <input id="filter-date" type="date" value="${esc(stored.date||'')}"></label></div></details></div>
  <div class="stack" id="experiment-list"></div></div></section><div class="stack exp-detail" id="experiment-detail"></div></div>`;
  const el=selector=>$(selector,view);
  const toggle=el('#toggle-catalog');
  toggle.onclick=()=>{
    const expanded=toggle.getAttribute('aria-expanded')==='true';
    toggle.setAttribute('aria-expanded',String(!expanded));
    toggle.textContent=expanded?'展开':'收起';
  };
  let selected=query.get('id') || list.at(-1)?.experiment_id;
  let requestId=0;
  let direct=Boolean(query.get('id')&&!linked&&!trash);
  async function show(id) {
    selected=id;
    el('#experiment-list').querySelectorAll('a').forEach(card=>{
      const active=card.dataset.experimentId===id;
      card.classList.toggle('selected',active);
      if(active)card.setAttribute('aria-current','page');
      else card.removeAttribute('aria-current');
    });
    const request=++requestId;
    const focus=id===query.get('id')?Object.fromEntries(['tab','stage','checkpoint','gain','workflow']
      .filter(key=>query.has(key)).map(key=>[key,query.get(key)])):{};
    const params={id,...focus,...(trash?{trash:1}:{})};
    history.replaceState({},'',uri(path,params));
    const target=el('#experiment-detail');
    target.innerHTML=note('正在读取实验…');
    try {
      const detail=await archive(id,true);
      if(request!==requestId||!view.isConnected)return;
      const entry=detail.experiment;
      let groupError;
      const groups=entry.number&&!trash?(await api('research-groups',{id}).catch(error=>{groupError=error;return [];})).sort((a,b)=>naturalOrder(a.name,b.name)):[];
      if(request!==requestId||!view.isConnected)return;
      const groupNames=new Map(groups.map(group=>[group.id,group.name]));
      const best=compareRun(detail) || detail.runs.filter(run=>!run.invalidation).at(-1) || detail.runs.at(-1);
      const trainingRuns=detail.runs.filter(run=>run.metadata.evaluation_protocol==='neural-training-validation-v1');
      const trainingLink=uri('/training',{experiment:id});
      const scope=entry.visibility==='development'?'工程验收':'正式科研';
      function listeningOptions(rows) {
        const choices=rows.length?rows.map(group=>({label:group.name,dataset:group.config.dataset,mic:group.config.mic_count}))
          :String(entry.mic_counts||entry.plan?.mic_count||'').split('|').filter(Boolean)
            .map(mic=>({dataset:entry.dataset_version,mic}));
        return choices.some(row=>row.dataset)?`<p class="muted">打开同一验证场景，查看所选组的阵列几何与四区音频。可在试听工作台选择检查点并手动执行 CPU 推理。</p>
          <div class="row exp-listening-options">${choices.filter(row=>row.dataset).map(row=>`<a class="chip" data-nav href="${esc(uri('/scene',{dataset:row.dataset,split:'val',scene:'val-000000',mic:row.mic,algorithm:'identity',checkpoint:''}))}">${esc([row.label,`${row.mic} MIC`].filter(Boolean).join(' · '))}</a>`).join('')}</div>`:note('当前实验没有可用于试听的场景数据版本。');
      }
      const updateGroups=next=>{
        if(!target.isConnected)return;
        groupNames.clear();
        for(const group of next)groupNames.set(group.id,group.name);
        el('[data-exp-listening]').innerHTML=listeningOptions(next);
      };
      const actions=!entry.number?'':trash?`<button id="research-restore">恢复实验</button>${detail.runs.length||entry.linked_runs?.length?'':'<button id="research-purge">永久删除空白计划</button>'}`:
        `<button id="research-edit">编辑实验</button><button id="research-copy">复制计划</button><button id="research-trash">移至回收站</button>
        ${groups.some(group=>!group.archived)||groupError?'<button type="button" data-select-exp-group>选择实验组训练</button>':
        `<a data-nav href="${esc(trainingLink)}">配置训练（未选组）</a>`}`;
      target.innerHTML=`<header class="panel exp-header"><div class="row between"><div class="row"><span class="exp-number">${esc(entry.number||id)}</span>
        ${researchBadge(entry.status)}<span class="muted">${scope}</span></div></div>
        <h2>${esc(title(entry))}</h2>
        <div class="row exp-tags">${[entry.dataset_version,routes[entry.route]||'公共研究',...((entry.tags||[]).map(t=>catalog.tags[t]).filter(Boolean))].filter(Boolean).map(label=>`<span class="chip">${esc(label)}</span>`).join('')}</div>
        <div class="row exp-header-actions">${actions}</div><div id="experiment-tabs" role="tablist" aria-label="实验内容"></div>
      </header>
      <section class="panel exp-overview" id="experiment-overview">
        ${description(entry,['question','purpose','hypothesis','principle','design','procedure'])||`<details><summary>原始实验说明</summary>${markdown(detail.description)}</details>`}
      </section>
      <div id="experiment-eval"></div>
      ${!trash&&entry.number?'<section id="experiment-groups"></section>':''}
      <div id="experiment-analysis"><div data-exp-analysis></div>${panel('folder','研究结论','',
        description(entry,['analysis','conclusion','next_steps','note'])||
        note(entry.number&&!trash?'可在「编辑实验」中填写分析与结论。':'暂无分析与结论。'))}</div>
      <section class="panel" id="experiment-training">
        ${!trash&&entry.number&&entry.visibility==='research'?'<section class="exp-workflow" data-exp-workflow></section>':''}
        <div class="row between"><h2>训练记录与训练内验证 <small>${trainingRuns.length} 条</small></h2>
        ${!trash&&entry.number?'<button id="research-link">关联已有运行</button>':''}</div>
        ${(entry.linked_runs||[]).map(run=>`<p><a data-nav href="${esc(uri('/training',{run}))}">关联训练 · ${esc(run)}</a></p>`).join('')}
        ${trainingRuns.map(run=>`<p><a data-nav href="${esc(uri('/training',{experiment:id,run:run.metadata.run_id}))}">${esc(runLabel(run,groupNames))}</a></p>`).join('')||note('暂无训练记录。')}
      </section>
      <section class="panel" id="experiment-listening"><h2>场景试听</h2>
        <div data-exp-listening>${listeningOptions(groups)}</div>
        <a class="chip" data-nav href="${esc(uri('/scene-lab',{experiment:id}))}">关联场景实验室</a>
      </section>
      <section class="panel" id="experiment-files">${archivePanel(detail,groupNames)}</section>`;
      bindEvidence(el('#experiment-files'),detail,groupNames);
      const sections=[['overview','研究概览'],...(el('#experiment-groups')?[['groups','实验组']]:[]),
        ['training','训练'],['eval','正式评测'],['analysis','分析与结论'],['listening','试听'],['files','归档']];
      const navigation=el('#experiment-tabs');
      navigation.innerHTML=sections.map(([key,label])=>`<button type="button" role="tab" data-section="${key}" id="tab-${key}" aria-controls="experiment-${key}">${label}</button>`).join('');
      for(const [key] of sections){
        const panel=el(`#experiment-${key}`);
        panel.setAttribute('role','tabpanel');
        panel.setAttribute('aria-labelledby',`tab-${key}`);
        panel.tabIndex=0;
      }
      let loadedEvaluation=false, loadedGroups=false, loadedAnalysis=false, loadedWorkflow=false;
      function showSection(key) {
        const activeKey=sections.some(([section])=>section===key)?key:'overview';
        history.replaceState({},'',uri(path,{...params,tab:activeKey}));
        for(const button of navigation.querySelectorAll('button')) {
          const active=button.dataset.section===activeKey;
          button.setAttribute('aria-selected',String(active));
          button.tabIndex=active?0:-1;
          el('#experiment-'+button.dataset.section).hidden=!active;
        }
        if(activeKey==='groups'&&!loadedGroups){
          loadedGroups=true;
          const host=el('#experiment-groups');
          const load=async(initial)=>{
            host.innerHTML=note('正在读取实验组…');
            try {await experimentGroups(host,entry,initial,updateGroups);}
            catch(error){host.innerHTML=note(error.message,true)+'<button type="button">重试</button>'; $('button',host).onclick=()=>load();}
          };
          load(groupError?undefined:groups);
        }
        if(activeKey==='analysis'&&!loadedAnalysis&&!trash&&entry.visibility!=='development'){
          loadedAnalysis=true;
          const host=el('[data-exp-analysis]');
          const load=()=>{
            host.innerHTML=note('正在读取科研分析…');
            import('./analysis.js').then(({mountAnalysis})=>host.isConnected&&mountAnalysis(host,{experimentId:entry.experiment_id})).catch(error=>{
              host.innerHTML=note(error.message,true)+'<button type="button">重试</button>';
              $('button',host).onclick=load;
            });
          };
          load();
        }
        if(activeKey==='training'&&!loadedWorkflow&&el('[data-exp-workflow]')){
          loadedWorkflow=true;
          const host=el('[data-exp-workflow]');
          host.innerHTML=note('正在读取科研流程…');
          import('./workflows.js').then(({mountWorkflows})=>{
            if(host.isConnected)mountWorkflows(host,entry,focus.workflow);
          }).catch(error=>{host.innerHTML=note(error.message,true);});
        }
        if(activeKey==='files'&&entry.number){
          const host=el('[data-workflow-reports]');
          api('research-workflow-reports',{id}).then(rows=>{
            if(host.isConnected)host.innerHTML=rows.map(row=>`<p><a href="${esc(uri('/api/v2/research-workflows',{id,report:row.id}))}" download="${esc(row.id)}.json">科研流程报告 · ${esc(row.date)} · ${esc(row.id)}</a></p>`).join('');
          }).catch(error=>{if(host.isConnected)host.innerHTML=note(error.message,true);});
        }
        if(activeKey==='eval'&&!loadedEvaluation){
          loadedEvaluation=true;
          evaluationPanel(el('#experiment-eval'),entry,{
            initialStage:focus.stage,initialCheckpoint:focus.checkpoint,initialGain:focus.gain,
            runs:detail.runs,preferredRun:best?.metadata.run_id,groupNames,renderRun,readOnly:trash,
            reloadRuns:async()=> (await archive(id,true)).runs,
          });
        }
      }
      navigation.onclick=event=>{if(event.target.dataset.section)showSection(event.target.dataset.section);};
      navigation.onkeydown=event=>{
        const current=sections.findIndex(([key])=>key===event.target.dataset.section);
        if(current<0||!['ArrowLeft','ArrowRight','Home','End'].includes(event.key))return;
        event.preventDefault();
        const next=event.key==='Home'?0:event.key==='End'?sections.length-1
          :(current+(event.key==='ArrowRight'?1:-1)+sections.length)%sections.length;
        showSection(sections[next][0]);
        el(`#tab-${sections[next][0]}`).focus();
      };
      const bind=(selector,fn)=>{if(el(selector))el(selector).onclick=async()=>{try{await fn();}catch(error){alert(error.message);}};};
      bind('[data-select-exp-group]',()=>{showSection('groups');el('#tab-groups').focus({preventScroll:true});});
      bind('#research-edit',()=>editResearch(view,entry,catalog.tags,refresh));
      bind('#research-link',async()=>{
        const jobs=(await api('training-runs')).filter(r=>r.kind==='train'&&['pending','archived'].includes(r.status));
        if(!jobs.length)throw Error('没有可关联的本地训练');
        const dialog=document.createElement('dialog');
        dialog.innerHTML=`<form method="dialog"><label>训练运行 <select>${options(jobs.map(job=>job.run_id))}</select></label>
          <button value="link">关联</button><button value="cancel">取消</button></form>`;
        view.append(dialog);dialog.showModal();
        dialog.onclose=async()=>{
          const run=$('select',dialog).value, confirmed=dialog.returnValue==='link';
          dialog.remove();
          if(confirmed){try{await post('research-edit',{action:'link',id,revision:entry.revision,run});await refresh(id);}
            catch(error){alert(error.message);}}
        };
      });
      bind('#research-purge',async()=>{
        const confirm=prompt(`请输入 ${entry.number} 永久删除空白计划`);
        if(confirm) {await post('research-edit',{action:'purge',id,revision:entry.revision,confirm});await refresh();}
      });
      bind('#research-copy',async()=>refresh((await post('research-edit',{action:'copy',id})).id));
      bind('#research-trash',async()=>confirmTrash(view,entry,await api('research-impact',{id}),()=>refresh()));
      bind('#research-restore',async()=>{await post('research-edit',{action:'restore',id,revision:entry.revision});history.replaceState({},'',uri('/experiments',{id}));await experiments(view,new URLSearchParams({id}));});
      function renderRun(run, target) {
        const rows=run['summary.csv']||[], matrix=run['crosstalk_matrix.json']||{};
        const plotMetrics=scoreMetrics.filter(([key])=>rows.some(row=>num(row[key])!=='—'));
        const download=name=>uri('/api/v2/export',{id,run:run.metadata.run_id,file:name});
        target.innerHTML=`${run.invalidation?note('已失效 · '+run.invalidation.reason):''}${run.stage_review?panel('folder','阶段说明','',`${markdown(run.stage_review)}`):''}${rows.length||Object.keys(matrix).length?`<div class="grid two">
        ${rows.length?panel('chart','算法表现','',`<div class="row"><label>指标 <select id="experiment-metric">${options(plotMetrics.map(([key,label])=>[key,key==='rtf'?archiveLabels.rtf:label]))}</select></label><label>算法 <select id="experiment-algorithm">${options([['','全部算法'],...new Set(rows.map(row=>row.algorithm))])}</select></label></div><div id="experiment-chart"></div>`):''}
        ${Object.keys(matrix).length?panel('chart','四区串扰','',`<select id="heat-condition" aria-label="串扰条件">${options(Object.keys(matrix))}</select><div id="heatmap"></div>`):''}</div>`:''}
        ${rows.length?panel('chart','算法指标明细','',table(rows,archiveColumns(keysOf(rows)))):''}
        ${run['per_zone_metrics.csv']?panel('chart','逐区指标','Four Zones',`<details><summary>展开逐区明细</summary>${table(run['per_zone_metrics.csv'],archiveColumns(['zone',...keysOf(run['per_zone_metrics.csv'])]))}</details>`):''}
        ${run.files.includes('per_scene_metrics.csv')?panel('chart','逐场景指标','Scene Metrics',`<details id="scene-metrics-detail"><summary>展开分页明细</summary><div id="scene-metrics-table"></div><div class="row"><button id="scene-metrics-prev">上一页</button><span id="scene-metrics-page"></span><button id="scene-metrics-next">下一页</button></div></details>`):''}
        ${run.history?.length?`<div class="grid two">
          ${panel('chart','训练与验证损失','',chart(run.history,{x:'step',y:'loss',group:'split',label:'累计步',unit:'Loss',numeric:true}))}
          ${run.history.some(row=>row.split==='val'&&num(row.si_sdri_db)!=='—')?panel('chart','训练验证 SI-SDRi','',
            chart(run.history.filter(row=>row.split==='val'),{x:'step',y:'si_sdri_db',group:'split',label:'累计步',unit:'SI-SDRi (dB)',numeric:true})):''}
        </div>`:''}
        ${panel('folder','归档信息与导出','Archive',`<div class="row">${run.files.map(name=>`<a class="chip" href="${esc(download(name))}" download="${esc(archiveDownloadName(entry,run,name))}">${esc(name)} ↓</a>`).join('')}</div>
        <details><summary>配置、提交与检查点</summary><pre>${esc(JSON.stringify({metadata:run.metadata,config:run.config,statistics:run['statistics.json']},null,2))}</pre></details>
        <details><summary>归档图表（${run.figures.length}）</summary><div class="gallery">${run.figures.filter(f=>f.endsWith('.png')).map(name=>`<div><a href="${esc(download(name))}" target="_blank" rel="noopener"><img loading="lazy" src="${esc(download(name))}" alt="${esc(name)}"></a><a href="${esc(download(name.replace(/png$/,'svg')))}" download>SVG ↓</a></div>`).join('') || note(empty)}</div></details>`)}
        ${run.attachments?.length?panel('wave','本地实验附件','',run.attachments.map(name=>`<p><a href="${esc(uri('/api/v2/attachment',{id,run:run.metadata.run_id,file:name}))}" download="${esc(archiveDownloadName(entry,run,name))}">${esc(name)} ↓</a></p>`).join('')):''}
        ${run.diagnostic_listening ? panel('wave','未训练模型的 CPU 诊断试听','',`<p class="muted">随机初始化，0 步训练。只验证音频通路，无法用于性能结论。</p><div class="grid two">${['mixture','FL','FR','RL','RR','FL-reference','FR-reference','RL-reference','RR-reference'].map(name=>`<div>${esc(name)}<audio controls preload="none" src="${esc(uri('/api/v2/diagnostic-audio',{id,run:run.metadata.run_id,name}))}"></audio></div>`).join('')}</div>`) : panel('wave','试听样例','Audio',`<p class="muted">该历史归档未保存试听音频。可使用同数据版本打开场景试听。</p><a data-nav href="${esc(uri('/scene',{dataset:entry.dataset_version,mic:run.metadata.mic_counts[0] || 8,algorithm:rows[0]?.algorithm || 'identity'}))}">前往场景试听 →</a>`)}`;
        const metric=el('#experiment-metric'), heat=el('#heat-condition'), algorithm=el('#experiment-algorithm');
        if(metric){
          const plot=()=>{
            const unit=metric.selectedOptions[0]?.text;
            if(!unit){el('#experiment-chart').innerHTML=note('此归档暂无可绘制的指标。');return;}
            const multiple=new Set(rows.map(row=>row.mic_count)).size>1;
            const selected=rows.filter(row=>!algorithm.value||row.algorithm===algorithm.value);
            el('#experiment-chart').innerHTML=multiple?chart(selected,{y:metric.value,unit})
              :metricBars(selected,metric.value,row=>algorithms[row.algorithm]||row.algorithm,unit);
          };
          metric.onchange=algorithm.onchange=plot;plot();
        }
        if(heat){
          const matrixPlot=()=>{el('#heatmap').innerHTML=heatmap(matrix[heat.value]);};
          heat.onchange=matrixPlot;matrixPlot();
        }
        const sceneMetrics=el('#scene-metrics-detail');
        if(sceneMetrics){
          let page=1, token=0;
          const previous=el('#scene-metrics-prev'), next=el('#scene-metrics-next');
          const load=async()=>{
            if(!sceneMetrics.open)return;
            const current=++token,target=el('#scene-metrics-table');
            previous.disabled=next.disabled=true;
            try {
              const data=await api('scene-metrics',{id,run:run.metadata.run_id,page,algorithm:algorithm?.value||''});
              if(current!==token || !target.isConnected)return;
              target.innerHTML=table(data.rows,archiveColumns(data.columns));
              el('#scene-metrics-page').textContent=`第 ${page} 页 · ${data.total} 行`;
              previous.disabled=page<=1;next.disabled=page*data.page_size>=data.total;
            }catch(error){if(current===token)target.innerHTML=note(error.message,true);}
          };
          if(algorithm){const plot=algorithm.onchange;algorithm.onchange=()=>{plot();page=1;load();};}
          sceneMetrics.ontoggle=load;previous.onclick=()=>{page--;load();};next.onclick=()=>{page++;load();};
        }
      };
      showSection(focus.tab||(evaluation||focus.checkpoint||focus.stage?'eval':'overview'));
      if(focus.tab==='groups'&&window.innerWidth<=1040)requestAnimationFrame(()=>{
        const header=el('.exp-header');
        const bar=$('#topbar');
        if(header?.isConnected&&bar)window.scrollTo({top:window.scrollY+header.getBoundingClientRect().top-bar.offsetHeight-12,behavior:'instant'});
      });
    } catch(error){if(selected===id&&request===requestId){target.innerHTML=note(error.message,true)+'<button type="button">重试</button>'; $('button',target).onclick=()=>show(id);}}
  }
  function filter() {
    const id=el('#filter-id').value.trim(), date=el('#filter-date').value;
    const values=Object.fromEntries(filterKeys.map(([key])=>[key,el(`#filter-${key}`).value]));
    const tags=Array.from(el('#filter-tags').selectedOptions,option=>option.value);
    const filters={id,date,tags,...values};
    sessionStorage.setItem(storageKey,JSON.stringify(filters));
    const matches=list.filter(entry=>matchesFilter(entry,filters));
    el('#result-count').textContent=`${matches.length} 项`;
    el('#experiment-list').innerHTML=matches.map(entry=>expCard(entry,entry.experiment_id===selected,path)).join('')||note('没有匹配的实验');
    if(direct)return;
    if(!matches.length) {selected=null;requestId++;el('#experiment-detail').innerHTML=note('请选择匹配的实验');}
    else if(!matches.some(entry=>entry.experiment_id===selected)) show(matches[0].experiment_id);
  }
  el('#research-new').onclick=()=>editResearch(view,null,catalog.tags,refresh);
  el('#research-tags').onclick=()=>manageTags(view,catalog.tags,()=>refresh(selected));
  el('#filters').oninput=()=>{direct=false;filter();};
  el('#filter-reset').onclick=()=>{direct=false;el('#filters').querySelectorAll('select,input').forEach(input=>input.value='');filter();};
  filter();
  if(selected && !el('#experiment-detail').innerHTML) await show(selected);
}
export async function training(view, query) {
  const list=await archiveList();
  const owner=query.get('experiment'), group=query.get('group');
  const requestedRun=query.get('run');
  const initialScope=owner&&!query.has('run')&&!query.has('retry')?'context':'all';
  const entries=[...list].sort(compareExperiments).filter(e=>e.evaluation_protocol.startsWith('neural-training') ||
    e.evaluation_protocol==='spatialnet-cpu-contract-v1');
  let detail, archiveRequest=0;
  view.innerHTML=`<section class="hero training-header"><h1>模型训练</h1><div class="row">
    <button data-train-jump="job-select" disabled>本地运行</button>
    <button data-train-jump="series-select">训练曲线</button>
    <button data-train-jump="training-experiment">历史归档</button></div></section>`+
  `<div id="training-console"></div><div id="training-series"></div><div id="live-training" class="grid"></div><div class="panel toolbar"><label>历史训练实验 <select id="training-experiment"></select></label><label>历史运行 <select id="training-run"></select></label><button id="training-refresh">刷新状态</button></div><div id="training-content"></div>`;
  for(const button of view.querySelectorAll('[data-train-jump]')){
    button.onclick=()=>{
      const target=$('#'+button.dataset.trainJump,view);
      target.focus({preventScroll:true});
      target.scrollIntoView({block:'center'});
    };
  }
  const seriesPanel=$('#training-series',view);
  seriesPanel.innerHTML=panel('layers','连续训练系列','',`<div class="toolbar">
    ${owner?`<label>历史范围 <select id="training-history-scope">${options([['context',group?'当前实验组':'当前 EXP'],['all','全部历史']],initialScope)}</select></label>`:''}
    <label>训练用途 <select id="series-scope">${options([['research','科研训练'],['development','开发测试']],'research')}</select></label>
    <label>训练系列 <select id="series-select"></select></label>
    <button id="series-refresh">刷新系列</button>
    </div><div id="series-detail"></div>`);
  const seriesScope=$('#series-scope',seriesPanel), seriesSelect=$('#series-select',seriesPanel);
  const historyScope=$('#training-history-scope',seriesPanel);
  const withinContext=()=>historyScope?.value==='context';
  const inContext=(experiment,groupId)=>!withinContext()||(experiment===owner&&(!group||group===groupId));
  const seriesDetail=$('#series-detail',seriesPanel);
  let seriesList=[], preferLinked=Boolean(requestedRun);
  const linkedStage=stage=>stage.run_id===requestedRun&&(!owner||stage.experiment_id===owner);
  function renderSeries() {
    const series=seriesList.find(item=>item.id===seriesSelect.value);
    if(!series){seriesDetail.innerHTML=note('此筛选下暂无连续训练记录。');return;}
    const checkpoint=value=>value ? `<p>${esc(value.step??'—')} 步 <small>${esc(value.id)} · SHA-256 ${esc(value.sha256 || '—')}</small></p>` : '—';
    const validation=series.history.filter(row=>row.split==='val');
    const interval=series.stages[0]?.steps_per_epoch;
    const comparable=interval>0&&series.stages.every(item=>item.steps_per_epoch===interval);
    const estimate=comparable&&series.step!=null?`约 ${num(series.step/interval)} 轮 · `:'';
    seriesDetail.innerHTML=`<p><strong>${esc(series.step)} 累计步 · ${estimate}记录 Epoch ${esc(series.epoch)}</strong> · ${esc(series.dataset)} · ${esc(series.mic_count)} MIC</p>
      <div data-training-charts></div>
      ${table(validation,[['step','累计步'],['loss','验证损失',v=>num(v,5)],['si_sdr_db','SI-SDR (dB)',num],['si_sdri_db','SI-SDRi (dB)',num],['empty_power','空区功率',monitorPower]])}
      <details><summary>最佳与最新检查点</summary><strong>训练内验证最优（同验证样本）</strong>${checkpoint(series.best)}<strong>最新训练状态</strong>${checkpoint(series.latest)}</details>
      ${series.stages.map(stage=>`<details><summary>第${String(stage.number).padStart(2,'0')}阶段 · ${stage.start_step} → ${stage.end_step} 步 · ${stage.experiment_id ? esc(numberOf(list,stage.experiment_id)) : esc(({pending:'待归档',running:'训练中',failed:'失败'})[stage.status] || stage.status)}</summary>
        <p>${esc(stage.run_id)} · ${esc(stage.precision || '')} · ${esc(stage.note || '')}</p>
        ${stage.parent_checkpoint?`<p>父检查点 ${esc(stage.parent_checkpoint)} <small>SHA-256 ${esc(stage.parent_sha256 || '—')}</small></p>`:''}
        <pre>${esc(JSON.stringify(stage.config,null,2))}</pre>
        ${stage.experiment_id?`<a data-nav href="${esc(uri('/experiments',{id:stage.experiment_id}))}">查看正式档案</a>`:''}
        </details>`).join('')}<div data-series-eval></div>`;
    trainingCharts($('[data-training-charts]',seriesDetail),series);
    const stage=series.stages.findLast(item=>item.experiment_id);
    if(stage)$('[data-series-eval]',seriesDetail).innerHTML=`<a data-nav href="${esc(uri('/evaluations',{id:stage.experiment_id,stage:stage.run_id}))}">查看正式评测</a>`;
  }
  function filterSeries() {
    const preferred=preferLinked&&seriesList.find(item=>item.stages.some(linkedStage));
    if(preferred)seriesScope.value=preferred.visibility;
    const filtered=seriesList.filter(item=>item.visibility===seriesScope.value&&
      item.stages.some(stage=>inContext(stage.experiment_id,stage.group_id)));
    const named=filtered.map(item=>{
      const last=item.stages.at(-1);
      const source=list.find(entry=>entry.experiment_id===last.experiment_id);
      return {id:item.id,mic_count:item.mic_count,l1:last.config?.l1_weight,experiment_number:source?.number,experiment_title:source?.title||'本地训练',
        group_name:item.group_name,group_id:last.group_id,series_number:item.number,
        model:item.model,series_step:item.step,series_date:last.date,training_calibration:last.config?.training_calibration};
    }).sort(compareSeries);
    seriesSelect.innerHTML=groupedOptions(named.map(row=>[experimentLabel(row),row.id,
      [`${row.mic_count??'—'} MIC`,row.l1!=null?`L1=${row.l1}`:'',seriesLabel(row)].filter(Boolean).join(' · ')]),
      preferred?.id||seriesSelect.value);
    if(preferLinked&&!preferred){
      seriesSelect.insertAdjacentHTML('afterbegin','<option value="">未找到对应系列，请手动选择</option>');
      seriesSelect.value='';
    }
    preferLinked=false;
    renderSeries();
  }
  async function refreshSeries() {
    try {seriesList=await api('training-series');filterSeries();}
    catch(error){seriesDetail.innerHTML=note(error.message,true);}
  }
  seriesScope.onchange=()=>{filterSeries();filterArchives();};
  if(historyScope)historyScope.onchange=()=>{filterSeries();filterArchives();};
  seriesSelect.onchange=renderSeries;
  $('#series-refresh',seriesPanel).onclick=refreshSeries;
  const select=$('#training-run',view), archiveSelect=$('#training-experiment',view);
  let linkedRun=query.get('run');
  async function loadArchive() {
    const request=++archiveRequest, id=archiveSelect.value;
    try {
      const next=await archive(id,true);
      if (request!==archiveRequest) return;
      if(!next){detail=null;select.replaceChildren();render();return;}
      detail={...next,runs:next.runs.filter(run=>inContext(id,run['statistics.json']?.group_id))};
      const selected=linkedRun?detail.runs.find(run=>run.metadata.run_id===linkedRun):
        detail.runs.findLast(r=>r.history?.length && r.metadata.checkpoint) || detail?.runs.at(-1);
      select.innerHTML=options(detail.runs.map(run=>{
        const meta=run.metadata, stats=run['statistics.json']||{};
        const step=stats.end_step??meta.training_steps;
        const train=run.config?.train;
        return [meta.run_id,[`${meta.mic_counts.join('/')} MIC`,stats.group_name,
          train?.l1_weight!=null?`L1=${train.l1_weight}`:'',train?.training_calibration?'内置固定增益':'',step==null?'独立评测或诊断':`累计 ${step.toLocaleString()} 步`,meta.date]
          .filter(Boolean).join(' · ')];
      }),selected?.metadata.run_id);
      if(linkedRun&&!selected){
        select.insertAdjacentHTML('afterbegin','<option value="">未找到对应历史运行，请手动选择</option>');
        select.value='';
      }
      linkedRun=null;
      render();
    } catch(error) {
      if (request===archiveRequest) $('#training-content',view).innerHTML=note(error.message,true);
    }
  }
  function filterArchives() {
    const visible=entries.filter(item=>research(item)===(seriesScope.value==='research')&&(!withinContext()||item.experiment_id===owner));
    archiveSelect.innerHTML=options(visible.map(item=>[item.experiment_id,experimentLabel(item)]),archiveSelect.value||owner||seriesList.flatMap(item=>item.stages).find(linkedStage)?.experiment_id);
    return loadArchive();
  }
  archiveSelect.onchange=loadArchive;
  function render() {
    const run=detail?.runs.find(r=>r.metadata.run_id===select.value), target=$('#training-content',view);
    if(!run){target.innerHTML=note('暂无历史训练');return;}
    const meta=run.metadata, stats=run['statistics.json']||{}, history=run.history||[];
    const rows=detail.runs.filter(r=>r.metadata.checkpoint).map(r=>({id:r.metadata.checkpoint.id,step:r['statistics.json']?.best_checkpoint_step??r.metadata.training_steps,val:r['statistics.json']?.best_val_loss??r['statistics.json']?.last_val_loss,date:r.metadata.date}));
    target.innerHTML=`<div class="grid training-top">${card('folder','运行与状态',meta.run_id,({completed:'已完成',failed:'失败',running:'运行中',invalidated:'已失效'})[meta.status]||meta.status)}${card('db','数据版本与布局',meta.dataset_version,`${meta.mic_counts.join('/')} MIC`)}${card('cpu','模型与设备',meta.model?.name||'—',meta.environment.gpu||meta.environment.device)}</div>
    <div class="grid two">${panel('chart','训练 / 验证损失','',chart(history,{x:'step',y:'loss',group:'split',label:'优化步数',unit:'损失'}))}
    ${panel('target','训练记录','',table([
      {metric:'实际优化步',value:stats.train_steps ?? meta.training_steps},{metric:'验证损失',value:num(stats.last_val_loss,5)},
      {metric:'GPU 峰值显存',value:units(stats.device_memory_peak_bytes)},{metric:'参数量',value:stats.parameters},
      {metric:'耗时',value:stats.elapsed_s==null?'—':`${num(stats.elapsed_s)} s`},{metric:'失败原因',value:stats.failure}
    ],[['metric','记录'],['value','值']]))}</div>
    <div class="grid two">${panel('folder','历史检查点','',table(rows,[['id','检查点 ID'],['step','步数'],['val','验证损失',v=>num(v,5)],['date','日期']]))}
    ${panel('layers','TensorBoard 与试听','Monitoring',`<p>当前历史训练未保存逐阶段试听音频。</p><p><a data-nav href="${esc(uri('/scene',{dataset:meta.dataset_version,split:'val',mic:meta.mic_counts[0],algorithm:meta.model?.name||'neural_baseline_v0',checkpoint:meta.checkpoint?.id||''}))}">在验证集试听本地检查点 →</a></p><details><summary>启动 TensorBoard 与 SSH 转发</summary><pre>tensorboard --logdir runs --host 127.0.0.1 --port 6006
在 VS Code Remote-SSH 的“端口”标签转发 6006，再访问本地 http://127.0.0.1:6006</pre></details>`)}</div>`;
  }
  let refreshingTraining=false;
  async function refresh() {
    if(refreshingTraining||document.hidden||!view.isConnected)return;
    refreshingTraining=true;
    const block=$('#live-training',view);
    try {
      const {training: active}=await api('system',{view:'training'});
      block.innerHTML=panel('target','训练进度','Training Progress',active?`<p>${esc(active.run_id)} · 步数 ${active.step} / ${active.target_step}</p><progress max="${active.target_step}" value="${active.step}"></progress><p>${esc(active.model)} · ${esc(active.dataset)} · GPU ${esc(active.gpu_uuid || active.device)} · ${esc(active.precision)}</p>
      <small>Epoch ${active.epoch} · ${num(active.speed)} step/s · 预计剩余 ${num(active.eta,1)} 秒</small>
      <p>训练损失 ${num(active.loss,5)} · 验证损失 ${num(active.validation_loss,5)} · 验证 SI-SDR ${num(active.val_si_sdr_db)} dB · SI-SDRi ${num(active.val_si_sdri_db)} dB · 空区功率 ${monitorPower(active.val_empty_power)}</p>
      <p>LR ${displayMetric('lr',active.lr,6)} · 梯度范数 ${num(active.gradient_norm)} · 峰值显存 ${units(active.device_memory_peak_bytes)} · ${num(active.step_seconds,3)} s/step</p>
      <small>最佳检查点 ${esc(active.best_checkpoint)}</small>`:note('当前未检测到 ZonePick 活动训练。下方为历史运行。'));
    }catch(error){block.innerHTML=note(error.message,true);}
    finally{refreshingTraining=false;}
  }
  select.onchange=render;
  $('#training-refresh',view).onclick=refresh;
  const loadHistory=async()=>{
    if(requestedRun){await refreshSeries();await filterArchives();}
    else await Promise.all([filterArchives(),refreshSeries()]);
  };
  const [disposeConsole]=await Promise.all([
    trainingConsole($('#training-console',view), async()=>{await refreshSeries();await loadArchive();},owner||'',requestedRun||'',query),
    loadHistory(),refresh()
  ]);
  $('[data-train-jump="job-select"]',view).disabled=!$('#job-select',view);
  const timer=setInterval(refresh,10000);
  return ()=>{clearInterval(timer);disposeConsole();};
}
export async function datasets(view,query=new URLSearchParams()) {
  const data=await api('datasets',{details:1});
  const requested=query.get('id');
  const displays=(value, label, format=key=>key)=>value?table(Object.entries(value)
    .map(([key,count])=>({key,count})),[['key',label,format],['count','计数']]):note('这个数据版本未记录此分布。');
  view.innerHTML=hero('数据集管理','Datasets','检查原始资源、生成规模和划分完整性。')+
  `<div class="grid two">${panel('db','核心原始资源','Raw Resources',table(Object.entries(displayNames).map(([id,name])=>({name,state:data.resources.find(item=>item.id===id)?.available?'目录可用':'未配置或不可用'})),[['name','来源'],['state','状态']]))}
  ${panel('target','数据集生成进度','Dataset Versions',datasetProgress(data))}</div>
  <div class="grid two">${data.versions.map(v=>{
    const q=v.quality,c=v.config,inventory=v.inventory||{}, manifest=inventory.manifest;
    const refs=data.references?.[v.id]||[];
    const verified=manifest?.matches?'划分摘要已核对':manifest?'划分摘要异常':'划分清单待确认';
    const links=refs.map(row=>`<li><a data-nav href="${esc(uri('/experiments',{id:row.id,tab:row.groups.length?'groups':'overview'}))}">${esc([row.number,row.title].join(' · '))}</a>${row.groups.length?` <small>${esc(row.groups.join('、'))}</small>`:''}</li>`).join('');
    const anySplit=['val','test','train'].find(key=>c.counts[key]>0);
    return `<div id="dataset-${esc(v.id)}">${panel('db',v.id,c.domain,`<p class="row"><span class="chip">${esc(q.scenes)} 场景</span><span class="chip">${esc(c.sample_rate)} Hz</span><span class="chip">${num(c.samples/c.sample_rate,1)} s / 场景</span><span class="chip">${units(q.bytes)}</span></p>
    <div class="dataset-quality"><p>${esc(c.domain)} · ${c.development_validation?'开发划分':'正式划分'} · ${verified}</p><p>参考协议 ${esc(c.evaluation_protocol)}</p>
    ${manifest?.corpora?.length?`<p>语音来源 ${manifest.corpora.map(key=>esc(displayNames[key]||key)).join('、')}</p>`:''}
    ${inventory.layouts?.length?`<p>按各划分首分片抽查，母阵列 ${inventory.master_channels} 通道 · 可选 ${inventory.layouts.join('、')} MIC</p>`:''}</div>
    ${table(Object.entries(c.counts).map(([split,count])=>({split,count,speakers:q.speakers?.[split],...inventory.splits?.[split]})),[['split','划分',value=>({train:'训练集',val:'验证集',test:'测试集'})[value]||value],['count','场景数'],['speakers','说话人'],['shards','本地分片'],['complete','文件清单',value=>value==null?'待核对':value?'匹配':'缺失或异常']])}
    <details class="dataset-distribution"><summary>场景分布</summary><div class="grid two">
      <div><h3>每场景说话人数</h3>${displays(q.speakers_per_scene,'人数')}</div>
      <div><h3>目标 SNR</h3>${displays(q.snr,'dB',key=>key==='None'?'无加噪目标':key.replace('minus','−'))}</div>
      <div><h3>噪声类型</h3>${displays(q.noise_types,'类型',key=>key==='clean'?'无加噪':key)}</div>
      <div><h3>发声安排</h3>${displays(q.schedules,'模式')}</div></div>
      <p class="muted">平均活动 ${q.activity_mean==null?'—':num(q.activity_mean*100,1)+'%'} · 平均重叠 ${q.overlap_mean==null?'—':num(q.overlap_mean*100,1)+'%'}</p>
      ${q.languages?displays(q.languages,'语种'):''}</details>
    <details class="dataset-quality"><summary>质量记录与生成身份</summary>
      <p>说话人交集 ${esc(q.speaker_overlap)} · 语音交集 ${esc(q.speech_path_overlap)} · 噪声交集 ${esc(q.noise_recording_overlap)}</p>
      <p>RIR 交集 ${esc(q.observed_rir_ids_overlap)} · 已观察说话人交集 ${esc(q.observed_identities_overlap)} · 已观察语音片段交集 ${esc(q.observed_locations_overlap)}</p>
      <p>划分摘要 <code>${esc(c.split_hash)}</code></p><p>生成提交 <code>${esc(c.code_commit)}</code></p></details>
    <details class="dataset-references" ${requested===v.id?'open':''}><summary>引用本版本的正式实验 · ${refs.length} 项</summary>
      ${links?`<ul>${links}</ul>`:note('暂无引用此版本的正式实验。')}</details>
    ${anySplit?`<a data-nav href="${esc(uri('/scene',{dataset:v.id,split:anySplit,scene:`${anySplit}-000000`}))}">浏览场景 →</a>`:''}`)}</div>`;
  }).join('')}</div>`;
  if(requested)view.querySelector(`#dataset-${CSS.escape(requested)}`)?.scrollIntoView({block:'start'});
}
export async function system(view) {
  const state=await api('system',{view:'summary'});
  const software=[{name:'Python',version:state.python},...Object.entries(state.packages).map(([name,version])=>({name,version}))];
  view.innerHTML=hero('运行环境','System','查看主机资源、软件依赖与工作区版本。')+
  `<div class="grid four">${card('cpu','处理器',state.cpu,'服务器 CPU')}${card('layers','内存',units(state.memory.MemTotal),`可用 ${units(state.memory.MemAvailable)}`)}${card('db','磁盘',units(state.disk.total),`可用 ${units(state.disk.free)}`)}${card('folder','Git',state.git,`${state.branch || '游离 HEAD'} · 本地跟踪 ${state.upstream || '无'}`)}</div>
  <div class="grid two">${panel('cpu','物理 GPU','Host Resources',table(state.gpu,[['index','设备'],['name','型号'],['used','已用 MiB'],['free','剩余 MiB'],['total','总 MiB'],['utilization','利用率 %'],['authorized','训练授权',v=>v?'已授权':'未授权'],['available','主机状态',v=>v?'空闲':'占用中'],['bus','PCI'],['uuid','UUID']])+`<p class="muted">主机总占用包含其他任务。ZonePick 默认训练预算为单卡。项目当前任务：${esc(state.training?.run_id || '未检测到')}。</p>`)}
  ${panel('layers','科研依赖','Runtime',table(software,[['name','包'],['version','已安装版本']]))}</div><div id="storage-console"></div>`;
  storageConsole($('#storage-console',view));
}
