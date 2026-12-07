import { mountModelPicker } from './models.js';
import { $, api, chart, esc, note, num, options, panel, post, table } from './ui.js';

const optional = [['stoi','STOI'],['pesq_wb','PESQ-WB'],['rms_ratio','RMS 比值'],
  ['rms_error','RMS 偏差 (dB)'],['signed_gain','投影系数'],['projection_error','|α−1|'],
  ['polarity_reversed','极性反转率'],['output_snr_db','输出 SNR'],['sd_sdr_db','SD-SDR'],
  ['output_peak','浮点峰值'],['clip_fraction','PCM 削波比例']];
const states = {missing:'未评测', not_applicable:'不适用', failed:'计算失败'};
const columns = [['si_sdr_db','SI-SDR (dB)',num],['si_sdri_db','SI-SDRi (dB)',num],
  ['empty_power','空区功率',v=>num(v,6)],['rtf','RTF (CPU)',v=>num(v,4)]];
const reasons = {imported:'历史导入', initial:'首次评测', supplement:'补算指标',
  numeric_drift:'独立数值修订', explicit_repeat:'重新评测'};
const groupRange = row=>`${row.identity.split} · ${row.identity.scene_ids[0]}–${row.identity.scene_ids.at(-1)} · ${row.identity.scene_ids.length} 场景`;
const startOf = row=>Number(row.identity.scene_ids[0].split('-').at(-1));
const keyOf = row=>`${row.stage}:${row.role}`;

const phases = {metrics:'正在计算指标', planning:'正在规划', inference:'正在推理', base:'正在计算基础指标',
  prediction_cache:'复用预测缓存', stoi:'正在计算 STOI', pesq_wb:'正在计算 PESQ-WB',
  summarizing:'正在汇总', archiving:'计算完成，正在归档', complete:'已完成'};
const algorithmStates = {pending:'待计算', inference:'正在推理', metrics:'正在计算指标',
  reused:'复用已有结果', completed:'已完成', failed:'失败'};
const labels = {identity:'Identity', das:'DAS', mvdr:'MVDR', spatialnet_small:'SpatialNet-small'};
const duration = seconds => {
  if (seconds == null) return '—';
  const total=Math.ceil(seconds), hours=Math.floor(total/3600), minutes=Math.floor(total%3600/60);
  return `${hours?hours+' 小时 ':''}${minutes?minutes+' 分 ':''}${total%60} 秒`;
};

function taskProgress(task, snapshots, open) {
  const p=task.progress;
  const step=task.step ?? snapshots.find(item=>item.stage===task.source_run &&
    item.sha256===task.weight_sha256 && item.role===task.role)?.step;
  const percent=p?.percent ?? (task.status==='archived'?100:null);
  const status=({failed:'评测失败',archive_failed:'归档失败',reused:'复用完成',
    completed:'已完成'})[p?.status] || ({failed:'评测失败',archive_failed:'归档失败',
    archived:'已完成',running:'CPU 评测运行中'})[task.status] || task.status;
  const range=task.scene_range?.join('–');
  const failure=task.failure||p?.failure;
  return `<article class="evaluation-progress" data-eval-task="${esc(task.run_id)}">
    <div class="row between"><strong>${esc(status)}</strong><strong>${percent==null?'':percent+'%'}</strong></div>
    <p class="muted">${step??'—'} 步 · ${task.role==='best'?'最佳':'最新'} · ${esc(task.dataset)}
       · ${task.split==='val'?'验证集':'测试集'} · ${esc(range)} · ${task.scenes_total} 场景</p>
    <progress aria-label="CPU 评测总体进度" max="100" ${percent==null?'':`value="${percent}"`}></progress>
    <div class="row">
      <span>场景 ${p?.scenes_done ?? (task.status==='archived'?task.scenes_total:'—')}/${task.scenes_total}</span>
      <span>当前场景 ${esc(p?.scene || '—')}</span><span>算法 ${esc(labels[p?.algorithm] || p?.algorithm || '—')}</span>
      <span>${esc(phases[p?.phase] || (task.status==='running'?'等待进度记录':status))}</span>
      <span>已运行 ${duration(p?.elapsed)}</span>
      <span>预计剩余 ${p?.eta!=null?duration(p.eta):task.status==='running'?'正在估算':'—'}</span>
    </div>
    ${failure?note(failure,true):''}
    ${p?`<details ${open?'open':''}><summary>详细进度</summary>
      <p>工作单元 ${p.units_done}/${p.units_total} · 预测缓存命中 ${p.prediction_hits} · 重新推理 ${p.prediction_misses}
      · 成功 ${p.metrics.ok} · 失败 ${p.metrics.failed} · 不适用 ${p.metrics.not_applicable}</p>
      <p>权重 SHA-256 <small>${esc(task.weight_sha256)}</small></p>
      ${table(Object.entries(p.algorithms).map(([algorithm,value])=>({
        algorithm:labels[algorithm]||algorithm,status:algorithmStates[value.status],
        scenes:value.scenes_done, metrics:[...(value.base?['基础指标']:[]),
          ...value.metrics.map(key=>optional.find(item=>item[0]===key)?.[1]||key)].join('、')||'—'
      })),[['algorithm','算法'],['status','状态'],['scenes','已处理场景'],['metrics','计划计算']])}
    </details>`:''}
  </article>`;
}

function summaryValue(row,key) {
  if (row[key]!=null) return `${num(row[key],5)}（${row[key+'_ok']} 有效）`;
  if (row[key+'_failed']) return `计算失败（${row[key+'_failed']}）`;
  return row[key+'_not_applicable']&&!row[key+'_missing'] ? '不适用' : '未评测';
}

const recordStateOptions=[['active','当前'],['archived','已归档'],['trashed','回收站']];
const stateOf = row=>row?.display?.state||'active';
const nameOf = row=>row.display?.name||groupRange(row);

function recordActions(display={}) {
  const state=display.state||'active';
  return `<div class="row"><button data-eval-edit="rename">改名</button>
    ${state==='active'?'<button data-eval-edit="archive">归档</button>':'<button data-eval-edit="restore">恢复</button>'}
    ${state==='trashed'?'':'<button data-eval-edit="trash">移至回收站</button>'}</div>`;
}

function bindRecordActions(target, experiment, record, display, refresh, message) {
  for(const button of target.querySelectorAll('[data-eval-edit]'))button.onclick=async()=>{
    const action=button.dataset.evalEdit;
    const name=action==='rename'?prompt('评测名称（留空恢复默认名称）',display?.name||''):null;
    if(action==='rename'&&name===null)return;
    if(action==='trash'&&!confirm('将此评测移至回收站？可以从回收站恢复。'))return;
    button.disabled=true;
    try {
      await post('evaluation-edit',{id:experiment,record,action,name});
      await refresh();
      message.textContent=({rename:'名称已保存。',archive:'已归档。',trash:'已移至回收站。',restore:'已恢复。'})[action];
    }catch(error){message.textContent=error.message;}
    finally{button.disabled=false;}
  };
}

export function metricBars(rows,key,label,unit) {
  const points=rows.filter(row=>num(row[key])!=='—');
  if(!points.length)return note('此指标暂无有效数据。');
  const values=points.map(row=>Number(row[key])), lower=Math.min(0,...values), upper=Math.max(0,...values);
  const percent=value=>100*(value-lower)/(upper-lower||1);
  return `<figure class="evaluation-bars"><figcaption>${esc(unit)}</figcaption><ul>${points.map((row,i)=>{
    const value=values[i];
    return `<li><span>${esc(label(row))}</span><span class="evaluation-bar-track" aria-hidden="true"
      style="--zero:${percent(0)}%;--start:${percent(Math.min(0,value))}%;--length:${Math.abs(percent(value)-percent(0))}%"><i></i></span>
      <span>${num(value,4)}</span></li>`;
  }).join('')}</ul></figure>`;
}

export function evaluationPanel(container, entry, {
  initialStage, initialCheckpoint, runs=[], preferredRun, groupNames=new Map(), renderRun, readOnly, reloadRuns,
}) {
  if (!container || !entry) return;
  const experiment=entry.experiment_id;
  const el = selector => $(selector,container);
  container.innerHTML = panel('chart','评测工作台','',`<details data-eval-new ${readOnly?'hidden':''}><summary>新建评测</summary>
    <label>评测类型 <select data-eval-mode>${options([['model','检查点与传统基线'],
      ...(entry.number?[['classical','仅传统算法（验证集）']]:[])])}</select></label>
    <div data-eval-model><form class="toolbar" data-eval-form hidden>
    <label>模型检查点 <select name="snapshot"></select></label>
    <label>划分 <select name="split"><option value="val">验证集</option><option value="test">测试集</option></select></label>
    <label>起始场景序号 <input name="start" type="number" min="0" value="0" required></label>
    <label>场景上限 <input name="limit" type="number" min="1" max="1000" value="12" required></label>
    <div class="row">${optional.map(([key,label],index)=>`<label><input name="metric" type="checkbox" value="${key}" ${index<2?'checked':''}> ${label}</label>`).join('')}</div>
    <label data-eval-calibration hidden><input name="calibrated" type="checkbox"> 固定分区增益（独立评测）</label>
    <button type="submit" data-eval-run>评测 / 补充缺失指标</button>
    <button type="submit" data-eval-repeat>重新评测</button>
    </form><p data-eval-hint></p><details data-eval-batch><summary>同条件批量评测</summary><label>加入模型检查点 <select data-batch-picker></select></label>
    <button type="button" data-batch-add>加入对照</button><ul data-batch-models></ul>
    <button data-batch-start>提交对照评测</button></details></div>
    <form class="toolbar" data-eval-classical hidden>
      <label>数据版本 <input name="dataset" required value="${esc(entry.plan?.dataset||entry.dataset_version)}"></label>
      <label>MIC <select name="mic">${options([8,6,4,3,2],entry.plan?.mic_count||8)}</select></label>
      <label>场景上限 <input name="limit" type="number" min="1" max="1000" value="12" required></label>
      <button>评测前 N 个验证场景</button>
    </form></details>
    <p data-eval-message role="status"></p><div data-eval-progress></div>
    <div class="toolbar"><label>记录状态 <select data-eval-state>${options(recordStateOptions)}</select></label>
      <label>记录 <select data-eval-history></select></label></div>
    <div data-eval-result></div>`);
  const form=el('[data-eval-form]'), message=el('[data-eval-message]'), result=el('[data-eval-result]');
  const field=name=>form.elements.namedItem(name);
  const chooser=field('snapshot');
  const history=el('[data-eval-history]'), state=el('[data-eval-state]');
  const mode=el('[data-eval-mode]'), classical=el('[data-eval-classical]');
  const library=readOnly?Promise.resolve([]):api('models').catch(()=>[]);
  let historyMetric='si_sdri_db';
  mode.onchange=()=>{
    classical.hidden=mode.value!=='classical';
    el('[data-eval-model]').hidden=!classical.hidden;
  };
  const batch=new Set();
  const batchPicker=el('[data-batch-picker]');
  let data, timer, initialized=false, requesting=false, submitted;
  const snapshot=()=>data?.snapshots.find(item=>keyOf(item)===chooser.value);
  const owned=item=>data.records.filter(row=>row.identity.stage===item.stage &&
    row.identity.weight_sha256===item.sha256);
  function pick(record) {
    field('split').value=record.identity.split;
    field('start').value=startOf(record);
    field('limit').value=record.identity.scene_ids.length;
    state.value=stateOf(record);
    renderHistory(record.evaluation_id);
  }
  function detailRows(record) {
    const target=el('[data-eval-rows]'), revision=el('[data-eval-revision]'), algorithm=el('[data-eval-algorithm]');
    const prev=el('[data-eval-prev]'), next=el('[data-eval-next]');
    let page=1, serial=0;
    const load=async()=>{
      const request=++serial;
      try {
        const view=await api('evaluation-rows',{id:experiment,evaluation:record.evaluation_id,
          revision:revision.value,algorithm:algorithm.value,page});
        if(request!==serial||!target.isConnected)return;
        const values=view.rows.map(row=>({...row,
          base:row.failure?'计算失败':row.si_sdr_db!=null?num(row.si_sdr_db,4):'不适用',
          ...Object.fromEntries(optional.map(([key])=>[key,row[key]!=null?num(row[key],5):
            states[row[key+'_status']] || (row.failure?'计算失败':'未评测')]))}));
        target.innerHTML=`<p>第 ${page} 页 · ${view.total} 行 · ${esc(view.timing.device)} · ${esc(view.timing.processor)}
          · ${esc(view.timing.workers)} worker · ${esc(view.timing.run_id)}</p>`+
          table(values,[['scene_id','场景'],['zone','区域'],['base','SI-SDR (dB)'],...optional,['failure','推理失败']]);
        prev.disabled=page<=1;
        next.disabled=page*30>=view.total;
      } catch(error) {if(target.isConnected)target.innerHTML=note(error.message,true);}
    };
    target.parentElement.ontoggle=()=>{if(target.parentElement.open)load();};
    revision.onchange=algorithm.onchange=()=>{page=1;load();};
    prev.onclick=()=>{page--;load();};
    next.onclick=()=>{page++;load();};
  }
  function renderHistory(preferred=history.value) {
    const groups=new Map();
    const add=(group,id,name)=>{
      if(!groups.has(group))groups.set(group,[]);
      groups.get(group).push([id,name]);
    };
    for(const row of data?.records||[]) {
      if(stateOf(row)!==state.value)continue;
      const identity=row.identity;
      const step=data.snapshots.find(item=>item.stage===identity.stage&&item.sha256===identity.weight_sha256)?.step;
      add('检查点评测',row.evaluation_id,
        `${nameOf(row)}${identity.postprocess?' · 固定分区增益':''} · ${step==null?'':step.toLocaleString()+' 步 · '}${identity.weight_sha256.slice(0,12)} · ${row.evaluation_id.slice(5,13)}${row.invalidation?' · 已失效':''}`);
    }
    for(const run of runs) {
      if(stateOf(run)!==state.value)continue;
      const meta=run.metadata, stats=run['statistics.json']||{};
      const training=meta.evaluation_protocol==='neural-training-validation-v1';
      const group=training?groupNames.get(stats.group_id)||stats.group_name||'训练阶段':'独立评测与诊断';
      const name=run.display?.name||(training?`${stats.start_step??0}–${stats.end_step??meta.training_steps} 步`
        :`${meta.dataset_version} · ${meta.evaluation_protocol} · ${meta.mic_counts.join('/')} MIC`);
      add(group,meta.run_id,`${name} · ${meta.date} · ${meta.run_id.slice(-8)}${run.invalidation?' · 已失效':''}`);
    }
    const wanted=[...groups.values()].some(rows=>rows.some(([id])=>id===preferred))?preferred:undefined;
    history.innerHTML=groups.size?[...groups].map(([group,items])=>
      `<optgroup label="${esc(group)}">${options(items,wanted)}</optgroup>`).join(''):options([['','暂无记录']]);
    history.disabled=!groups.size;
    renderResult();
  }
  function render() {
    const current=snapshot();
    const running=current&&data.tasks.some(task=>task.status==='running'&&task.source_run===current.stage&&
      task.weight_sha256===current.sha256);
    form.hidden=!data.snapshots.length;
    const calibrated=field('calibrated');
    calibrated.disabled=!current?.exists||!current?.calibrated_available;
    el('[data-eval-calibration]').hidden=calibrated.disabled;
    if(calibrated.disabled)calibrated.checked=false;
    el('[data-eval-batch]').hidden=data.snapshots.filter(item=>item.exists).length<2;
    el('[data-eval-hint]').textContent=!data.snapshots.length?'此实验暂无可选检查点。'
      :current&&!current.exists?'本机缺少该权重，可查看历史结果。':'';
    form.querySelectorAll('button').forEach(button=>{
      button.disabled=requesting||running||!current?.exists||!Object.keys(current.counts).length;
    });
  }
  function renderResult() {
    const run=runs.find(item=>item.metadata.run_id===history.value);
    const record=data?.records.find(item=>item.evaluation_id===history.value);
    const selected=record||run;
    if(!selected){result.innerHTML=note('此状态暂无评测或训练记录。');return;}
    const editable=!readOnly&&(record||run.metadata.evaluation_protocol!=='neural-training-validation-v1');
    const controls=editable?recordActions(selected.display):'';
    result.innerHTML=`<div data-eval-actions>${controls}</div><div data-eval-content></div>`;
    const content=el('[data-eval-content]');
    if(controls)bindRecordActions(el('[data-eval-actions]'),experiment,history.value,selected.display,async()=>{
      if(run){runs=await reloadRuns();renderHistory();}
      else await refresh();
      const same=history.value===(record?.evaluation_id||run?.metadata.run_id);
      (same?el('[data-eval-edit=rename]'):state)?.focus();
    },message);
    if(run){renderRun(run,content);return;}
    const identity=record.identity;
    const model=identity.model.name||'neural_baseline_v0';
    const comparison=stateOf(record)==='active'&&!record.invalidation?data.records.filter(row=>stateOf(row)==='active'&&!row.invalidation&&
      row.parts.identity.key===record.parts.identity.key&&row.identity.neural_version===identity.neural_version&&
      row.identity.model.name===identity.model.name&&
      row.identity.postprocess?.algorithm===identity.postprocess?.algorithm).flatMap(row=>{
        const step=data.snapshots.find(item=>item.sha256===row.identity.weight_sha256&&item.stage===row.identity.stage)?.step;
        const source=runs.find(run=>run.metadata.run_id===row.identity.stage)?.['statistics.json'];
        const group=groupNames.get(source?.group_id)||source?.group_name||row.identity.weight_sha256.slice(0,12);
        return row.summary.filter(value=>value.algorithm===model).map(value=>({...value,step,group}));
      }):[];
    const plottedMetrics=[...columns,...optional.filter(([key])=>record.metrics.includes(key))];
    if(!plottedMetrics.some(([key])=>key===historyMetric))historyMetric='si_sdri_db';
    const summaries=record.summary.map(row=>({...row,...Object.fromEntries(
      optional.map(([key])=>[key,summaryValue(row,key)]))}));
    content.innerHTML=`<p><strong>${esc(record.display?.name||'检查点评测')}</strong>${identity.postprocess?' · 固定分区增益':''} · ${esc(groupRange(record))} · ${esc(identity.dataset)} · ${identity.mic_count} MIC · 修订 ${record.revision}</p>
      ${record.invalidation?note('来源训练已失效 · '+record.invalidation.reason):''}
      <details><summary>评测口径与检查点</summary><p>${esc(identity.reference)} · ${esc(record.checkpoint_id)} · SHA-256 <small>${esc(identity.weight_sha256)}</small></p>
      <p>缺失指标 ${esc([...record.missing,...(record.missing_amplitude||[])].map(key=>optional.find(item=>item[0]===key)?.[1]||key).join('、')||'无')}</p></details>
      <div class="toolbar"><label>图表指标 <select data-history-metric>${options(plottedMetrics.map(([key,label])=>[key,label]),historyMetric)}</select></label>
      <label>逐区算法 <select data-history-algorithm>${options(Object.keys(record.parts),model)}</select></label>
      ${!readOnly&&data.snapshots.some(item=>item.stage===identity.stage&&item.sha256===identity.weight_sha256)
        ?'<button data-use-scope>将此范围用于新评测</button>':''}</div>
      <div class="grid two" data-history-plots></div>
      <details><summary>算法指标明细</summary>
      ${table(summaries,[['algorithm','算法'],...plottedMetrics])}</details>
      <details><summary>逐场景指标、修订与计时</summary>
      <div class="toolbar"><label>修订 <select data-eval-revision>${options(record.revisions.map(item=>[item.revision,`${item.revision} · ${reasons[item.note]||item.note}`]),record.revision)}</select></label>
      <label>算法 <select data-eval-algorithm>${options(Object.keys(record.parts),model)}</select></label>
      <button data-eval-prev>上一页</button><button data-eval-next>下一页</button></div>
      <div data-eval-rows></div></details>`;
    const metric=el('[data-history-metric]'), algorithm=el('[data-history-algorithm]');
    const plot=()=>{
      historyMetric=metric.value;
      const unit=metric.selectedOptions[0].text;
      const trend=comparison.filter(row=>row.step!=null&&num(row[historyMetric])!=='—');
      el('[data-history-plots]').innerHTML=panel('chart','算法对比','',metricBars(record.summary,historyMetric,row=>labels[row.algorithm]||row.algorithm,unit))
        +panel('chart','四区表现','',metricBars((record.zones||[]).filter(row=>row.algorithm===algorithm.value),historyMetric,row=>row.zone,unit))
        +(trend.length>1?`<div class="evaluation-trend">${panel('chart','同条件检查点对比','',
          chart(trend,{x:'step',y:historyMetric,group:'group',label:'累计步',unit}))}</div>`:'');
    };
    metric.onchange=algorithm.onchange=plot;
    plot();
    const use=el('[data-use-scope]');
    if(use)use.onclick=()=>{
      const item=data.snapshots.find(item=>item.stage===identity.stage&&item.sha256===identity.weight_sha256);
      updateChooser(keyOf(item));
      chooser.dispatchEvent(new Event('change',{bubbles:true}));
      mode.value='model';mode.onchange();
      el('[data-eval-new]').open=true;
      pick(record);
      field('calibrated').checked=Boolean(snapshot()?.calibrated_available&&identity.postprocess);
      render();
      chooser.focus();
    };
    detailRows(record);
  }
  history.onchange=renderResult;
  state.onchange=()=>renderHistory();
  let updateChooser;
  function renderProgress() {
    const target=el('[data-eval-progress]');
    const open=new Set([...target.querySelectorAll('details[open]')].map(detail=>detail.parentElement.dataset.evalTask));
    const tasks=data.tasks.filter(task=>task.scene_range);
    const active=tasks.filter(task=>task.status==='running');
    const current=snapshot();
    const classicalTask=data.tasks.find(task=>task.classical);
    const recent=el('[data-eval-new]').open&&current&&tasks.find(task=>task.source_run===current.stage && task.weight_sha256===current.sha256);
    const visible=recent && !active.includes(recent) ? [...active,recent] : active;
    const classicalProgress=classicalTask&&(classicalTask.status==='running'||classicalTask.failure||classicalTask.status.endsWith('failed')||mode.value==='classical')
      ?note(`传统算法 · ${classicalTask.dataset} · ${({running:'正在评测',pending:'正在归档',archived:'已完成',failed:'失败',archive_failed:'归档失败'})[classicalTask.status]||classicalTask.status}${classicalTask.failure?' · '+classicalTask.failure:''}`,Boolean(classicalTask.failure)):'';
    target.innerHTML=classicalProgress+visible.map(task=>taskProgress(task,data.snapshots,open.has(task.run_id))).join('');
    classical.querySelector('button').disabled=requesting||data.tasks.some(task=>task.classical&&!task.failure&&['running','pending'].includes(task.status));
  }
  el('[data-eval-new]').ontoggle=()=>{if(data)renderProgress();};
  async function refresh(finished) {
    const next=await api('experiment-evaluations',{id:experiment});
    if(!container.isConnected)return;
    data=next;
    const picks=[...data.snapshots].sort((a,b)=>b.step-a.step);
    const indexed=await library;
    if(!container.isConnected)return;
    const rows=picks.map(item=>({...indexed.find(row=>row.id===item.checkpoint&&row.experiment_id===experiment),...item}));
    const preferred=initialCheckpoint ? picks.find(item=>item.checkpoint===initialCheckpoint) :
      picks.find(item=>(!initialStage||item.stage===initialStage)&&item.role==='best');
    finished ||= submitted && data.tasks.find(item=>item.run_id===submitted.run_id && item.status==='archived');
    const task=(finished && data.tasks.find(item=>item.run_id===finished.run_id)) || (!initialized && !initialCheckpoint && data.tasks.find(item=>item.status==='running' && item.scene_range));
    const matching=task && picks.find(item=>item.stage===task.source_run && item.sha256===task.weight_sha256
      && item.role===task.role);
    const storageKey=`zonepick.evaluation.${experiment}`;
    const prior=(matching && keyOf(matching)) || chooser.value ||
      (initialCheckpoint ? preferred && keyOf(preferred) : sessionStorage.getItem(storageKey) || (preferred && keyOf(preferred)));
    for(const row of rows)if(row.integrity_error) {
      const item=data.snapshots.find(item=>keyOf(item)===keyOf(row));
      item.exists=false;
    }
    updateChooser=mountModelPicker(chooser,rows,{key:keyOf,value:prior||'',scope:row=>row.stage});
    chooser.onchange=()=>{
      sessionStorage.setItem(storageKey,chooser.value);
      field('calibrated').checked=false;
    };
    mountModelPicker(batchPicker,rows.filter(row=>row.exists&&!row.integrity_error),{key:keyOf});
    renderBatch();
    if(finished?.classical&&reloadRuns){runs=await reloadRuns();state.value='active';}
    const current=snapshot();
    if(!initialized&&initialCheckpoint&&!readOnly)el('[data-eval-new]').open=true;
    const record=finished?.evaluation_id?data.records.find(row=>row.evaluation_id===finished.evaluation_id)
      :!initialized&&current?owned(current).find(row=>stateOf(row)==='active'&&row.identity.split==='val'):null;
    if(record)pick(record);
    else renderHistory(finished?.classical?finished.run_id:history.value||preferredRun||data.records.find(row=>stateOf(row)==='active')?.evaluation_id);
    if(!initialized&&!data.snapshots.length&&entry.number)mode.value='classical';
    mode.onchange();
    initialized=true;
    render();
    renderProgress();
  }
  function schedule() {
    clearTimeout(timer);
    if(container.isConnected)timer=setTimeout(poll, data?.tasks.some(task=>task.status==='running')?1500:4000);
  }
  async function poll() {
    if(!container.isConnected)return;
    try {
      if (!data) await refresh();
      else if (!requesting) {
        const prior=new Map(data.tasks.map(task=>[task.run_id,task.status]));
        const tasks=await api('evaluation-tasks',{id:experiment});
        if(!container.isConnected || requesting)return;
        const finished=tasks.find(task=>task.status==='archived' && prior.get(task.run_id)!=='archived');
        if (finished) {
          await refresh(finished);
          message.textContent='已更新评测结果。';
        } else {
          const changed=tasks.some(task=>task.status!==prior.get(task.run_id));
          data.tasks=tasks;
          if(changed)render();
          renderProgress();
        }
      }
      if(message.dataset.disconnected) {
        delete message.dataset.disconnected;
        if(message.textContent==='暂时无法读取进度，正在重连。')message.textContent='';
      }
    } catch(error) {
      if(!data){message.textContent=error.message;return;}
      message.dataset.disconnected='true';
      message.textContent='暂时无法读取进度，正在重连。';
    } finally {schedule();}
  }
  function renderBatch() {
    const list=el('[data-batch-models]');
    list.innerHTML=(data?.snapshots||[]).filter(item=>batch.has(keyOf(item))).map(item=>
      `<li>${item.step} 步 · ${esc(item.role.split(':')[0])} · SHA-256 ${esc(item.sha256.slice(0,12))}
      <button type="button" data-remove-model="${esc(keyOf(item))}">移除</button></li>`).join('');
    list.onclick=event=>{
      const key=event.target.dataset.removeModel;
      if(key){batch.delete(key);renderBatch();}
    };
  }
  el('[data-batch-add]').onclick=()=>{
    const picked=data?.snapshots.find(item=>keyOf(item)===batchPicker.value);
    if(!picked||batch.size>=8)return;
    if(data.snapshots.some(item=>batch.has(keyOf(item))&&item.sha256===picked.sha256)){
      message.textContent='该权重已加入对照。';return;
    }
    batch.add(keyOf(picked));renderBatch();
  };
  el('[data-batch-start]').onclick=async event=>{
    const button=event.currentTarget;
    const selected=batch;
    const models=data?.snapshots.filter(item=>selected.has(keyOf(item))).map(({stage,role,sha256,checkpoint})=>({stage,role,sha256,checkpoint}))||[];
    if(models.length<2||models.length>8){message.textContent='请选择 2 到 8 个检查点';return;}
    if(!form.reportValidity())return;
    button.disabled=true;
    try {
      await post('research-evaluate-batch',{id:experiment,models,split:field('split').value,
        start:Number(field('start').value),limit:Number(field('limit').value),metrics:new FormData(form).getAll('metric'),force:false});
      message.textContent='对照评测已提交，可在任务中心查看。';
    }catch(error){message.textContent=error.message;}
    finally{button.disabled=false;}
  };
  form.oninput=event=>{
    if(event.target.name==='start'||event.target.name==='limit')render();
  };
  form.onchange=event=>{
    if(event.target.name!=='metric'){render();renderProgress();}
  };
  form.onsubmit=async event=>{
    event.preventDefault();
    if(requesting || !snapshot())return;
    const current=snapshot();
    requesting=true; submitted=null;render();
    try {
      const response=await api('experiment-evaluate',null,{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({id:experiment,stage:current.stage,role:current.role,sha256:current.sha256,checkpoint:current.checkpoint,split:field('split').value,
          start:Number(field('start').value),limit:Number(field('limit').value),metrics:new FormData(form).getAll('metric'),
          calibrated:field('calibrated').checked,force:event.submitter?.matches('[data-eval-repeat]')||false})});
      submitted=response;

      message.textContent=response.status==='reused'?'已复用现有评测。':'CPU 评测已提交。';
    }catch(error){message.textContent=error.message;}
    finally{
      try {await refresh(submitted?.status==='reused'?submitted:null);}
      catch {message.textContent='暂时无法读取进度，正在重连。';}
      finally {requesting=false;submitted=null;if(data)render();schedule();}
    }
  };
  classical.onsubmit=async event=>{
    event.preventDefault();
    if(requesting||!data)return;
    requesting=true;renderProgress();
    const fields=new FormData(classical);
    try{
      submitted=await post('research-evaluate',{id:experiment,dataset:fields.get('dataset'),
        mic:Number(fields.get('mic')),limit:Number(fields.get('limit'))});
      message.textContent='传统算法评测已提交。';
      await refresh();
    }catch(error){message.textContent=error.message;}
    finally{requesting=false;submitted=null;if(data){render();renderProgress();}schedule();}
  };
  renderHistory(preferredRun);
  poll();
}
