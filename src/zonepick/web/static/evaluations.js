import {coreMetrics,rowInspector} from './metrics-table.js';
import {targets,baseMetrics as columns, optionalMetrics as optional, timingMetrics, metricLabels, metricStates as states, displayMetric, summaryMetric, timingLabels} from './evaluation-metrics.js';
import {zoneGrid} from './zones.js';
import {variantName} from './inference.js';
import { compatibleGainProfiles, gainSource, outputLabel, outputModes, profileChoices, profileDetail } from './calibration.js';
import { checkpointRole, modelLabel, mountModelPicker } from './models.js';
import { $, api, chart, esc, note, num, options, panel, post, table, waitAction } from './ui.js';

const metricPresets={basic:[],zones:['output_snr_db'],amplitude:['rms_ratio','rms_error','signed_gain','projection_error','polarity_reversed','output_snr_db','sd_sdr_db','output_peak','clip_fraction'],quality:['stoi','pesq_wb']};
metricPresets.all=optional.map(([key])=>key);
const reasons = {imported:'历史导入', initial:'首次评测', supplement:'补算指标',
  numeric_drift:'独立数值修订', explicit_repeat:'重新评测'};
const protocolFields = {
  dataset:'数据集版本', split_hash:'划分摘要', split:'数据划分', scene_ids:'场景范围',
  shard_sha256:'声学分片摘要', mic_count:'麦克风数量', channel_ids:'通道布局',
  reference:'参考语音', alignment:'时间对齐', protocol:'评测协议', sample_rate:'采样率',
  classical_version:'指标与传统算法实现', architecture:'模型结构', output:'输出与校准策略',
  step:'检查点步数', group:'实验组', saved_protocol:'已保存评测协议',
  physical_M0_layout:'物理 M0 目标与登记阵列', same_spatialnet:'SpatialNet-small 主体结构',
  same_random_training:'训练条件与检查点选择规则', matched_output:'输出策略与增益拟合范围',
};
function previewValue(value) {
  if (Array.isArray(value) && value.length > 12) return `${value[0]} 至 ${value.at(-1)}（${value.length} 项）`;
  return value == null ? '缺少记录' : typeof value === 'string' ? value : JSON.stringify(value);
}
const groupRange = row=>`${row.identity.split} · ${row.identity.scene_ids[0]}–${row.identity.scene_ids.at(-1)} · ${row.identity.scene_ids.length} 场景`;
const startOf = row=>Number(row.identity.scene_ids[0].split('-').at(-1));
const keyOf = row=>`${row.stage}:${row.role}`;

const phases = {metrics:'正在计算指标', planning:'正在规划', inference:'正在推理', base:'正在计算基础指标',
  prediction_cache:'复用预测缓存', stoi:'正在计算 STOI', pesq_wb:'正在计算 PESQ-WB',
  summarizing:'正在汇总', archiving:'计算完成，正在归档', complete:'已完成'};
const algorithmStates = {pending:'待计算', inference:'正在推理', metrics:'正在计算指标',
  reused:'复用已有结果', completed:'已完成', failed:'失败'};
const labels = {identity:'Identity', das:'DAS', mvdr:'MVDR', spatialnet_small:'SpatialNet-small'};
const power = value => value == null ? '—' : Number(value).toExponential(3);
const zoneFields = [
  ['si_sdr_db','有人区 SI-SDR (dB)',value=>num(value,2)],
  ['si_sdri_db','有人区 SI-SDRi (dB)',value=>num(value,2)],
  ['output_snr_db','有人区波形 SNR (dB)',value=>num(value,2)],
  ['empty_power','空区功率均值',power],
  ['empty_power_p90','空区功率 P90',power],
  ['empty_power_max','空区功率最大值',power],
  ['empty_power_max_scene','最大值场景'],
];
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
  const target=targets[key];
  const values=points.map(row=>Number(row[key]));
  const lower=Math.min(0,...values), upper=Math.max(0,target??0,key==='polarity_reversed'?1:0,...values);
  const scale=Math.max(Math.abs(lower),Math.abs(upper))||1;
  const start=lower/scale, span=upper/scale-start||1;
  const percent=value=>100*(value/scale-start)/span;
  return `<figure class="evaluation-bars"><figcaption>${esc(unit)}${target==null?'':` · 目标 ${displayMetric(key,target)}`}</figcaption>
    <ul>${points.map((row,i)=>{
      const value=values[i];
      return `<li><span>${esc(label(row))}</span><span class="evaluation-bar-track" aria-hidden="true"
        style="--zero:${percent(0)}%;--start:${percent(Math.min(0,value))}%;--length:${Math.abs(percent(value)-percent(0))}%"><i></i>
        ${target>0?`<b style="left:${percent(target)}%"></b>`:''}</span>
        <span>${displayMetric(key,value)}</span></li>`;
    }).join('')}</ul></figure>`;
}

function zoneOverview(rows,key) {
  return zoneGrid(id=>{
    const row=rows.find(item=>item.zone===id);
    const count=row?.[key+'_ok']??row?.[key+'_count'];
    return (row?summaryMetric(row,key):'—')+(count==null?'':`<small>${esc(count)} 个有效样本</small>`);
  });
}

export function evaluationPanel(container, entry, {
  initialStage, initialCheckpoint, initialGain, runs=[], preferredRun, groupNames=new Map(), renderRun, readOnly, reloadRuns,
}) {
  if (!container || !entry) return;
  const experiment=entry.experiment_id;
  const novelty=entry.number==='EXP-0011'&&entry.experiment_id.startsWith('R-');
  const baselineOwner='R-a93ac905fe9041d5829cfe8ab60feb43';
  const baselineSha='5329dd81424cf0ab138451a556918c71dd7c43d27441fcdabf37c6b9a1cdd049';
  const stateKey=`zonepick.eval.scope.${experiment}`;
  const savedScope=JSON.parse(sessionStorage.getItem(stateKey)||'{}');
  const draftKey=`zonepick.eval.models.${experiment}`;
  const loadDraft=kind=>new Map(JSON.parse(sessionStorage.getItem(draftKey+'.'+kind)||'[]'));
  const el = selector => $(selector,container);
  container.innerHTML = panel('chart','评测工作台','',`<details data-eval-new ${readOnly?'hidden':''}><summary>新建评测</summary><label>工作流程 <select data-eval-workflow>
    <option value="regular">常规科研评测</option><option value="mechanism">科研机制研究</option></select></label>
    <p data-eval-loading role="status">正在读取评测条件和模型…</p><div class="row between"><nav class="segments evaluation-steps" aria-label="评测步骤">
      ${['评测目的','评测条件','对照对象','评价指标','预览提交'].map((label,i)=>`<button type="button" data-step-button="${i+1}">${i+1}. ${label}</button>`).join('')}
    </nav><label><input type="checkbox" data-eval-compact> 紧凑模式</label></div>
    <label data-eval-step="1">评测目的 <select data-eval-mode>${options([
      ['model','单检查点评测'],['groups','实验组横向对照'],['stages','同一系列训练阶段对照'],
      ['supplement','补充已有评测指标'],['repeat','重新评测'],
      ...(entry.number?[['classical','传统算法评测（验证集）']]:[])])}</select></label>
    <div data-eval-model>
    <div class="toolbar" data-protocol-toolbar data-eval-step="2">
      <label>评测方案 <select data-profile-picker></select></label>
      <label>方案名称 <input data-profile-name maxlength="100"></label>
      <button data-profile-action="create">保存新方案</button><button data-profile-action="edit">保存修改</button>
      <button data-profile-action="copy">复制</button><button data-profile-action="archive">归档</button>
      <button data-profile-action="restore">恢复</button>
    </div>
    <form class="toolbar" data-eval-form hidden>
    ${novelty?'<div class="row" data-eval-step="2"><button type="button" data-exp11-range="0">首轮 32 场景</button><button type="button" data-exp11-range="32">追加 128 场景</button></div>':''}
    <label data-eval-step="2">划分 <select name="split"><option value="train">训练集</option><option value="val" selected>验证集</option><option value="test">测试集</option></select></label>
    <label data-eval-step="2">起始场景序号 <input name="start" type="number" min="0" value="0" required></label>
    <label data-eval-step="2">场景上限 <input name="limit" type="number" min="1" max="1000" value="${novelty?32:12}" required></label>
    <label data-eval-step="3">模型检查点 <select name="snapshot"></select></label>
    <label data-eval-step="3" data-variant-select>推理对象 <select name="variant_id"></select></label>
    <label data-eval-step="4">指标预设 <select name="metric_preset">${options([['basic','基础分离'],['zones','四区基线'],['amplitude','幅度与极性'],['quality','语音质量'],['all','完整科研评测'],['custom','自定义']],novelty?'all':'quality')}</select></label>
    <details data-eval-step="4"><summary>具体指标</summary><div class="row">${optional.map(([key,label],index)=>`<label><input name="metric" type="checkbox" value="${key}" ${novelty||index<2?'checked':''}> ${label}</label>`).join('')}</div></details>
    <button type="submit" data-eval-run data-eval-step="5">预览评测 / 补充指标</button>
    <button type="submit" data-eval-repeat data-eval-step="5">预览重新评测</button>
    </form><p data-eval-hint data-eval-step="3"></p><div data-single-registration data-eval-step="3"></div><details data-eval-batch data-eval-step="3"><summary>同条件批量评测</summary><label>加入模型检查点 <select data-batch-picker></select></label>
    <label>推理对象 <select data-batch-variant></select></label><button type="button" data-batch-add>加入所选对象</button>
    <div class="toolbar"><label>固定训练步数 <input type="number" data-group-budget min="1" placeholder="输入累计步数"></label>
    <label>检查点规则 <select data-group-rule><option value="final">该步最终状态</option><option value="best">训练验证最优</option></select></label>
    <button type="button" data-batch-groups>加入勾选组</button>
    <button type="button" data-baseline-add>加入公共 A12000</button>
    </div><div data-batch-registration><fieldset data-mechanism-tools hidden><legend>为所选检查点登记推理方案</legend>
    <div class="toolbar"><label>模块操作 <select data-operation>${options(outputModes.filter(([key])=>key!=='deployment'),'fixed')}</select></label>
    <label data-gain-source>增益配置 <select data-variant-gain></select></label>
    <button type="button" data-register-variant>登记并选用</button>
    <button type="button" data-mechanism>生成 EXP-0011 十项对照</button></div><div data-gain-detail></div></fieldset></div>
    <details><summary>允许变化的研究变量</summary>
    <label><input type="checkbox" data-variable="architecture"> 模型结构</label>
    <label><input type="checkbox" data-variable="mic_count"> MIC 与通道布局</label>
    <p>跨麦数对照要求相同的随机初始化规则、训练条件、实际步数及输出策略。各组固定增益使用同一训练场景范围分别拟合。</p></details>
    <div data-group-picks></div><p data-batch-count class="muted"></p><ul data-batch-models></ul>
    <button type="button" data-clear-batch>清空对照对象</button></details>
      <button type="button" data-batch-start data-eval-step="5">预览对照评测</button>
      <div data-plan-preview data-eval-step="5"></div></div>
    <form class="toolbar" data-eval-classical data-eval-step="2 3 4 5" hidden>
      <label>数据版本 <input name="dataset" required value="${esc(entry.plan?.dataset||entry.dataset_version)}"></label>
      <label>MIC <select name="mic">${options([8,6,4,3,2],entry.plan?.mic_count||8)}</select></label>
      <label>场景上限 <input name="limit" type="number" min="1" max="1000" value="12" required></label>
      <button>评测前 N 个验证场景</button>
    </form><div class="row evaluation-step-actions">
      <button type="button" data-step-back>上一步</button>
      <button type="button" class="primary" data-step-next>下一步</button>
    </div></details>
    <p data-eval-message role="status"></p>
    <details data-eval-current><summary>当前任务</summary><div data-eval-progress></div></details>
    <details open data-eval-archive><summary>正式评测历史</summary>
    <div class="toolbar"><label>记录状态 <select data-eval-state>${options(recordStateOptions)}</select></label>
      <label>评测协议 <select data-history-protocol></select></label>
      <label>实验组 <select data-history-group></select></label>
      <label>检查点步数 <select data-history-step></select></label>
      <label>输出策略 <select data-history-output></select></label>
      <label>记录 <select data-eval-history></select></label></div>
    <div data-eval-result></div></details><details><summary>对照分析</summary><div data-comparison-sets></div></details>`);
  const form=el('[data-eval-form]'), message=el('[data-eval-message]'), result=el('[data-eval-result]');
  const field=name=>form.elements.namedItem(name);
  const chooser=field('snapshot');
  const history=el('[data-eval-history]'), state=el('[data-eval-state]');
  const protocolFilter=el('[data-history-protocol]');
  const groupFilter=el('[data-history-group]'), stepFilter=el('[data-history-step]'), outputFilter=el('[data-history-output]');
  const outputOf=row=>row.semantic==='complete'?'deployment':row.semantic==='ablate'?'ablate':
    row.provenance?.output_mode||(row.identity.postprocess?'fixed':'historical');
  const historyOutputLabel=mode=>mode==='deployment'?'完整模型':mode==='ablate'?'消融内置固定增益':outputLabel(mode);
  const splitLabel=split=>({train:'训练集',val:'验证集',test:'测试集'})[split]||split;
  const describeSnapshot=row=>data.snapshots.find(item=>item.stage===row.identity.stage&&item.sha256===row.identity.weight_sha256);
  const mode=el('[data-eval-mode]'), classical=el('[data-eval-classical]');
  const kind=el('[data-eval-workflow]');
  kind.value=initialGain?'mechanism':savedScope.workflow||'regular';
  const mechanism=()=>kind.value==='mechanism';
  const library=readOnly?Promise.resolve([]):api('models').catch(()=>[]);
  let indexedModels=[];
  let historyMetric='si_sdri_db';
  const comparisonMode=()=>['groups','stages'].includes(mode.value);
  mode.value=initialGain?'model':savedScope.mode==='output'?'groups':savedScope.mode||'model';
  let currentStep=initialGain?3:initialCheckpoint?2:1;
  const compact=el('[data-eval-compact]');
  compact.checked=savedScope.compact===true;
  function showStep(step) {
    currentStep=step;
    for(const target of container.querySelectorAll('[data-eval-step]')) {
      target.classList.toggle('evaluation-step-off',!compact.checked&&!target.getAttribute('data-eval-step').split(' ').includes(String(step)));
    }
    for(const button of container.querySelectorAll('[data-step-button]')) {
      const selected=Number(button.dataset.stepButton)===step;
      button.setAttribute('aria-pressed',String(selected));
      if(selected)button.setAttribute('aria-current','step');
      else button.removeAttribute('aria-current');
    }
    el('[data-step-back]').disabled=step===1;
    el('[data-step-next]').hidden=step===5;
  }
  el('.evaluation-steps').onclick=event=>{
    if(event.target.dataset.stepButton)showStep(Number(event.target.dataset.stepButton));
  };
  el('[data-step-back]').onclick=()=>showStep(Math.max(1,currentStep-1));
  el('[data-step-next]').onclick=()=>showStep(Math.min(5,currentStep+1));
  compact.onchange=()=>{showStep(currentStep);remember();};
  form.addEventListener('invalid',event=>{
    const step=event.target.closest('[data-eval-step]')?.dataset.evalStep;
    if(step)showStep(Number(step));
  },true);
  mode.onchange=()=>{
    for(const option of mode.options)option.disabled=mechanism()&&!['model','groups','stages'].includes(option.value);
    if(mode.selectedOptions[0]?.disabled)mode.value='model';
    classical.hidden=mode.value!=='classical';
    el('[data-eval-model]').hidden=!classical.hidden;
    const comparison=comparisonMode();
    const tools=el('[data-mechanism-tools]');
    el(comparison?'[data-batch-registration]':'[data-single-registration]').append(tools);
    tools.hidden=!mechanism();
    el('[data-register-variant]').textContent=comparison?'登记并加入对照':'登记并选用';
    el('[data-mechanism]').hidden=!novelty||!comparison;
    el('[data-eval-batch]').open=comparison;
    el('[data-eval-batch]').hidden=readOnly||!comparison;
    el('[data-batch-start]').hidden=!comparison;
    el('[data-eval-run]').hidden=comparison||mode.value==='repeat';
    el('[data-eval-repeat]').hidden=comparison||mode.value!=='repeat';
    updateOperation();
  };
  mode.addEventListener('change',()=>{invalidatePreview();remember();});
  let batch=loadDraft(kind.value), variants=[];
  kind.onchange=()=>{
    batch=loadDraft(kind.value);
    mode.onchange();invalidatePreview();renderBatch();remember();
  };
  const workflow=el('[data-eval-new]');
  const loading=el('[data-eval-loading]');
  for(const child of workflow.children) {
    if(child!==loading&&child.tagName!=='SUMMARY')child.inert=true;
  }
  showStep(currentStep);
  let profileRows=[], currentProfile=savedScope.profile_id||'', profiles=[];
  const profilePicker=el('[data-profile-picker]');
  const plans=el('[data-plan-preview]');
  const formScope=()=>({split:field('split').value,start:Number(field('start').value),
    limit:Number(field('limit').value),metrics:new FormData(form).getAll('metric')});
  const profileFor=()=>profileRows.find(row=>row.id===currentProfile);
  for(const button of form.querySelectorAll('[data-exp11-range]'))button.onclick=()=>{
    currentProfile='';profilePicker.value='';
    const start=Number(button.dataset.exp11Range);
    applyScope({split:'val',start,limit:start===0?32:128});
    invalidatePreview();remember();
  };
  function applyScope(scope) {
    for(const key of ['split','start','limit'])if(scope[key]!=null)field(key).value=scope[key];
    if(scope.training_budget!=null)el('[data-group-budget]').value=scope.training_budget;
    if(scope.model_rule)el('[data-group-rule]').value=scope.model_rule;
    if(scope.metrics){
      form.querySelectorAll('[name="metric"]').forEach(input=>input.checked=scope.metrics.includes(input.value));
      field('metric_preset').value=Object.entries(metricPresets).find(([,keys])=>
        keys.length===scope.metrics.length&&keys.every(key=>scope.metrics.includes(key)))?.[0]||'custom';
    }
  }
  applyScope(savedScope);
  function remember() {
    sessionStorage.setItem(stateKey,JSON.stringify({...formScope(),profile_id:currentProfile,workflow:kind.value,mode:mode.value,compact:compact.checked}));
  }
  async function refreshProfiles() {
    profileRows=await api('evaluation-profiles',{id:experiment});
    profilePicker.innerHTML=options([['','手动指定范围'],...profileRows.map(row=>[row.id,`${row.name}${row.archived?' · 已归档':''}`])],currentProfile);
  }
  profilePicker.onchange=()=>{
    currentProfile=profilePicker.value;
    invalidatePreview();
    if(profileFor())applyScope(profileFor().scope);
    if(data)render();
    remember();
  };
  el('[data-protocol-toolbar]').onclick=async event=>{
    const action=event.target.dataset.profileAction;
    if(!action)return;
    try{
      const current=snapshot();
      const config={id:experiment,action,profile_id:currentProfile,name:el('[data-profile-name]').value,
        ...(action==='create'||action==='edit'?{scope:{...formScope(),dataset:current?.dataset||'small_v2',
          mic:current?.mic||8,training_budget:Number(el('[data-group-budget]').value),
          model_rule:el('[data-group-rule]').value}}:{})};
      const record=await post('evaluation-profiles',config);
      currentProfile=record.archived?'':record.id;
      await refreshProfiles();
      remember();
      message.textContent='已保存评测方案状态。';
    }catch(error){message.textContent=error.message;}
  };
  function modelRequest(item, variant=null) {
    return {experiment:item.experiment||experiment,stage:item.stage,role:item.role,
      sha256:item.sha256,checkpoint:item.checkpoint,...(variant?{variant_id:variant.id}:{})};
  }
  const chosenVariant=()=>variants.find(row=>row.id===field('variant_id').value);
  function refreshVariantPicker() {
    const current=snapshot(), previous=field('variant_id').value;
    const local=variants.filter(row=>row.source.stage===current?.stage&&row.source.role===current.role);
    field('variant_id').innerHTML=options([['','完整模型'],...local.map(row=>[row.id,variantName(row,indexedModels)])],previous);
  }
  let previewGeneration=0;
  function invalidatePreview() {
    previewGeneration++;
    if (!$("[data-task-cancel]",plans)) plans.replaceChildren();
  }
  for(const type of ['input','change'])container.addEventListener(type,event=>{
    if(event.target.closest('[data-eval-new]')&&!event.target.closest('[data-plan-preview]'))invalidatePreview();
  });
  async function showPreview(models,force=false,fixedStep=null) {
    invalidatePreview();
    const generation=previewGeneration;
    const request={id:experiment,models,...formScope(),profile_id:currentProfile||null,workflow:kind.value,fixed_step:fixedStep,
      variables:['group','step','output',...[...container.querySelectorAll('[data-variable]:checked')].map(el=>el.dataset.variable)],force,include_scenes:true};
    const result=await post('evaluation-preview',request);
    const needsExisting=mode.value==='supplement'&&result.items.some(item=>!['reuse','supplement'].includes(item.execution));
    if(generation!==previewGeneration||!container.isConnected)return;
    showStep(5);
    const actual=result.controls;
    const label=item=>item.model.display||groupNames.get(item.model.group_id)||item.group_name||item.checkpoint||item.model.stage;
    const compared=result.items.filter(item=>!item.error);
    const blocked=result.checks.filter(check=>!check.allowed);
    const allowed=result.checks.filter(check=>check.allowed&&!check.equal);
    const diagnostic=result.diagnostics||{};
    const describe=check=>{
      let values=diagnostic[check.field]||[];
      if(check.field==='same_random_training'){
        const keys=Object.keys(values[0]||{}).filter(key=>new Set(values.map(value=>JSON.stringify(value[key]))).size>1);
        values=values.map((value,index)=>Object.fromEntries([
          ['检查点规则',checkpointRole(diagnostic.checkpoint_role[index])],['实际步数',diagnostic.step[index]],
          ...keys.map(key=>[key,value[key]]),
        ]));
      }
      const detail=values.map((value,index)=>`${check.field==='saved_protocol'?['保存值','当前值'][index]:label(compared[index])}：${previewValue(value)}`);
      return `${protocolFields[check.field]||check.field}${detail.length?' · '+detail.join('；'):''}`;
    };
    const collapsed=models.length-result.items.length;
    const stateLabels={reuse:'已有结果',supplement:'补算指标',derive:'复用原始预测并应用处理',inference:'需要推理',repeat:'显式重新评测'};
    plans.innerHTML=`<section class="panel"><h3>${mechanism()?'科研机制研究':'常规科研评测'} · 提交前核验</h3>
      <p>${new Set(result.items.filter(item=>!item.error).map(item=>item.model.sha256)).size} 个权重 · ${result.items.filter(item=>!item.error).length} 个输出方案${collapsed?` · 已合并 ${collapsed} 个等价输出`:''}</p>
      <p>${actual.scene_ids?.length||0} 个场景 · ${esc(actual.scene_ids?.at(0)||'')}${actual.scene_ids?' 至 ':''}${esc(actual.scene_ids?.at(-1)||'')}</p>
      <p>${esc(actual.dataset||'')} · ${esc(splitLabel(actual.split)||'')} · ${actual.sample_rate||''} Hz · ${esc(actual.reference||'')}</p>
      <p>控制变量 · 数据、实际场景、参考协议、采样率、对齐及评价口径</p>
      <p>研究变量 · ${esc(request.variables.map(key=>({group:'实验组',step:'训练步数',output:'输出策略',architecture:'模型结构',mic_count:'MIC 与通道布局'})[key]).join('、'))}</p>
      <p>评价指标 · SI-SDR、SI-SDRi、空区功率${request.metrics.length?'、'+esc(request.metrics.map(key=>optional.find(([id])=>id===key)?.[1]||key).join('、')):''}</p>
      <div class="evaluation-plan-items">${table(result.items.map(item=>({
        model:label(item),
        architecture:item.architecture?.name==='spatialnet_small'?'SpatialNet-small':item.architecture?.name||'—',
        budget:item.training_budget?.step==null?'—':`${item.training_budget.epoch??'—'} Epoch · ${item.training_budget.step} 步`,
        checkpoint:item.error?'—':`${checkpointRole(item.model.role)} · ${item.checkpoint}`,
        array:item.mic_count?`${item.mic_count} MIC · ${item.channel_ids.join(' / ')}`:'—',
        step:item.step??'—', output:item.error?'—':item.output_mode==='deployment'?(item.training_calibration?'完整模型 · 内置固定增益':'完整模型 · 主体网络'):
          item.variant?variantName(item.variant,indexedModels):outputLabel(item.output_mode),
        status:item.error||stateLabels[item.execution],
      })),[['model','实验组'],['architecture','模型'],['array','阵列'],['budget','累计训练'],['checkpoint','检查点'],['step','实际步数'],['output','推理与校准'],['status','执行方式']])}</div>
      <details><summary>解析后的协议、数据摘要、完整场景与逐项比较</summary>
      <pre>${esc(JSON.stringify({protocol:actual,checks:result.checks,diagnostic,scenes:result.scenes,
        pipelines:result.items.map(({step,l1_weight,raw_cached,processing,variant})=>({step,l1_weight,raw_cached,processing,variant:variant?.id}))},null,2))}</pre></details>
      ${compared.length?`<p>输出区域 · ${esc((diagnostic.zone_order||[]).join('、'))}</p>`:''}
      ${allowed.length?`<details><summary>允许的实验差异</summary><ul>${allowed.map(check=>`<li>${esc(describe(check))}</li>`).join('')}</ul></details>`:''}
      ${new Set(compared.map(item=>item.training_monitoring)).size>1?'<p>训练监控 · 各组续训前验证设置不同。此项只记录监控结果。</p>':''}
      ${blocked.length?`<h4>阻止提交的条件</h4><ul>${blocked.map(check=>`<li>${esc(describe(check))}</li>`).join('')}</ul>`:''}
      ${needsExisting?'<p role="status">该范围与输出方式暂无评测记录，请选择已有记录或使用单模型评测。</p>'
        : result.can_submit?'<button type="button" class="primary" data-plan-submit>确认并提交</button>':'<p role="status">请先解决不可用项或未声明的条件差异。</p>'}</section>`;
    const button=$('[data-plan-submit]',plans);
    if(button)button.onclick=async()=>{
      button.disabled=true;
      try {
        remember();
        const {task}=await post('research-evaluate-batch',{...request,preview_digest:result.preview_digest});
        message.textContent='评测已提交。';
        const cancel=document.createElement('button');
        cancel.type='button';cancel.dataset.taskCancel='';cancel.textContent='取消未启动子任务';
        cancel.onclick=async()=>{await post('evaluation-cancel',{task});cancel.disabled=true;};
        plans.append(cancel);
        const complete=await waitAction(task,()=>!container.isConnected);
        cancel.remove();
        if(complete){message.textContent=`已处理 ${complete.length} 个方案，可查阅对照集合。`;await refresh();await loadCollections();}
      }catch(error){message.textContent=error.message;}
      finally{button.disabled=false;}
    };
  }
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
      prev.disabled=next.disabled=true;
      target.setAttribute('aria-busy','true');
      target.innerHTML=note('正在读取逐场景指标…');
      try {
        const view=await api('evaluation-rows',{id:experiment,evaluation:record.evaluation_id,
          revision:revision.value,algorithm:algorithm.value,page,
          ...Object.fromEntries([...container.querySelectorAll('[data-row-filter]')].map(input=>[input.name,input.value]))});
        if(request!==serial||!target.isConnected)return;
        const fields=[...columns,...optional,...timingMetrics];
        const values=view.rows.map(row=>({...row,...Object.fromEntries(fields.map(([key])=>[key,
          key==='rtf'&&row[key]!=null ? summaryMetric({...row,timing_status:view.timing_status||'legacy_unverified'},key,5) :
          row[key]!=null ? displayMetric(key,row[key]) :
            key==='rtf' ? (row.failure?'计算失败':timingLabels[view.timing_status==='measured'?'unmeasured':view.timing_status]) :
            states[row[key+'_status']] || (row.failure?'计算失败':Object.hasOwn(row,key)?'—':'未评测')]))}));
        const headings=[['scene_id','场景'],['zone','区域'],['snr_db','混合 SNR (dB)',num],...fields,
          ...['FL','FR','RL','RR'].map(zone=>['coupling_'+zone,`${zone} 串扰投影能量`,value=>displayMetric('coupling',value)]),
          ['failure','推理失败']];
        target.innerHTML=`<p>第 ${page} / ${Math.max(1,Math.ceil(view.total/30))} 页 · ${view.total} 行 · ${esc(view.timing.device)} · ${esc(view.timing.processor)}
          · ${esc(view.timing.workers)} worker · ${esc(view.timing.run_id)}</p>`+table(values,headings);
        rowInspector(target,view.rows,headings);
        prev.disabled=page<=1;
        next.disabled=page*30>=view.total;
      } catch(error) {
        if(request!==serial||!target.isConnected)return;
        target.innerHTML=note(error.message,true)+'<button type="button">重试本页</button>';
        $('button',target).onclick=load;
      } finally {
        if(request===serial)target.removeAttribute('aria-busy');
      }
    };
    target.parentElement.ontoggle=()=>{if(target.parentElement.open)load();};
    revision.onchange=algorithm.onchange=()=>{page=1;load();};
    for(const input of container.querySelectorAll('[data-row-filter]'))input.onchange=revision.onchange;
    el('[data-show-leakage]').onclick=()=>{
      el('[data-row-filter][name=sort]').value='empty_power';
      el('[data-row-filter][name=order]').value='desc';
      page=1;
      load();
    };
    el('[data-reset-rows]').onclick=()=>{
      for(const input of container.querySelectorAll('[data-row-filter]'))input.value=input.name==='order'?'asc':'';
      page=1;
      load();
    };
    prev.onclick=()=>{page--;load();};
    next.onclick=()=>{page++;load();};
  }
  function renderHistory(preferred=history.value) {
    const groups=new Map();
    const add=(group,id,name)=>{
      if(!groups.has(group))groups.set(group,[]);
      groups.get(group).push([id,name]);
    };
    const records=(data?.records||[]).filter(row=>stateOf(row)===state.value);
    const snapshots=new Map(records.map(row=>[row,describeSnapshot(row)]));
    const filterOptions=(element,label,choices)=>{
      element.innerHTML=options([['',label],...new Map(choices)],element.value);
    };
    filterOptions(groupFilter,'全部实验组',[...snapshots.values()].filter(row=>row?.group_id)
      .map(row=>[row.group_id,groupNames.get(row.group_id)||row.group_name||'历史实验组']));
    filterOptions(stepFilter,'全部步数',[...new Set([...snapshots.values()].map(row=>row?.step))]
      .filter(step=>step!=null).sort((a,b)=>a-b).map(step=>[String(step),`${step.toLocaleString()} 步`]));
    filterOptions(outputFilter,'全部输出',records.map(row=>[outputOf(row),historyOutputLabel(outputOf(row))]));
    const protocolOptions=new Map();
    for(const row of records) {
      const identity=row.identity;
      const snapshot=snapshots.get(row);
      const group=groupNames.get(snapshot?.group_id)||snapshot?.group_name;
      const protocol=`${groupRange(row)} · ${identity.dataset} · ${identity.reference} · ${identity.mic_count} MIC`;
      protocolOptions.set(protocol,protocol);
      if(groupFilter.value&&snapshot?.group_id!==groupFilter.value)continue;
      if(stepFilter.value&&String(snapshot?.step)!==stepFilter.value)continue;
      if(outputFilter.value&&outputOf(row)!==outputFilter.value)continue;
      add(protocol,row.evaluation_id,[row.display?.name||group||entry.title||'检查点评测',
        snapshot?.step==null?'':`${snapshot.step.toLocaleString()} 步`,historyOutputLabel(outputOf(row)),
        row.invalidation?'已失效':''].filter(Boolean).join(' · '));
    }
    for(const run of runs) {
      if(stateOf(run)!==state.value)continue;
      const meta=run.metadata;
      if(meta.evaluation_protocol==='neural-training-validation-v1')continue;
      const protocol=`${meta.dataset_version} · ${meta.evaluation_protocol} · ${meta.mic_counts.join('/')} MIC`;
      protocolOptions.set(protocol,protocol);
      if(groupFilter.value||stepFilter.value||outputFilter.value)continue;
      const weight=indexedModels.find(model=>model.experiment_id===experiment&&
        model.id===meta.checkpoint?.id&&model.sha256===meta.checkpoint?.sha256);
      const name=run.display?.name||(weight?`历史评测 · ${modelLabel(weight)}`:'独立评测与诊断');
      add(protocol,meta.run_id,`${name} · ${meta.date}${run.invalidation?' · 已失效':''}`);
    }
    const prior=protocolFilter.value;
    const selectedGroup=[...groups].find(([,rows])=>rows.some(([id])=>id===preferred))?.[0];
    protocolFilter.innerHTML=options([['','全部评测协议'],...protocolOptions],prior||'');
    if(prior&&selectedGroup&&selectedGroup!==prior)protocolFilter.value=selectedGroup;
    const shown=protocolFilter.value?new Map([...groups].filter(([key])=>key===protocolFilter.value)):groups;
    const wanted=[...shown.values()].some(rows=>rows.some(([id])=>id===preferred))?preferred:undefined;
    history.innerHTML=shown.size?[...shown].map(([group,items])=>
      `<optgroup label="${esc(group)}">${options(items,wanted)}</optgroup>`).join(''):options([['','暂无记录']]);
    history.disabled=!shown.size;
    renderResult();
  }
  function render() {
    const current=snapshot();
    const running=current&&data.tasks.some(task=>task.status==='running'&&task.source_run===current.stage&&
      task.weight_sha256===current.sha256);
    form.hidden=!data.snapshots.length;
    refreshVariantPicker();
    const variant=chosenVariant();
    el('[data-eval-hint]').textContent=!data.snapshots.length?'此实验暂无可选检查点。'
      :current&&!current.exists?'本机缺少该权重，可查看历史结果。'
      :current?['输入',current.model_config?.name||'主体网络',
        variant?(variant.operation==='ablate'?null:variantName(variant,indexedModels)):
          current.training_calibration?'内置固定增益':null,'四区输出'].filter(Boolean).join(' → '):'';
    form.querySelectorAll('button').forEach(button=>{
      button.disabled=requesting||running||!current?.exists||!Object.keys(current.counts).length;
    });
    updateOperation();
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
    const gainProfile=identity.postprocess||identity.output_processing?.profile;
    const model=identity.model.name||'neural_baseline_v0';
    const comparison=stateOf(record)==='active'&&!record.invalidation?data.records.filter(row=>stateOf(row)==='active'&&!row.invalidation&&
      row.parts.identity.key===record.parts.identity.key&&row.identity.neural_version===identity.neural_version&&
      row.identity.model.name===identity.model.name&&
      data.snapshots.some(a=>a.stage===identity.stage&&data.snapshots.some(b=>b.stage===row.identity.stage&&b.series_id===a.series_id))&&
      outputOf(row)===outputOf(record)&&
      row.processing_id===record.processing_id).flatMap(row=>{
        const step=data.snapshots.find(item=>item.sha256===row.identity.weight_sha256&&item.stage===row.identity.stage)?.step;
        const source=runs.find(run=>run.metadata.run_id===row.identity.stage)?.['statistics.json'];
        const group=groupNames.get(source?.group_id)||source?.group_name||'训练系列';
        return row.summary.filter(value=>value.algorithm===model).map(value=>({...value,step,group}));
      }):[];
    const plottedMetrics=[...columns,...optional.filter(([key])=>record.metrics.includes(key))];
    if(!plottedMetrics.some(([key])=>key===historyMetric))historyMetric='si_sdri_db';
    const summaryFields=[...columns,...optional,...timingMetrics.filter(([key])=>
      record.summary.some(row=>row[key]!=null))];
    const summaries=record.summary.map(row=>({...row,...Object.fromEntries(
      summaryFields.map(([key])=>[key,row[key]!=null&&row[key+'_ok']!=null
        ? `${summaryMetric(row,key)}（${row[key+'_ok']} 有效）` : summaryMetric(row,key)]))}));
    content.innerHTML=`<p><strong>${esc(record.display?.name||'检查点评测')}</strong> · ${esc(historyOutputLabel(outputOf(record)))} · ${esc(groupRange(record))} · ${esc(identity.dataset)} · ${identity.mic_count} MIC · 修订 ${record.revision}</p>
      ${record.invalidation?note('来源训练已失效 · '+record.invalidation.reason):''}
      <details><summary>评测口径与检查点</summary><p>${esc(identity.reference)} · ${esc(record.checkpoint_id)} · SHA-256 <small>${esc(identity.weight_sha256)}</small></p>
      <p>缺失指标 ${esc([...record.missing,...(record.missing_amplitude||[])].map(key=>optional.find(item=>item[0]===key)?.[1]||key).join('、')||'无')}</p></details>
      ${gainProfile?`<details><summary>固定增益来源</summary>${profileDetail({profile:gainProfile},indexedModels)}</details>`:''}
      <div class="toolbar"><label>图表指标 <select data-history-metric>${options(plottedMetrics.map(([key,label])=>[key,label]),historyMetric)}</select></label>
      <label>逐区算法 <select data-history-algorithm>${options(Object.keys(record.parts),model)}</select></label>
      ${!readOnly&&data.snapshots.some(item=>item.stage===identity.stage&&item.sha256===identity.weight_sha256)
        ?'<button data-use-scope>将此范围用于新评测</button>':''}</div>
      <div data-core></div><div class="grid two" data-history-plots></div>
      <details><summary>四区指标明细</summary><div data-history-zone-table></div></details>
      <details><summary>算法指标明细</summary>
      ${table(summaries,[['algorithm','算法'],...summaryFields])}</details>
      ${Object.values(record.timing_status||{}).includes('legacy_unverified')?note('历史校准结果的完整算法 RTF 来源无法核实，原始计时保留在归档。'):''}
      <details><summary>逐场景指标、修订与计时</summary>
      <div class="toolbar"><label>修订 <select data-eval-revision>${options(record.revisions.map(item=>[item.revision,`${item.revision} · ${reasons[item.note]||item.note}`]),record.revision)}</select></label>
      <label>算法 <select data-eval-algorithm>${options(Object.keys(record.parts),model)}</select></label>
      <label>场景编号<input data-row-filter name="scene_filter" type="search" placeholder="输入编号后回车"></label>
      <label>座区<select data-row-filter name="zone">${options([['','全部'],'FL','FR','RL','RR'],'')}</select></label>
      <label>排序指标<select data-row-filter name="sort">${options([['','归档顺序'],...columns,...optional,...timingMetrics],'')}</select></label>
      <label>排序方向<select data-row-filter name="order"><option value="asc">升序</option><option value="desc">降序</option></select></label>
      <button type="button" data-show-leakage>空区功率从高到低</button><button type="button" data-reset-rows>重置明细筛选</button>
      <button data-eval-prev disabled>上一页</button><button data-eval-next disabled>下一页</button></div>
      <div data-eval-rows></div></details>`;
    const metric=el('[data-history-metric]'), algorithm=el('[data-history-algorithm]');
    const plot=()=>{
      coreMetrics(el('[data-core]'),record.summary.find(row=>row.algorithm===algorithm.value));
      el('[data-history-zone-table]').innerHTML=table(
        (record.zones||[]).filter(row=>row.algorithm===algorithm.value),[['zone','座区'],...zoneFields]);
      historyMetric=metric.value;
      const unit=metric.selectedOptions[0].text;
      const trend=historyMetric==='rtf'?[]:comparison.filter(row=>row.step!=null&&num(row[historyMetric])!=='—');
      el('[data-history-plots]').innerHTML=panel('chart','算法对比','',metricBars(record.summary,historyMetric,row=>labels[row.algorithm]||row.algorithm,unit))
        +panel('chart','四区表现','',zoneOverview((record.zones||[]).filter(row=>row.algorithm===algorithm.value),historyMetric)
          +metricBars((record.zones||[]).filter(row=>row.algorithm===algorithm.value),historyMetric,row=>row.zone,unit))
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
      render();
      showStep(2);
      field('start').focus();
    };
    detailRows(record);
  }
  history.onchange=renderResult;
  protocolFilter.onchange=groupFilter.onchange=stepFilter.onchange=outputFilter.onchange=()=>renderHistory('');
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
    target.innerHTML=classicalProgress+visible.map(task=>taskProgress(task,data.snapshots,open.has(task.run_id))).join('')||note('当前没有评测任务。');
    if(active.length || classicalTask?.status==='running') el('[data-eval-current]').open=true;
    classical.querySelector('button').disabled=requesting||data.tasks.some(task=>task.classical&&!task.failure&&['running','pending'].includes(task.status));
  }
  el('[data-eval-new]').ontoggle=()=>{if(data)renderProgress();};
  async function refresh(finished) {
    const next=await api('experiment-evaluations',{id:experiment});
    if(!initialized){
      await refreshProfiles();
      profiles=await api('calibrations');
      variants=await post('inference-variants',{id:experiment});
      if(profileFor())applyScope(profileFor().scope);
    }
    if(!container.isConnected)return;
    data=next;
    const picks=[...data.snapshots].sort((a,b)=>b.step-a.step);
    indexedModels=await library;
    if(!container.isConnected)return;
    const rows=picks.map(item=>{
      const model=indexedModels.find(row=>row.id===item.checkpoint&&row.run_id===item.stage&&row.experiment_id===experiment);
      return {...model,...item,experiment_number:model?.experiment_number||entry.number,
        experiment_title:model?.experiment_title||entry.title,
        group_name:groupNames.get(item.group_id)||item.group_name||model?.group_name};
    });
    const preferred=initialCheckpoint ? picks.find(item=>item.checkpoint===initialCheckpoint) :
      picks.find(item=>(!initialStage||item.stage===initialStage)&&item.role==='latest');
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
      field('variant_id').value='';
      render();
    };
    mountModelPicker(batchPicker,rows.filter(row=>row.exists&&!row.integrity_error),{key:keyOf});
    renderBatchVariants();
    renderBatch();
    if(finished?.classical&&reloadRuns){runs=await reloadRuns();state.value='active';}
    const current=snapshot();
    if(!initialized&&initialCheckpoint&&!readOnly)el('[data-eval-new]').open=true;
    const record=finished?.evaluation_id?data.records.find(row=>row.evaluation_id===finished.evaluation_id)
      :!initialized&&current?owned(current).find(row=>stateOf(row)==='active'&&row.identity.split==='val'):null;
    if(record)renderHistory(record.evaluation_id);
    else renderHistory(finished?.classical?finished.run_id:history.value||preferredRun||data.records.find(row=>stateOf(row)==='active')?.evaluation_id);
    if(!initialized&&!data.snapshots.length&&entry.number&&!novelty)mode.value='classical';
    mode.onchange();
    if(!initialized) {
      loading.hidden=true;
      for(const child of workflow.children)child.inert=false;
    }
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
      if(!initialized){loading.textContent='无法读取评测工作台 · '+error.message;return;}
      message.dataset.disconnected='true';
      message.textContent='暂时无法读取进度，正在重连。';
    } finally {schedule();}
  }
  function renderBatch() {
    sessionStorage.setItem(draftKey+'.'+kind.value,JSON.stringify([...batch]));
    const list=el('[data-batch-models]');
    el('[data-batch-count]').textContent=batch.size?`${batch.size} 个候选 · 校验时合并等价输出`:'尚未加入对照对象。';
    list.innerHTML=[...batch].map(([key,item])=>
      `<li>${esc(item.display||groupNames.get(item.group_id)||'检查点')} · ${item.step} 步 · ${esc(checkpointRole(item.role))} ·
      ${esc(item.variant_name||(item.variant_id?'已登记推理方案':'完整模型'))}
      <details><summary>检查点详情</summary>${esc(item.checkpoint)} · ${esc(item.sha256)}</details>
      <button type="button" data-remove-model="${esc(key)}">移除</button></li>`).join('');
    list.onclick=event=>{if(batch.delete(event.target.dataset.removeModel)){invalidatePreview();renderBatch();}};
    const picks=el('[data-group-picks]');
    const checked=new Set([...picks.querySelectorAll(':checked')].map(input=>input.value));
    picks.innerHTML=[...groupNames].map(([id,label])=>
      `<label><input type="checkbox" value="${esc(id)}" ${checked.has(id)?'checked':''}> ${esc(label)}</label>`).join('');
  }
  el('[data-clear-batch]').onclick=()=>{batch.clear();invalidatePreview();renderBatch();};
  const append=(item,variant=null,fixedStep=null,groupSelection=false)=>{
    invalidatePreview();
    const request={...modelRequest(item,variant),group_id:item.group_id,series_id:item.series_id,
      step:item.step,display:item.display,fixed_step:fixedStep,group_selection:groupSelection,variant_name:variant&&variantName(variant,indexedModels)};
    batch.set(JSON.stringify([request.sha256,request.variant_id]),request);
  };
  async function register(item,output_mode,calibration_id=null) {
    const model={...modelRequest(item),output_mode,calibration_id};
    const variant=await post('inference-variants',{id:model.experiment,model});
    if(!variants.some(row=>row.id===variant.id))variants.push(variant);
    return variant;
  }
  const operation=el('[data-operation]');
  const gain=el('[data-variant-gain]'), gainDetail=el('[data-gain-detail]'), registerButton=el('[data-register-variant]');
  let registering=false;
  let linkedGain=initialGain;
  const registrationSource=()=>comparisonMode()?data?.snapshots.find(item=>keyOf(item)===batchPicker.value):snapshot();
  function updateOperation() {
    const picked=registrationSource();
    const usesGain=['fixed','frozen'].includes(operation.value);
    const match=operation.value==='fixed';
    el('[data-gain-source]').hidden=!usesGain;
    const compatible=!picked||!usesGain?[]:compatibleGainProfiles(profiles,{
      sha:picked.sha256,dataset:picked.dataset,mic:picked.mic,modelName:picked.model_config?.name,splitHash:picked.split_hash,
    },{frozen:!match});
    const prior=gain.value;
    const linked=match&&compatible.some(row=>row.id===linkedGain)?linkedGain:'';
    if(linked)linkedGain=null;
    const unique=linked||(compatible.length===1&&match?compatible[0].id:'');
    gain.innerHTML=options(profileChoices(compatible,indexedModels,match?'选择匹配本检查点的增益':'选择冻结增益的来源'),
      compatible.some(row=>row.id===prior)?prior:unique);
    gain.disabled=!compatible.length;
    const selected=compatible.find(row=>row.id===gain.value);
    registerButton.disabled=registering||!picked?.exists||(usesGain&&!selected)||
      (operation.value==='raw'&&!picked?.training_calibration);
    if(selected) {
      const same=selected.profile.binding.weight_sha256===picked.sha256;
      gainDetail.innerHTML=`<p>${same?'匹配当前检查点':'统一冻结对照 · 使用另一检查点拟合的增益'}</p>${profileDetail(selected,indexedModels)}`;
    } else {
      const related=match&&picked?.group_id&&profiles.filter(({profile})=>
        gainSource(profile,indexedModels)?.group_id===picked.group_id);
      gainDetail.textContent=!picked?'请先选择来源检查点。':!usesGain?
        (operation.value==='raw'&&!picked.training_calibration?'所选检查点没有内置增益可消融。':''):
        compatible.length?'请选择增益来源。':related?.length?
          `当前检查点没有匹配的增益。已登记的同组来源：${profileChoices(related,indexedModels).slice(1).map(([,label])=>label).join('；')}`:
          '当前检查点没有可选的增益配置。';
    }
  }
  operation.onchange=()=>{gain.value='';updateOperation();};
  gain.onchange=updateOperation;
  registerButton.onclick=async()=>{
    const picked=registrationSource(), comparison=comparisonMode();
    if(!picked||registerButton.disabled)return;
    registering=true;
    updateOperation();
    try{
      const calibration=['fixed','frozen'].includes(operation.value)?gain.value:null;
      const variant=await register(picked,operation.value,calibration);
      if(comparison&&comparisonMode()&&mechanism()){
        append(picked,variant);renderBatch();renderBatchVariants();
      } else if(!comparison&&!comparisonMode()&&mechanism()&&snapshot()===picked){
        refreshVariantPicker();
        field('variant_id').value=variant.id;
        invalidatePreview();
        message.textContent='已选用登记方案，可前往预览本检查点评测。';
      }
      render();
    }catch(error){message.textContent=error.message;}
    finally{registering=false;updateOperation();}
  };
  const batchVariant=el('[data-batch-variant]');
  function renderBatchVariants() {
    const previous=batchVariant.value;
    batchVariant.innerHTML=options([['','完整模型'],...variants.filter(row=>keyOf(row.source)===batchPicker.value)
      .map(row=>[row.id,variantName(row,indexedModels)])],previous);
    updateOperation();
  }
  batchPicker.onchange=renderBatchVariants;
  el('[data-batch-add]').onclick=()=>{
    const picked=data?.snapshots.find(item=>keyOf(item)===batchPicker.value);
    if(picked){append(picked,variants.find(variant=>variant.id===batchVariant.value));renderBatch();}
  };
  function selectedGroups() {
    const picked=[...el('[data-group-picks]').querySelectorAll(':checked')].map(row=>row.value);
    if(!picked.length)throw Error('请先选择实验组。');
    const step=Number(el('[data-group-budget]').value);
    const best=el('[data-group-rule]').value==='best';
    if(!best&&(!Number.isInteger(step)||step<1))throw Error('请输入共同的检查点步数。');
    return picked.map(groupId=>{
      const group=data.snapshots.filter(row=>row.group_id===groupId&&row.exists);
      let available=group.filter(row=>best?row.role==='best':row.step===step&&row.role!=='best');
      if(new Set(available.map(row=>row.series_id)).size!==1){
        throw Error(`${groupNames.get(groupId)} 缺少指定步数的唯一训练系列，请手动明确选择检查点。`);
      }
      if(best){
        const end=Math.max(...available.map(row=>row.end_step??row.step));
        available=available.filter(row=>(row.end_step??row.step)===end);
        if(available.length!==1)throw Error(`${groupNames.get(groupId)} 有多个同预算的验证最优候选，请指定检查点。`);
      }
      const latest=available.filter(row=>row.role==='latest');
      const chosen=latest.length?latest:available;
      if(new Set(chosen.map(row=>row.sha256)).size!==1)throw Error(`${groupNames.get(groupId)} 有多个该步权重，请明确选择。`);
      return chosen[0];
    });
  }
  for(const control of [el('[data-group-budget]'),el('[data-group-rule]')])control.onchange=()=>{
    for(const [key,item] of batch)if(item.group_selection)batch.delete(key);
    renderBatch();invalidatePreview();
  };
  el('[data-batch-groups]').onclick=()=>{
    try{for(const item of selectedGroups())append(item,null,el('[data-group-rule]').value==='final'?Number(el('[data-group-budget]').value):null,true);renderBatch();}
    catch(error){message.textContent=error.message;}
  };
  async function publicBaseline() {
    const baseline=await api('experiment-evaluations',{id:baselineOwner});
    const picked=baseline.snapshots.find(row=>row.sha256===baselineSha&&row.role==='best'&&row.exists);
    if(!picked)throw Error('本机缺少已核对的 A12000 best。');
    return {...picked,experiment:baselineOwner,display:'EXP-0010 · A组 · 公共预训练基线'};
  }
  el('[data-baseline-add]').onclick=async()=>{
    try{append(await publicBaseline());renderBatch();}
    catch(error){message.textContent=error.message;}
  };
  el('[data-mechanism]').onclick=async()=>{
    try {
      const baseline=await publicBaseline();
      const profile=profiles.find(row=>row.profile.binding.weight_sha256===baselineSha);
      if(!profile)throw Error('缺少公共 A12000 的冻结增益配置。');
      if(el('[data-group-rule]').value!=='final')throw Error('完整机制对照需要统一训练预算，请选择该步最终状态。');
      const groups=selectedGroups();
      if(groups.length!==4||groups.some(item=>item.step!==1000))throw Error('请选择四个实验组的 1000 步最终状态。');
      const extra=await Promise.all(groups.map(item=>register(item,item.training_calibration?'raw':'frozen',
        item.training_calibration?null:profile.id)));
      const baselineFixed=await register(baseline,'fixed',profile.id);
      batch.clear();
      groups.forEach((item,i)=>{append(item,null,1000);append(item,extra[i],1000);});
      append(baseline);append(baseline,baselineFixed);
      renderBatch();
    }catch(error){message.textContent=error.message;}
  };
  el('[data-batch-start]').onclick=async()=>{
    if(!batch.size){message.textContent='请先加入检查点或公共基线。';showStep(3);return;}
    const items=[...batch.values()];
    if(mode.value==='stages'&&new Set(items.map(item=>item.series_id)).size!==1){
      message.textContent='阶段对照要求所有检查点来自同一训练系列。';showStep(3);return;
    }
    if(!form.reportValidity())return;
    try{await showPreview(items,false,items.find(item=>item.fixed_step)?.fixed_step||null);}catch(error){message.textContent=error.message;}
  };
  form.oninput=event=>{
    if(event.target.name==='start'||event.target.name==='limit')render();
  };
  form.onchange=event=>{
    if (!$("[data-task-cancel]",plans))plans.replaceChildren();
    const name=event.target.name;
    if(name==='metric_preset'&&field('metric_preset').value!=='custom'){
      const preset=field('metric_preset').value;
      form.querySelectorAll('[name="metric"]').forEach(input=>{
        input.checked=metricPresets[preset].includes(input.value);
      });
    }
    if(name==='metric')field('metric_preset').value='custom';
    if(['split','start','limit','metric','metric_preset'].includes(name)){
      currentProfile='';profilePicker.value='';remember();
    }
    render();renderProgress();
  };
  form.onsubmit=async event=>{
    event.preventDefault();
    if(!snapshot())return;
    try{await showPreview([modelRequest(snapshot(),chosenVariant())],event.submitter?.matches('[data-eval-repeat]')||false);}
    catch(error){message.textContent=error.message;}
  };
  async function loadCollections() {
    const target=el('[data-comparison-sets]');
    if(!target)return;
    const records=await api('evaluation-collections',{id:experiment});
    const collectionRow=row=>`<details><summary>${esc(row.name)}${row.archived?' · 已归档':''}</summary>
      <p>${row.results.length} 个输出方案 · ${row.results.filter(result=>['archived','reused'].includes(result.status)).length} 项可查阅</p>
      <details><summary>方案与修订</summary><ul>${row.results.map((result,index)=>{
        const item=row.models[index];
        return `<li>${esc(item?.model?.display||groupNames.get(item?.model?.group_id)||item?.group_name||(result.source===baselineOwner?'EXP-0010 · A组 · 公共预训练基线':'检查点'))}
          · ${item?.step??'—'} 步 · ${esc(outputLabel(result.output_mode))} · 修订 ${result.revision??'未记录'}</li>`;
      }).join('')}</ul></details>
      <button data-collection="${esc(row.id)}" data-action="rename">改名</button>
      <button data-collection="${esc(row.id)}" data-action="${row.archived?'restore':'archive'}">${row.archived?'恢复':'归档'}</button>
      <button data-collection="${esc(row.id)}" data-action="scope">仅复用范围</button>
      ${readOnly?'':`<button data-collection="${esc(row.id)}" data-action="copy">复制完整方案</button>`}
      <button data-collection="${esc(row.id)}" data-action="compare">对照指标</button><div data-collection-content></div></details>`;
    target.innerHTML=[
      ['常规科研评测',records.filter(row=>row.workflow==='regular')],
      ['机制研究与历史对照',records.filter(row=>row.workflow!=='regular')],
    ].filter(([,rows])=>rows.length).map(([label,rows])=>`<section><h3>${label}</h3>${rows.map(collectionRow).join('')}</section>`).join('')||'<p>暂无对照集合。</p>';
    target.onclick=async event=>{
      const {collection,action}=event.target.dataset;
      if(!collection)return;
      const row=records.find(item=>item.id===collection);
      if(action==='scope'||action==='copy'){
        let restored;
        if(action==='copy'){
          try{
            restored=await post('evaluation-collections',{id:experiment,collection,action});
          }catch(error){message.textContent=error.message;return;}
          if(restored.workflow!==kind.value){kind.value=restored.workflow;kind.onchange();}
        }
        invalidatePreview();currentProfile='';profilePicker.value='';applyScope(row.scope);
        if(restored){
          container.querySelectorAll('[data-variable]').forEach(input=>{
            input.checked=restored.variables?.includes(input.dataset.variable)??false;
          });
          batch.clear();
          for(const model of restored.models)batch.set(JSON.stringify([model.sha256,model.variant_id]),model);
          variants=await post('inference-variants',{id:experiment});
          mode.value='groups';mode.onchange();renderBatch();renderBatchVariants();
        }
        remember();render();el('[data-eval-new]').open=true;showStep(action==='copy'?3:2);return;
      }
      if(action==='compare'){
        const section=event.target.parentElement.querySelector('[data-collection-content]');
        try{
          const detail=await api('evaluation-collections',{id:experiment,collection});
          const headers=detail.results.map(({model,result,semantic,summary},index)=>[`v${index}`,
            `${model.model.display||groupNames.get(model.model.group_id)||model.group_name||(result.source===baselineOwner?'EXP-0010 · A组 · 公共预训练基线':'检查点')} · ${summary.mic_count} MIC · ${model.step} 步 · ${semantic==='complete'?'完整模型':semantic==='ablate'?'消融内置固定增益':outputLabel(result.output_mode)}`]);
          const fields=[...columns,...optional,...timingMetrics.filter(([key])=>
            detail.results.some(({summary})=>summary[key]!=null))];
          const fullSystem=detail.results.filter(row=>row.result.source===experiment&&row.semantic==='complete');
          const gainStudy=detail.results.filter(row=>row.result.source===experiment&&
            (['A','B'].includes(row.group)&&row.semantic==='append'&&row.result.output_mode==='frozen'||
             ['C','D'].includes(row.group)&&row.semantic==='complete'));
          const compare=detail.results.length?table(fields.map(([metric,label])=>({metric:label,
            ...Object.fromEntries(detail.results.map(({summary},i)=>[`v${i}`,
              summaryMetric(summary,metric)]))})),[['metric','指标'],...headers]):note('尚无已归档的可用评测。');
          const distributionFields=[['scenes','场景数'],['rows','共同有效区'],
            ...['p10','median','p90'].map((key,i)=>[key,['P10','差值中位数','P90'][i],value=>num(value,4)]),
            ['excluded','各方案排除区数',counts=>counts?.join(' / ')]];
          const comparisons=Object.entries(detail.comparisons||{}).map(([metric,rows])=>
            `<details><summary>${esc(metricLabels[metric]||metric)} · 相对第一个方案的配对差值</summary>${table(Object.entries(rows).map(([effect,value])=>({effect,...value})),
              [['effect','方案差'],...distributionFields])}</details>`).join('');
          const contrasts=Object.entries(detail.contrasts).map(([metric,rows])=>
            `<details><summary>${esc(metricLabels[metric]||metric)} · 统一冻结增益析因比较</summary>${table(Object.entries(rows).map(([effect,value])=>({effect,...value})),
              [['effect','配对效应'],...distributionFields])}</details>`).join('');
          const usedGains=detail.results.flatMap(({gain_profile},i)=>gain_profile?
            [`<div><strong>${esc(headers[i][1])}</strong>${profileDetail({profile:gain_profile},indexedModels)}</div>`]:[]);
          section.innerHTML=`<label>对照视图 <select data-collection-view>
            <option value="comparison">指标为行</option><option value="transpose">方案为行</option>
            <option value="zones">按区域查看</option>
            ${novelty&&fullSystem.length===4?'<option value="native">A／B／C／D 完整系统</option>':''}
            ${novelty&&gainStudy.length===4?'<option value="joint">训练内校准贡献（统一固定增益）</option>':''}</select></label><p class="muted">计时按场景四区输出汇总，同一方案的四区共用计时。</p><div class="comparison-table" data-collection-table></div>
            ${usedGains.length?`<details><summary>各方案的固定增益来源</summary>${usedGains.join('')}</details>`:''}${comparisons}${contrasts}`;
          const view=$('[data-collection-view]',section), body=$('[data-collection-table]',section);
          const renderComparison=()=>{
            const format=view.value;
            const selected=format==='native'?fullSystem:format==='joint'?gainStudy:detail.results;
            const zoneColumns=zoneFields.filter(([key])=>!fields.some(([field])=>key===field));
            const rows=selected.flatMap(row=>(format==='zones'?row.zones:[row.summary])
              .map(values=>({label:headers[detail.results.indexOf(row)][1],zone:values.zone,
                ...Object.fromEntries(zoneColumns.map(([key])=>[key,values[key]])),
                ...Object.fromEntries(fields.map(([key])=>[key,summaryMetric(values,key)]))})));
            body.innerHTML=format==='comparison'?compare:
              table(rows,[['label','方案'],...(format==='zones'?[['zone','区域']]:[]),...fields,...(format==='zones'?zoneColumns:[])]);
            const scroll=$('.table-wrap',body);
            if(scroll){
              scroll.tabIndex=0;
              scroll.setAttribute('role','region');
              scroll.setAttribute('aria-label','对照指标表');
            }
          };
          view.onchange=renderComparison;
          renderComparison();
        }catch(error){section.textContent=error.message;}
        return;
      }
      const name=action==='rename'?prompt('对照集合名称',row.name):null;
      if(action==='rename'&&!name)return;
      try{await post('evaluation-collections',{id:experiment,collection,action,name});await loadCollections();}
      catch(error){message.textContent=error.message;}
    };
  }
  loadCollections().catch(error=>{message.textContent=error.message;});
  classical.onsubmit=async event=>{
    event.preventDefault();
    if(requesting||!data)return;
    const fields=new FormData(classical);
    const request={id:experiment,dataset:fields.get('dataset'),mic:Number(fields.get('mic')),
      limit:Number(fields.get('limit')),classical:true,include_scenes:true};
    const old=el('[data-classical-preview]');
    old?.remove();
    try{
      const preview=await post('evaluation-preview',request);
      const box=document.createElement('div');
      box.dataset.classicalPreview='';
      box.innerHTML=`<h3>传统算法协议预览</h3><p>${esc(preview.controls.dataset)} · ${preview.controls.scene_ids.length} 场景 · ${esc(preview.controls.reference)} · ${esc(preview.controls.channel_ids.join(' / '))}</p>
        <details><summary>查看实际场景和数据摘要</summary><pre>${esc(JSON.stringify({protocol:preview.controls,scenes:preview.scenes},null,2))}</pre></details>
        <button type="button">确认提交传统算法评测</button>`;
      classical.after(box);
      const button=$('button',box);
      button.onclick=async()=>{
        button.disabled=true;
        requesting=true;renderProgress();
        try{
          submitted=await post('research-evaluate',{...request,preview_digest:preview.preview_digest});
          message.textContent='传统算法评测已提交。';
          await refresh();
        }catch(error){message.textContent=error.message;}
        finally{requesting=false;submitted=null;renderProgress();schedule();}
      };
    }catch(error){message.textContent=error.message;}
  };
  renderHistory(preferredRun);
  poll();
}
