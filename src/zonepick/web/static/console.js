import { monitorPower, summaryMetric, displayMetric } from './evaluation-metrics.js';
import { bindTrainingCalibration } from './calibration.js';
import { trainingComponents } from './training-components.js';
import { mountModelPicker } from './models.js';
import { compareExperiments, experimentLabel, groupedOptions, naturalOrder, waitAction,$, api, chart, esc, note, num, options, panel, table, units, uri} from './ui.js';

const post = (route, data) => api(route, null, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(data)});
const numeric = [
  ['batch_size','批大小'], ['steps','新增步数上限'], ['epochs','累计 Epoch 上限（可选）'],
  ['l1_weight','SpatialNet L1 权重','any'], ['lr','学习率','any'], ['lr_decay','学习率衰减系数','any'], ['crop_seconds','片段秒数','any'],
  ['workers','读取进程'], ['seed','随机种子'], ['validation_interval','验证间隔（步）'],
  ['validation_samples','固定验证场景数'], ['time_budget','训练时间预算（秒）','any'],
  ['keep_recent','保留最近 N 个检查点'], ['keep_every','每隔 N 步长期保留']
];
const booleans = [['amp','AMP（SpatialNet 优先 BF16）'], ['validate_initial','训练前验证']];
const common = new Set(['batch_size','steps','epochs','lr','seed','time_budget']);
const numericFields = advanced => numeric.filter(([key])=>common.has(key)!==advanced).map(([key,label,step])=>
  `<label>${label} <input type="number" name="${key}" step="${step||1}"></label>`).join('');
const defaults = {batch_size:2, steps:12, lr:0.001, workers:0, seed:42, l1_weight:0.1, keep_recent:0, device:'cpu'};
const labels = {queued:'等待资源', paused:'已暂停排队', cancelled:'已取消', running:'运行中', pending:'待归档', publication_failed:'训练完成，发布失败', archived:'已归档', discarded:'已丢弃', failed:'失败', historical:'历史'};
const attachments = {best:'最佳权重',latest:'最新检查点',figures:'科研图表',audio:'代表性四区试听',log:'完整日志',full_metrics:'完整逐场景评测'};

function progress(job) {
  const p = job.progress || {}, r = job.result || {};
  const end=p.target_step??(job.planned_steps!=null?(job.initial_step||0)+job.planned_steps:'—');
  const readout=items=>`<dl class="training-readout">${items.map(([metric,value])=>
    `<div><dt>${esc(metric)}</dt><dd>${esc(value)}</dd></div>`).join('')}</dl>`;
  const primary=[
    ['累计步数',`${p.step??r.end_step??'—'} / ${end}`], ['训练损失',p.loss], ['验证损失',p.validation_loss],
    ['验证 SI-SDR (dB)',num(p.val_si_sdr_db)], ['验证 SI-SDRi (dB)',num(p.val_si_sdri_db)], ['验证空区功率',monitorPower(p.val_empty_power)]
  ];
  const values = [
    ['Epoch',p.epoch], ['训练 SI-SDR (dB)',num(p.si_sdr_db)],
    ...['FL','FR','RL','RR'].map(k=>[`${k} 有符号投影系数`,num(p['val_gain_'+k],3)]),
    ['学习率',displayMetric('lr',p.lr,6)], ['梯度范数',p.gradient_norm],
    ['峰值显存',units(p.device_memory_peak_bytes)], ['已耗时 (秒)',num(p.elapsed,1)],
    ['吞吐 (step/s)',num(p.speed)], ['预计剩余 (秒)',job.status==='running'?num(p.eta):null],
    ['单步秒数',num(p.step_seconds,3)], ['设备',p.gpu_uuid || p.device], ['精度',p.precision],
    ['最佳检查点',r.best_checkpoint_id || p.best_checkpoint], ['最新检查点',r.latest_checkpoint_id || p.latest_checkpoint],
    ['实际新增步数',r.train_steps], ['停止原因',r.stop_reason]
  ];
  return readout(primary)+`<details data-job-diagnostics><summary>训练诊断与耗时</summary>
    ${readout(values.filter(([,v])=>v!=null && v!=='—'))}</details>`;
}

export async function trainingConsole(container, onSaved, owner = "", selectedRun = "", query = new URLSearchParams()) {
  container.innerHTML = '<p id="train-loading" role="status">正在读取训练配置…</p>';
  const [settings,catalog] = await Promise.all([api("training-settings"),api("research")]);
  if (!settings.datasets.length) {
    container.innerHTML = note('缺少可用的训练和验证分片。');
    return () => {};
  }
  const identityLabel = id => catalog.experiments.find(item=>item.experiment_id===id)?.number || id;
  const nameOptions = Object.keys(settings.models).map(name=>[name, name==='spatialnet_small'?'SpatialNet-small':'四区 CNN']);
  const groupId=query.get('group')||'';
  const contextHistory=Boolean(owner&&!selectedRun&&!query.has('retry'));
  container.innerHTML = panel('layers',groupId?'实验组训练':'独立训练配置','',`
    <p id="train-loading" role="status">正在读取训练配置…</p><form id="train-config" hidden>
      <div class="toolbar"><label>快速预设 <select id="train-preset">${options(Object.keys(settings.presets),'Pilot')}</select></label>
      <label>自定义预设名称 <input id="preset-name" maxlength="48"></label><button type="button" id="preset-save">保存预设</button></div>
      <fieldset class="training-origin">
        <legend>训练起点</legend>
        <div class="row">
          <label><input type="radio" name="origin" value="random"> 随机初始化</label>
          <label><input type="radio" name="origin" value="warm"> 预训练初始化</label>
          <label><input type="radio" name="origin" value="resume"> 断点续训</label>
        </div>
        <p id="origin-description" class="muted"></p>
        <label data-origin="warm">预训练检查点 <select name="warm_start"></select></label>
        <label data-origin="resume">续训检查点 <select name="resume"></select></label>
      </fieldset>
      <div class="grid train-fields">
        <label>模型 <select name="model_name">${options(nameOptions)}</select></label>
        <label>数据集 <select name="dataset">${options(settings.datasets.map(x=>[x.id,x.id]))}</select></label>
        <label>阵列 <select name="mic_count"></select></label>
        <label>所属实验 <select name="experiment_id">${options([['','快速训练'],...catalog.experiments.filter(e=>e.status!=='invalidated').sort(compareExperiments).map(e=>[e.experiment_id,experimentLabel(e)])],owner)}</select></label><label>设备 <select name="device">${settings.gpus.map(g=>`<option value="cuda:${g.index}" ${g.authorized?'':'disabled'} title="${esc(g.authorized?g.name:'未授权')}">GPU ${g.index}</option>`).join('')}${options([['cpu','CPU']],'cpu')}</select></label>
        ${numericFields(false)}
      </div>
      <p class="muted">达到新增步数、累计 Epoch 或时间预算中的任一上限即停止。</p>
      <details id="train-advanced"><summary>高级参数</summary><div class="grid train-fields">${numericFields(true)}</div>
        <div class="row">${booleans.map(([key,label])=>`<label><input type="checkbox" name="${key}"> ${label}</label>`).join('')}</div>
        <label>训练内固定增益 <select name="training_calibration"></select></label><div data-calibration-summary></div>
        <div id="training-components"></div>
      </details>
      <section class="training-preflight" aria-labelledby="train-check-heading"><h3 id="train-check-heading">启动前检查</h3>
        <p id="train-plan" role="status"></p><ul id="train-checks" hidden></ul><div id="train-related"></div></section>
      <details><summary>实际生效配置</summary><pre id="train-effective"></pre></details>
      <div class="row"><button type="button" id="copy-train">复制等效命令</button><button class="primary" id="start-train">开始训练</button></div>
      <details><summary>等效命令</summary><pre id="train-command"></pre></details>
      <p id="train-message" role="status"></p>
    </form>`)+panel('folder','本地运行','',`<div class="toolbar">${owner?`<label>运行范围 <select id="job-scope">${options([['context',groupId?'当前实验组':'当前 EXP'],['all','全部运行']],contextHistory?'context':'all')}</select></label>`:''}<label>运行 <select id="job-select"></select></label>
      <button id="job-refresh">刷新</button></div>
      <details id="gpu-queue"><summary>GPU 训练队列</summary>
        <div class="toolbar"><label>同卡并行任务数 <select id="gpu-concurrency">
          <option value="1">1 个任务</option><option value="2">2 个任务</option>
        </select></label><button id="queue-dispatch">启动队列</button></div>
        <p id="gpu-queue-status" role="status"></p><p id="gpu-queue-message" role="status"></p>
      </details><div id="job-detail"></div><div id="job-result"></div><p id="job-message" role="status"></p>
      <details id="job-logs"><summary>终端日志</summary><pre id="job-log"></pre></details>`)+
      '<dialog id="save-dialog" aria-label="保存正式实验"></dialog>';
  const retryId=query.get('retry');
  const [library, groups, failedRun] = await Promise.all([api('models'),owner?api('research-groups',{id:owner}):[],
    retryId?api('training-run',{id:retryId}).catch(()=>null):null]);
  const modelOptions = library.filter(row=>row.exists&&!row.integrity_error&&!row.invalidation);
  const experiments=new Map(catalog.experiments.map(row=>[row.experiment_id,row]));
  const groupLabels=new Map([...library.filter(row=>row.group_name).map(row=>[row.group_id,row.group_name]),
    ...groups.map(row=>[row.id,row.name])]);
  const group = groups.find(item=>item.id===groupId);
  const selectionKey=`zonepick.training.source.${owner || ''}.${groupId}`;
  const el = selector => $(selector, container);
  const form = el('#train-config');
  const field = name => form.elements.namedItem(name);
  const profiles=settings.calibrations||[];
  const calibration=bindTrainingCalibration(form,profiles,library,()=>({
    sha:field('origin').value==='warm'?modelOptions.find(row=>row.id===field('warm_start').value)?.sha256:null,
    dataset:field('dataset').value,mic:Number(field('mic_count').value),
    modelName:field('model_name').value,
    resume:field('origin').value==='resume',
    embedded:settings.resumes.find(row=>row.id===field('resume').value)?.config.training_calibration,
  }));
  const components=trainingComponents(el('#training-components'),settings.components,field('model_name'));
  const showSource=mountModelPicker(field('warm_start'),modelOptions,{empty:'选择预训练检查点'});
  const resumeRows=settings.resumes.map(item=>{
    const known=modelOptions.find(row=>row.id===item.id) || modelOptions.find(row=>
      row.id.replace(/^archived-/,'')===item.id.replace(/^archived-/,''));
    return {model:item.config.model_name,configuration:item.config,role:'latest',
      run_id:item.id.split('.')[0],sha256:'',...known,id:item.id};
  }).filter(row=>!group || row.group_id===group.id && row.experiment_id===owner);
  const showResume=mountModelPicker(field('resume'),resumeRows,{empty:'选择续训检查点'});
  const descriptions={
    random:'随机生成模型参数，建立新训练系列，累计步数从 0 开始。',
    warm:'读取所选模型的权重，建立新训练系列，累计步数从 0 开始。',
    resume:'恢复检查点的训练状态，沿用原训练系列，本次预算计为新增步数。'
  };
  function showOrigin(origin) {
    field('origin').value=origin;
    for(const wrapper of form.querySelectorAll('[data-origin]')) wrapper.hidden=wrapper.dataset.origin!==origin;
    el('#origin-description').textContent=descriptions[origin]+
      (origin==='resume'&&!resumeRows.length?' 当前没有可用的续训检查点。':'');
    el('#start-train').textContent=origin==='resume'?'继续训练':'开始训练';
  }
  if(group) {
    const banner = document.createElement('p');
    banner.className='notice';
    banner.textContent = [identityLabel(owner),group.name,`${group.config.mic_count} MIC`].filter(Boolean).join(' · ');
    form.prepend(banner);
    field('experiment_id').disabled=true;
    const controls=document.createElement('div');
    controls.className='row';
    controls.innerHTML=`<button type="button" id="group-restore">恢复实验组配置</button>
      ${group.locked?'':'<button type="button" id="group-save-config">保存到实验组</button>'}
      <button type="button" id="group-copy-config">复制为新组</button>`;
    banner.after(controls);
  } else if(owner) {
    const banner=document.createElement('p');
    banner.className='notice';
    banner.textContent=`${identityLabel(owner)} · 独立训练 · 无实验组`;
    form.prepend(banner);
  }
  let runs = [], selected = selectedRun || retryId, timer, planTimer, disposed = false, ready = false, planSerial = 0;
  const message = (selector, value) => {el(selector).textContent=value;};
  const syncMic = number => {
    field('mic_count').innerHTML=options(settings.models[field('model_name').value].map(n=>[n,`${n} MIC`]),number);
  };
  function apply(config, preserveUnavailable=Boolean(group)) {
    const value={...defaults,...config};
    field('model_name').value=value.model_name || 'neural_baseline_v0';
    function choose(name,wanted,fallback) {
      const select=field(name);
      const found=Array.from(select.options).find(option=>option.value===wanted);
      if(preserveUnavailable&&wanted&&!found)select.add(new Option(`${wanted} · 当前不可用`,wanted,false,false));
      select.value=(wanted&&preserveUnavailable)||found&&!found.disabled?wanted:fallback;
    }
    choose('dataset',value.dataset,settings.datasets[0].id);
    choose('device',value.device,'cpu');
    showResume(value.resume || '',true);
    showSource(value.resume?'':value.warm_start||'',true);
    showOrigin(value.resume?'resume':value.warm_start?'warm':'random');
    syncMic(value.mic_count || 8);
    numeric.forEach(([name])=>{field(name).value=value[name]??'';});
    booleans.forEach(([name])=>{field(name).checked=Boolean(value[name]);});
    if(field('device').value==='cpu'&&!group)field('amp').checked=false;
    components.apply(value);
    calibration.apply(value.training_calibration);
  }
  function loadResume(item) {
    const budget=Object.fromEntries(['steps','epochs','time_budget'].map(name=>[name,field(name).value]));
    apply({...item.config,resume:item.id,...budget});
  }
  function payload() {
    const result={};
    for(const name of ['model_name','dataset','device']) if(field(name).value) result[name]=field(name).value;
    const mode=field('origin').value;
    const warm=mode==='warm'?field('warm_start').value:'';
    if(mode==='resume')result.resume=field('resume').value;
    if(warm) {
      result.warm_start=warm;
      result.source_sha256=modelOptions.find(row=>row.id===warm).sha256;
    } else if(result.resume) {
      const resume=resumeRows.find(row=>row.id===result.resume);
      if(resume?.sha256)result.source_sha256=resume.sha256;
    }
    result.mic_count=Number(field('mic_count').value);
    numeric.forEach(([name])=>{if(field(name).value!=='')result[name]=Number(field(name).value);});
    booleans.forEach(([name])=>{result[name]=field(name).checked;});
    return {...result,...components.payload(),training_calibration:calibration.value()};
  }
  async function plan() {
    clearTimeout(planTimer);
    const serial=++planSerial;
    ready=false;
    el('#start-train').disabled=true;
    el('#copy-train').disabled=true;
    const checks=el('#train-checks');
    checks.hidden=true;
    el('#train-related').replaceChildren();
    try {
      message('#train-command','');
      message('#train-effective','');
      message('#train-plan','正在校验训练配置…');
      const origin=field('origin').value;
      if(origin==='resume'&&!field('resume').value)throw Error('请选择续训检查点。');
      if(origin==='warm'&&!field('warm_start').value)throw Error('请选择预训练检查点。');
      const p=await post('training-plan',{...payload(),experiment_id:field('experiment_id').value,
        ...(groupId?{group_id:groupId}:{})});
      if(disposed || serial!==planSerial)return;
      message('#train-plan',`${p.train_scenes} 个训练场景 · 数据 ${units(p.dataset_bytes)} · 每 Epoch ${p.steps_per_epoch} 步 · 最多新增 ${p.planned_steps} 步、${p.samples} 样本 · 时间预算 ${p.budget_seconds==null?'不限':p.budget_seconds+' 秒'}`);
      const endStep=(p.initial_step??0)+p.planned_steps;
      if(p.steps_per_epoch>0 && Number.isFinite(endStep))
        el('#train-plan').append(` · 按当前每轮步数估算，累计上限约 ${num(endStep/p.steps_per_epoch)} 轮`);
      if(p.config?.lr!=null)el('#train-plan').append(` · 配置学习率 ${p.config.lr}`);
      message('#train-command',p.command);
      message('#train-effective',JSON.stringify({parameters:p.parameters,architecture:p.architecture,array:p.array,...p.config},null,2));
      if(origin==='resume')el('#train-plan').append(` · 已完成 ${p.initial_step} 步 + 新增最多 ${p.planned_steps} 步 = 预计累计 ${p.initial_step+p.planned_steps} 步（时间预算可能使训练提前结束）`);
      if(p.group_name)el('#train-plan').append(` · 实验组 ${p.group_name}`);
      if(p.pretrained_source)el('#train-plan').append(` · 预训练来源 ${p.pretrained_source.step} 步 · SHA-256 ${p.pretrained_source.sha256.slice(0,12)}…`);
      const stateLabels={verified:'已核对',recorded:'已记录',warning:'注意',unknown:'待确认'};
      checks.innerHTML=(p.checks||[]).map(row=>`<li data-state="${esc(row.state)}"><strong>${stateLabels[row.state]}</strong> ${esc(row.detail)}</li>`).join('');
      checks.hidden=!checks.innerHTML;
      const previous=p.related_runs||[];
      if(previous.length)el('#train-related').innerHTML=`<strong>相同保存配置的历史运行</strong><ul>${previous.map(run=>
        `<li><a data-nav href="${esc(uri('/training',{run:run.run_id}))}">${esc(run.run_id)}</a> · ${esc(labels[run.status]||run.status)}</li>`).join('')}</ul>`;
      ready=true;
      el('#start-train').disabled=false;
      el('#copy-train').disabled=false;
    } catch(error) {
      if(serial===planSerial){message('#train-plan',`无法启动 · ${error.message}`);message('#train-effective','');}
    }
  }
  form.oninput=event=>{
    if(event.target.type!=='number')return;
    planSerial++;
    ready=false;
    el('#start-train').disabled=el('#copy-train').disabled=true;
    clearTimeout(planTimer);
    planTimer=setTimeout(plan,250);
  };
  el('#train-preset').disabled=Boolean(group);
  el('#train-preset').onchange=()=>{apply(settings.presets[el('#train-preset').value]);plan();};
  form.onchange=event=>{
    if(event.target===field('model_name'))syncMic(Number(field('mic_count').value));
    if(event.target===field('device')&&field('device').value==='cpu')field('amp').checked=false;
    if(event.target.name==='origin') {
      const origin=field('origin').value;
      if(origin==='resume'){
        showSource('',true);
        const candidates=resumeRows.filter(row=>row.role==='latest');
        // One series has a single unambiguous latest checkpoint.
        const series=new Set(candidates.map(row=>row.series_id || row.run_id));
        const latest=group&&series.size===1?[...candidates].sort((a,b)=>(b.step??0)-(a.step??0))[0]:null;
        if(latest) {
          loadResume(settings.resumes.find(item=>item.id===latest.id));
        } else showResume('',true);
      } else {
        showResume('',true);
        showSource(origin==='warm'?group?.config.warm_start||'':'',true);
      }
      showOrigin(origin);
    }
    if(event.target===field('resume')&&field('resume').value) {
      const match=settings.resumes.find(x=>x.id===field('resume').value);
      if(match)loadResume(match);
    }
    components.update();
    calibration.update();
    if(!group&&(event.target.name==='origin'||event.target===field('warm_start')||event.target===field('resume'))) {
      sessionStorage.setItem(selectionKey,JSON.stringify({warm_start:field('warm_start').value,resume:field('resume').value}));
    }
    plan();
  };
  if(group) {
    el('#group-restore').onclick=()=>{apply(group.config);plan();};
    async function saveGroup(action) {
      try {
        const config=payload();
        if(config.resume)throw new Error('请先退出续训配置，再保存实验组。');
        const saved=await post('research-groups',{id:groupId,experiment_id:owner,action,
          name:action==='copy'?`${group.name.slice(0,74)}（副本）`:group.name,role:group.role,note:group.note,config});
        if(action==='edit'){
          group.config=saved.config;
          apply(group.config);
          message('#train-message','已保存实验组配置');
          await plan();
        }else{
          const link=document.createElement('a');
          link.href=uri('/training',{experiment:owner,group:saved.id});
          link.dataset.nav='';
          link.textContent='打开已复制的实验组';
          el('#train-message').replaceChildren(link);
        }
      }catch(error){message('#train-message',error.message);}
    }
    if(!group.locked)el('#group-save-config').onclick=()=>saveGroup('edit');
    el('#group-copy-config').onclick=()=>saveGroup('copy');
  }
  el('#copy-train').onclick=async()=>{
    try {await navigator.clipboard.writeText(el('#train-command').textContent);message('#train-message','命令已复制');}
    catch {el('#train-command').parentElement.open=true;message('#train-message','可手动复制展开的命令');}
  };
  el('#preset-save').onclick=async()=>{
    try {
      const name=el('#preset-name').value.trim();
      const next=await post('training-preset',{name,config:payload()});
      settings.presets=next.presets;
      el('#train-preset').innerHTML=options(Object.keys(next.presets),name);
      message('#train-message','预设已保存在本机');
    }catch(error){message('#train-message',error.message);}
  };
  let submitting=false;
  form.onsubmit=async event=>{
    event.preventDefault();
    if(!ready||submitting)return;
    submitting=true;el('#start-train').disabled=true;
    try {
      const job=await post('training-start',{...payload(),experiment_id:field('experiment_id').value,...(groupId?{group_id:groupId}:{}),enqueue:true});
      selected=job.run_id;
      message('#train-message',`${job.status==='queued'?'已提交队列':'已启动'} ${selected}`);
      await refresh();
    }catch(error){message('#train-message',error.message);}
    finally{submitting=false;el('#start-train').disabled=!ready;}
  };
  async function saveDialog(job) {
    const dialog=el('#save-dialog');
    const baseline=await post('training-save-preview',{id:job.run_id,options:[]});
    const series=baseline.series, already=job.status==='archived';
    dialog.innerHTML=`<form id="save-form"><h2>${already?'保存可选附件':'保存正式实验'}</h2>
      ${already?'':`<label>标题 <input name="title" required maxlength="100" value="${esc(job.run_id)}"></label>
      <label>实验目的 <textarea name="purpose"></textarea></label>
      <label>算法类别 <select name="category">${options(['neural','neural/spatialnet','comparisons','benchmark','ablation','efficiency'],job.kind==='evaluate'?'comparisons':job.config.model_name==='spatialnet_small'?'neural/spatialnet':'neural')}</select></label>
      <label>备注 <textarea name="note"></textarea></label>
      <label>档案范围 <select name="visibility">${options([['research','正式科研'],['development','开发验证']],series?.visibility||'research')}</select></label>
      ${series?.parent_experiment?`<label><input type="checkbox" name="join_series" checked> 将 Stage ${series.stage} 加入 ${esc(series.id)} · ${esc(series.parent_experiment)}</label>`:''}
      ${series?.parent_run&&!series.parent_experiment?'<p>上一阶段待归档，可先保存上一阶段再追加此阶段。</p>':''}
      <p>始终保存实际指标、训练配置及代码和数据版本。</p>`}
      ${baseline.available.audio!=null?'<label>试听场景 <input name="scene" value="val-000000"></label>':''}
      <div class="grid train-fields">${Object.entries(baseline.available).filter(([key])=>!already||key!=='full_metrics').map(([key,bytes])=>`<label><input type="checkbox" name="artifact" value="${key}" ${!already&&key==='best'?'checked':''}> ${attachments[key]} · ${bytes==null?'生成后确定':units(bytes)}</label>`).join('')}</div>
      <p id="save-size"></p><p id="save-message" role="status"></p>
      <div class="row"><button type="button" id="close-save">取消</button><button class="primary" id="confirm-save">保存</button></div></form>`;
    dialog.showModal();
    const entry=$('#save-form',dialog);
    const chosen=()=>new FormData(entry).getAll('artifact');
    const update=async()=>{
      const result=await post('training-save-preview',{id:job.run_id,options:chosen()});
      $('#save-size',dialog).textContent=`当前选择 ${result.total_known_bytes.toLocaleString()} B${result.parts.figures===null?'，图表大小生成后确定':''}${result.parts.evaluation_checkpoint?'，含固定评测权重引用':''}`;
    };
    entry.onchange=()=>update().catch(error=>{$('#save-message',dialog).textContent=error.message;});
    $('#close-save',dialog).onclick=()=>dialog.close();
    entry.onsubmit=async event=>{
      event.preventDefault();
      const button=$('#confirm-save',dialog); button.disabled=true;
      try {
        const fields=Object.fromEntries(new FormData(entry));
        delete fields.artifact;
        fields.join_series=entry.elements.join_series?.checked ?? false;
        const ticket=await post(already?'training-attachments':'training-save',{id:job.run_id,...fields,options:chosen(),background:true});
        $('#save-message',dialog).textContent='正在后台准备归档和附件…';
        const saved=await waitAction(ticket.task,()=>disposed);
        if(!saved)return;
        dialog.close();
        message('#job-message',`已保存 ${identityLabel(saved.experiment_id)}`);
        await refresh();
        await onSaved?.();
      }catch(error){$('#save-message',dialog).textContent=error.message;}
      finally{button.disabled=false;}
    };
    await update();
  }
  const queueStatus=el('#gpu-queue-status');
  const concurrency=el('#gpu-concurrency');
  async function refreshQueue(signal) {
    const queue=await api('training-queue',null,{signal});
    if(disposed||signal?.aborted)return;
    concurrency.value=String(queue.concurrency);
    concurrency.options[1].disabled=!queue.dual_available;
    const active=runs.filter(job=>job.kind==='train'&&job.status==='running'&&job.physical_gpu);
    const pending=runs.filter(job=>job.status==='queued').length;
    const gpu=queue.gpus.map(g=>`GPU ${g.index} · ${g.authorized?'已授权':'未授权'} · ${g.free} MiB 可用 · ${g.utilization}%`);
    const status=[queue.armed?'调度已启动':'调度待启动', `${pending} 个等待任务`,
      `${active.length} 个项目 GPU 任务`, ...gpu,
      ...(queue.dual_available?[]:['双任务等待本机资源安全验收'])].join(' ｜ ');
    if(queueStatus.textContent!==status)queueStatus.textContent=status;
    el('#queue-dispatch').disabled=queue.armed||!pending;
  }
  const queueAction=async(action, data={})=>{
    try{
      await post('training-queue',{action,...data});
      message('#gpu-queue-message','');
      await refresh();
    }catch(error){message('#gpu-queue-message',error.message);await refreshQueue();}
  };
  concurrency.onchange=()=>queueAction('settings',{concurrency:Number(concurrency.value)});
  el('#queue-dispatch').onclick=()=>queueAction('dispatch');
  el('#gpu-queue').ontoggle=()=>{if(el('#gpu-queue').open)refreshQueue().catch(error=>message('#gpu-queue-message',error.message));};

  let detailKey,request,refreshError,lastOptions;
  async function refresh() {
    request?.abort();
    const controller=new AbortController();
    request=controller;
    const timeout=setTimeout(()=>controller.abort(new DOMException('读取运行状态超时，请重试。','TimeoutError')),8000);
    try {
      await renderRuns(controller.signal);
      controller.signal.throwIfAborted();
      if(refreshError && el('#job-message').textContent===refreshError)message('#job-message','');
      refreshError=undefined;
    } catch(error) {
      if(!controller.signal.aborted||controller.signal.reason?.name==='TimeoutError')throw error;
    } finally {
      clearTimeout(timeout);
      if(request===controller)request=undefined;
    }
  }
  async function renderRuns(signal) {
    const scope=el('#job-scope')?.value;
    const result=await api('training-runs',{view:'console',selected:selected||'',
      ...(scope==='context'?{experiment:owner,...(groupId?{group:groupId}:{})}:{})},{signal});
    if(disposed||signal.aborted)return;
    runs=Array.isArray(result)?result.filter(job=>(job.kind!=='evaluate'||!job.experiment_id)&&
      (scope!=='context'||(job.experiment_id===owner&&(!groupId||job.group_id===groupId)))):result.runs;
    if(el('#gpu-queue').open)await refreshQueue(signal);
    if(disposed||signal.aborted)return;
    const match=Array.isArray(result)?runs.find(row=>row.run_id===selected)||runs[0]:result.selected;
    const absent=selectedRun&&selected===selectedRun&&match?.run_id!==selectedRun;
    const job=absent?null:match;
    if(!absent)selected=job?.run_id;
    const select=el('#job-select');
    const ordered=[...runs].sort((a,b)=>compareExperiments(experiments.get(a.experiment_id)||{},experiments.get(b.experiment_id)||{})||
      naturalOrder(b.date||b.run_id,a.date||a.run_id));
    const markup=(absent?'<option value="" selected>对应运行不在本地，请手动选择</option>':'')+groupedOptions(ordered.map(j=>{
      const entry=experiments.get(j.experiment_id);
      const date=j.date?.slice(0,10);
      const mic=j.config?.mic_count??(j.run_id===job?.run_id?job.config?.mic_count:null);
      return [entry?experimentLabel(entry):'本地运行',j.run_id,[groupLabels.get(j.group_id),mic&&`${mic} MIC`,
        j.kind==='train'?'训练':'验证评测',j.invalidation?'已失效':labels[j.status],date,j.run_id].filter(Boolean).join(' · ')];
    }),selected);
    if(lastOptions!==markup){select.innerHTML=markup;lastOptions=markup;}
    if(!job){detailKey=undefined;el('#job-detail').innerHTML=note(absent?'未找到该本地任务，可在下方查看连续训练系列和历史归档。':scope==='context'?'当前范围暂无工作台运行。':'暂无工作台运行。');
      el('#job-result').replaceChildren();message('#job-log','');return;}
    const r=job.result || {};
    const key=`${selected}/${job.status}/${Boolean(r.run)}/${job.progress?.updated??''}/${job.waiting_reason??''}/${job.archive_failure??''}`;
    if(detailKey!==key) {
      const detail=el('#job-detail');
      const diagnosticsOpen=detail.dataset.run===selected&&el('[data-job-diagnostics]')?.open;
      if(detail.dataset.run!==selected){
        el('#job-result').replaceChildren();
        message('#job-log','');
      }
      detail.dataset.run=selected;
      detail.innerHTML=`<p>${esc(job.invalidation?'已失效':job.archive_failure?'训练完成，归档失败':labels[job.status])} · ${job.kind==='train'?'训练':'验证评测'} · ${esc(job.run_id)}</p>
        ${job.progress?.target_step>0?`<progress aria-label="训练进度" value="${job.progress.step}" max="${job.progress.target_step}"></progress>`:''}
        ${job.waiting_reason?note(job.waiting_reason):''}
        ${job.failure||job.archive_failure||job.publication_failure?note(job.publication_failure||job.archive_failure||job.failure,true):''}${job.kind==='train'?progress(job):''}
        <details><summary>实际配置和运行目录</summary><pre>${esc(JSON.stringify({directory:r.run||`runs/${job.run_id}`,...job.config},null,2))}</pre></details>
        <div class="row">
          ${job.status==='queued'?'<button id="pause-job">暂停排队</button>':''}
          ${job.status==='paused'?'<button id="resume-queue-job">恢复排队</button>':''}
          ${['queued','paused'].includes(job.status)?'<button id="cancel-job">取消排队</button>':''}
          ${job.status==='running'&&job.kind==='train'?'<button id="stop-job">安全停止</button>':''}
          ${r.latest_checkpoint_id&&!job.invalidation?`<a data-nav href="${esc(uri('/training',{resume:r.latest_checkpoint_id,experiment:job.experiment_id||'',group:job.group_id||''}))}">载入续训配置</a>`:''}
          ${job.kind==='train'&&['failed','cancelled'].includes(job.status)&&!job.invalidation?`<a data-nav href="${esc(uri('/training',{retry:job.run_id,experiment:job.experiment_id||'',group:job.group_id||''}))}">载入重试配置</a>`:''}
          ${r.latest_checkpoint_id?`<a data-nav href="${esc(uri('/models',{run:job.run_id,...(job.invalidation?{trash:1}:{})}))}">${job.invalidation?'在回收站查看':'管理模型运行'}</a>`:''}
          ${r.best_checkpoint_id&&!job.invalidation?`<a data-nav href="${esc(uri('/scene',{dataset:job.config.dataset,split:'val',scene:'val-000000',mic:job.config.mic_count,algorithm:job.config.model_name,checkpoint:r.best_checkpoint_id}))}">验证场景试听</a>${job.experiment_id?`<a data-nav href="${esc(uri('/experiments',{id:job.experiment_id,stage:job.run_id}))}">查看 / 更新实验评测</a>`:'<label>验证场景数 <input id="eval-limit" type="number" min="1" max="1000" value="12"></label><label><input type="checkbox" id="eval-perceptual"> STOI/PESQ</label><button id="eval-job">运行 CPU 评测</button>'}`:''}
          ${job.kind==='train'&&(job.status==='publication_failed'||job.archive_failure)?'<button id="republish-job">重新发布 / 恢复归档</button>':''}
          ${job.status==='pending'&&r.run?'<button id="save-job">保存正式实验</button>':''}
          ${job.status==='archived'&&job.kind==='train'?'<button id="attach-job">保存可选附件</button>':''}
          ${['pending','failed'].includes(job.status)&&!r.latest_checkpoint_id?'<button id="discard-job">丢弃运行…</button>':''}
          ${job.experiment_id?`<a data-nav href="${esc(uri('/experiments',{id:job.experiment_id}))}">${esc(identityLabel(job.experiment_id))}</a>`:''}
        </div>`;
      if(diagnosticsOpen&&el('[data-job-diagnostics]'))el('[data-job-diagnostics]').open=true;
      const act=(selector,fn)=>{
        const button=el(selector);if(!button)return;
        button.onclick=async()=>{button.disabled=true;try{await fn();}catch(error){message('#job-message',error.message);}finally{button.disabled=false;}};
      };
      act('#pause-job',()=>queueAction('pause',{id:job.run_id}));
      act('#resume-queue-job',()=>queueAction('start',{id:job.run_id}));
      act('#cancel-job',()=>queueAction('cancel',{id:job.run_id}));
      act('#stop-job',async()=>{await post('training-stop',{id:job.run_id});message('#job-message','正在等待本次更新结束并保存');});
      act('#eval-job',async()=>{
        const run=await post('training-evaluate',{id:job.run_id,limit:Number(el('#eval-limit').value),perceptual:el('#eval-perceptual').checked});
        selected=run.run_id;await refresh();
      });
      act('#republish-job',async()=>{await post('training-republish',{id:job.run_id});detailKey='';await refresh();});
      act('#save-job',()=>saveDialog(job));
      act('#attach-job',()=>saveDialog(job));
      act('#discard-job',async()=>{
        const preview=await post('training-discard',{id:job.run_id});
        if(confirm(`确认丢弃此运行的 ${preview.candidates.length} 项文件（${preview.bytes.toLocaleString()} B）？`)){
          await post('training-discard',{id:job.run_id,confirm:true});await refresh();
        }
      });
      if(job.kind==='evaluate'&&r.run&&job.status!=='discarded') {
        const evaluationId=selected;
        const rows=await api('evaluation-summary',{id:evaluationId},{signal});
        if(disposed||signal.aborted||evaluationId!==selected)return;
        const summary=rows.map(row=>({...row,rtf:summaryMetric({...row,timing_status:row.timing_status||'legacy_unverified'},'rtf',5)}));
        el('#job-result').innerHTML=table(summary,[['algorithm','算法'],['si_sdr_db','SI-SDR (dB)',num],['si_sdri_db','SI-SDRi (dB)',num],['empty_power','空区功率',monitorPower],['rtf','完整算法 RTF']]);
      } else if(job.kind==='train'&&(r.run||r.latest_checkpoint_id)&&job.status!=='discarded') {
        const runId=selected;
        const result=el('#job-result');
        result.innerHTML='<details><summary>原始逐步记录</summary><button data-prev>上一页</button> <button data-next>下一页</button><div data-history></div></details>';
        const details=result.querySelector('details');
        const target=result.querySelector('[data-history]');
        const previous=result.querySelector('[data-prev]'), next=result.querySelector('[data-next]');
        let offset=0;
        async function loadHistory(change=0) {
          const requested=offset+change;
          previous.disabled=next.disabled=true;
          try {
            const rows=await api('training-history',{id:runId,offset:requested,limit:100});
            if(rows.length||requested===0) {
              offset=requested;
              target.innerHTML=table(rows,[['step','累计步'],['split','记录'],['loss','Loss',num],['si_sdr_db','SI-SDR (dB)',num]]);
            }
            previous.disabled=offset===0;
            next.disabled=rows.length<100;
          } catch(error) {
            target.innerHTML=note(error.message,true);
          }
        }
        details.ontoggle=()=>{if(details.open&&!target.innerHTML)loadHistory();};
        previous.onclick=()=>loadHistory(-100);
        next.onclick=()=>loadHistory(100);
      } else el('#job-result').textContent='';
      detailKey=key;
    }
    if(el('#job-logs').open) {
      const logId=selected;
      const log=await api('training-log',{id:logId},{signal});
      if(!disposed&&!signal.aborted&&logId===selected)message('#job-log',log.text);
    }
  }
  const safeRefresh=()=>refresh().catch(error=>{
    refreshError=error.message;
    message('#job-message',refreshError);
  });
  if(el('#job-scope'))el('#job-scope').onchange=()=>{selected=undefined;safeRefresh();};
  el('#job-select').onchange=event=>{
    selected=event.target.value;
    detailKey=undefined;
    el('#job-detail').innerHTML=note('正在读取运行记录…');
    el('#job-result').replaceChildren();
    message('#job-log','');
    safeRefresh();
  };
  el('#job-refresh').onclick=safeRefresh;
  el('#job-logs').ontoggle=safeRefresh;
  const experiment=catalog.experiments.find(e=>e.experiment_id===owner);
  const sourceSelection=JSON.parse(sessionStorage.getItem(selectionKey)||'{}');
  const requestedResume=query.get('resume')||(!group&&!query.has('pretrained')&&sourceSelection.resume);
  const requestedWarm=query.get('pretrained')||(!requestedResume&&sourceSelection.warm_start);
  const initial = !group && modelOptions.find(row=>row.id===requestedWarm);
  const resume = resumeRows.some(row=>row.id===requestedResume) && settings.resumes.find(row=>row.id===requestedResume);
  const retry=failedRun?.kind==='train'&&!failedRun.invalidation&&['failed','cancelled'].includes(failedRun.status)&&
    (failedRun.experiment_id||'')===owner&&(failedRun.group_id||'')===groupId?failedRun:null;
  if(query.has('resume')&&!resume)message('#train-message','所选检查点没有可用的断点续训配置。');
  if(query.has('pretrained')&&!initial)message('#train-message','所选预训练检查点不可用。');
  apply({...settings.presets.Pilot,...(experiment?.plan||{}),...(group?.config||{}),
    ...(initial?{warm_start:initial.id,model_name:initial.model,dataset:initial.dataset,mic_count:initial.mic_count}:{}),
    ...(resume?{...resume.config,resume:resume.id}:{}),
    ...(retry?.config||{}),
    ...(retry||group||settings.gpus.some(g=>g.authorized)?{}:{device:'cpu',amp:false})},Boolean(retry||group));
  if(retryId)message('#train-message',retry?'已载入上次训练配置。核对预检查后可提交新的运行。':'此运行没有可载入的重试配置。');
  const linkedGain=initial&&profiles.find(row=>row.id===query.get('gain')&&row.profile.binding.weight_sha256===initial.sha256);
  if(linkedGain)calibration.apply(linkedGain.profile);
  el('#train-loading').hidden=true;
  form.hidden=false;
  await Promise.all([plan(),safeRefresh()]);
  async function poll() {
    if(disposed||!container.isConnected)return;
    if(!document.hidden&&!request)await safeRefresh();
    schedule();
  }
  function schedule() {
    if(!disposed)timer=setTimeout(poll,runs.some(job=>job.status==='running'||job.status==='queued')?2500:10000);
  }
  schedule();
  return ()=>{disposed=true;request?.abort();clearTimeout(timer);clearTimeout(planTimer);};
}

function storageSize(value) {
  if (value == null || !Number.isFinite(value)) return '—';
  const symbols = ['B', 'K', 'M', 'G', 'T'];
  let index = 0;
  while (value >= 1024 && index < symbols.length - 1) {
    value /= 1024;
    index++;
  }
  return value.toLocaleString('zh-CN', {maximumFractionDigits:2}) + ' ' + symbols[index];
}

export function storageConsole(container) {
  container.innerHTML=panel('db','存储管理','',`<div class="row">
    <button id="inventory-run">读取存储占用</button><span class="muted">按 1024 换算 · 1 G = 1024 M</span></div>
    <div id="inventory-results"></div>
    <h3>试听与评测缓存</h3>
    <p id="cache-policy">按文件最后修改时间清理到期缓存。剩余缓存超出上限时，从最旧的文件开始清理。任一条件设为 0 将清空可清理缓存。</p>
    <div class="toolbar">
      <label>保留天数<input type="number" id="cache-days" required value="7" min="0" max="365" step="1" aria-describedby="cache-policy"></label>
      <label>容量上限（G）<input type="number" id="cache-gib" required value="5" min="0" max="1000" step="any" aria-describedby="cache-policy"></label>
      <button id="cache-preview">预览缓存清理</button>
    </div>
    <p id="storage-message" role="status"></p><div id="cache-results"></div>`);
  const el=selector=>$(selector,container);
  const msg=value=>{el('#storage-message').textContent=value;};
  const bytes=storageSize;
  const fields=[el('#cache-days'),el('#cache-gib')];
  const results=el('#cache-results');
  const resetPreview=()=>{results.replaceChildren();msg('');};
  for(const field of fields) field.oninput=resetPreview;
  async function runAction(action){
    const controls=container.querySelectorAll('button,input');
    controls.forEach(control=>control.disabled=true);
    try{await action();}
    catch(error){msg(error.message);}
    finally{controls.forEach(control=>control.disabled=false);}
  }
  async function inventory(){
    const data=await api('storage');
    el('#inventory-results').innerHTML=table(Object.entries(data.areas).map(([area,bytes])=>({area,bytes})),[['area','类别'],['bytes','分配占用',bytes]])+
      `<details><summary>运行明细 · ${data.runs.length} 项</summary>`+table(data.runs,[['run_id','运行'],['state','状态',v=>labels[v]],['dataset','数据集'],['model','模型'],['date','日期'],['bytes','占用',bytes],['saved','归档']])+
      `</details><details><summary>全部可清理缓存 · ${data.cache.candidates.length} 个文件 · ${bytes(data.cache.bytes)}</summary>
      ${table(data.cache.candidates,[['name','文件'],['bytes','预计释放',bytes]])}</details>
      <details><summary>历史检查点与引用</summary>${table(data.checkpoints,[['id','检查点'],['bytes','大小',bytes],['protected','受保护',x=>x?'是':'否'],['references','引用方',x=>x.join('、')||'无'],['reclaimable_bytes','预计释放',bytes]])}
       ${data.checkpoints.filter(x=>x.eligible).map(x=>`<label><input class="check-clean" type="checkbox" value="${esc(x.id)}"> ${esc(x.id)} · ${bytes(x.bytes)}</label>`).join('')}
       <button id="checkpoint-clean">清理勾选的无引用权重…</button></details>
       <details><summary>内容相同的图表与音频（只读）</summary>${data.duplicates.map(group=>table(group,[['name','文件'],['bytes','大小',bytes],['source','来源'],['rebuildable','可从指标重绘',v=>v?'是':'—']])).join('')||'暂无'}</details>`;
    el('#checkpoint-clean').onclick=async()=>{
      const ids=new Set([...container.querySelectorAll('.check-clean:checked')].map(x=>x.value));
      const expected=data.checkpoints.filter(x=>ids.has(x.id));
      if(!expected.length||!confirm(`永久删除已选 ${expected.length} 个权重？这些权重需要重新训练才能生成。`))return;
      await runAction(async()=>{await post('storage-checkpoints',{expected});msg('已清理所选权重');await inventory();});
    };
  }
  el('#inventory-run').onclick=()=>runAction(async()=>{
    resetPreview();
    msg('正在读取存储占用…');
    await inventory();
    msg('');
  });
  el('#cache-preview').onclick=()=>{
    resetPreview();
    if(!fields.every(field=>field.reportValidity()))return;
    const settings={days:fields[0].valueAsNumber,gib:fields[1].valueAsNumber};
    return runAction(async()=>{
      msg('正在核对缓存…');
      const preview=await post('storage-cache',settings);
      const count=preview.candidates.length;
      if(!count){msg('按当前条件没有需要清理的缓存。');return;}
      const summary=`${count} 个文件，预计释放 ${bytes(preview.bytes)}`;
      msg(summary);
      results.innerHTML=`<button id="cache-clean">清理预览中的缓存…</button>
        <details><summary>查看候选文件与原因</summary></details>`;
      const details=$('details',results);
      details.ontoggle=()=>{
        if(details.open && !details.querySelector('table')){
          details.insertAdjacentHTML('beforeend',table(preview.candidates,
            [['name','缓存文件'],['reason','清理原因'],['bytes','预计释放',bytes]]));
        }
      };
      el('#cache-clean').onclick=()=>{
        if(!confirm(`确认清理试听与评测缓存？
${summary}。再次使用时需要重新计算。`))return;
        return runAction(async()=>{
          results.replaceChildren();
          msg('正在清理缓存…');
          let status;
          try{
            const outcome=await post('storage-cache',{...settings,expected:preview.digest});
            status=`已清理 ${outcome.removed} 个文件，释放 ${bytes(outcome.bytes)}。`;
          }catch(error){status=error.message;}
          el('#inventory-results').replaceChildren();
          msg(status+' 正在刷新占用…');
          try{await inventory();msg(status);}
          catch(error){msg(status+' 刷新失败，请重新读取存储占用。');}
        });
      };
    });
  };
}
