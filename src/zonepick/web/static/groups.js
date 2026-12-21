import { bindTrainingCalibration } from './calibration.js';
import { trainingComponents } from './training-components.js';
import { algorithms } from './research.js';
import { displayMetric } from './evaluation-metrics.js';
import { $, api, esc, naturalOrder, note, options, post, table, uri } from './ui.js';
import { mountModelPicker } from './models.js';

const budgets=[['steps','新增步数'],['epochs','Epoch 上限'],['lr_decay','学习率衰减','any'],
  ['validation_interval','验证间隔'],['time_budget','训练时间预算（秒）','any'],['workers','读取进程'],
  ['keep_recent','保留最近 N 个检查点'],['keep_every','每隔 N 步长期保留']];
const roles={baseline:'基线',control:'对照组',variant:'实验组'};
const configLabels=new Map([
  ['mic_count','麦克风数量'],['dataset','数据集'],['model_name','模型'],['seed','随机种子'],
  ['l1_weight','L1 权重'],['batch_size','批大小'],['lr','学习率'],['crop_seconds','裁剪秒数'],
  ['validation_samples','固定验证场景数'],['device','训练设备'],['amp','混合精度（AMP）'],
  ['warm_start','预训练来源'],['source_sha256','检查点 SHA-256'],['resume','续训来源'],
  ['training_calibration','训练内固定增益'],['validate_initial','训练前验证'],
  ['width','CNN 通道宽度'],['spatial_parameters','模型结构'],['loss','损失组合'],
  ['optimizer','优化器'],['optimizer_parameters','优化器参数'],['scheduler','学习率调度器'],
  ['gradient_clip','梯度裁剪'],...budgets,
]);
const canonical=(_,value)=>value&&typeof value==='object'&&!Array.isArray(value)
  ? Object.fromEntries(Object.keys(value).sort().map(key=>[key,value[key]])) : value;
const serialized=value=>JSON.stringify(value,canonical);
function configValue(key,value) {
  if(value==null)return key==='warm_start'?'随机初始化':'—';
  if(key==='model_name')return algorithms[value]||value;
  if(key==='mic_count')return `${value} MIC`;
  if(typeof value==='boolean')return value?'启用':'关闭';
  return typeof value==='object'?serialized(value):value;
}
function configComparison(left,right,labels) {
  const keys=[...new Set([...configLabels.keys(),...Object.keys(left),...Object.keys(right)])];
  const rows=keys.filter(key=>serialized(left[key])!==serialized(right[key])).map(key=>({
    label:configLabels.get(key)||key,left:configValue(key,left[key]),right:configValue(key,right[key]),
  }));
  return rows.length?`<p role="status">${rows.length} 项配置差异</p>${table(rows,[['label','参数'],['left',labels[0]],['right',labels[1]]])}`:note('配置一致');
}

function groupActions(group,id) {
  const groupId=esc(group.id);
  return `<div class="row exp-group-actions">
    ${group.archived?'':`<a data-nav href="${esc(uri('/training',{experiment:id,group:group.id}))}">配置训练</a>`}
    <a data-nav href="${esc(uri('/models',{group:group.id}))}">模型图表</a>
    <button type="button" data-group="edit" data-id="${groupId}">编辑</button>
    <button type="button" data-group="copy" data-id="${groupId}">复制配置</button>
    ${group.archived?'':`<button type="button" data-group="archive" data-id="${groupId}">归档</button>`}</div>`;
}
const groupState=group=>group.archived?'已归档':group.locked?'配置已锁定':'可编辑';
const lossSummary=config=>config.loss?config.loss.filter(term=>term.weight>0).map(term=>`${term.weight} × ${term.id}`).join(' + ')
  :config.model_name==='spatialnet_small'?`模型默认 · L1 ${config.l1_weight}`:'模型默认';
const groupFacts=[['dataset','数据集'],['model_name','模型'],['steps','新增步数'],['seed','随机种子'],['lr','学习率'],['warm_start','初始化']];
function groupResults(result,id) {
  if(!result)return '';
  const run=result.training, evaluation=result.evaluation;
  return `<div class="stack exp-group-results">
    ${run?`<a data-nav href="${esc(uri('/training',{run:run.id}))}">训练 · ${esc(({archived:'已归档',pending:'待归档',running:'运行中',queued:'排队',paused:'暂停',failed:'失败',cancelled:'已取消',publication_failed:'发布失败'})[run.status]||run.status)}</a>`:'<small>暂无本地训练记录</small>'}
    ${result.checkpoints.map(check=>`<a data-nav href="${esc(uri('/models',{run:check.stage,checkpoint:check.checkpoint}))}">${check.step} 步 · ${check.role==='latest'?'最新检查点':'验证最优'}</a>`).join('')}
    ${evaluation?`<a data-nav href="${esc(uri('/evaluations',{id,stage:evaluation.stage,checkpoint:evaluation.checkpoint}))}">正式评测 · ${evaluation.scenes} 场景 · 修订 ${evaluation.revision} · ${displayMetric('si_sdri_db',evaluation.si_sdri_db)} SI-SDRi</a>`:'<small>暂无正式评测</small>'}</div>`;
}
function groupCard(group,id,result) {
  const {config}=group;
  return `<article class="panel exp-group-card"><div class="row between"><span class="chip">${esc(roles[group.role])}</span><small>${groupState(group)}</small></div>
    <div><h3>${esc(group.name)}</h3><span class="exp-mic">${esc(config.mic_count)} <small>MIC</small></span></div>
    <dl class="exp-facts">${groupFacts.map(([key,label])=>`<div><dt>${label}</dt><dd>${esc(configValue(key,config[key]))}</dd></div>`).join('')}</dl>
    <p class="muted">${esc(lossSummary(config))} · ${config.training_calibration?'训练内固定增益':'原始输出训练'}</p>
    ${group.note?`<details><summary>研究变量与控制条件</summary><p>${esc(group.note)}</p></details>`:''}
    ${groupResults(result,id)}
    ${groupActions(group,id)}</article>`;
}

function groupTable(groups,id,results) {
  return `<div class="table-wrap" tabindex="0" role="region" aria-label="实验组表格"><table><thead><tr>
    ${['实验组','角色','状态','MIC',...groupFacts.map(([,label])=>label),'训练与评测','操作'].map(label=>`<th scope="col">${label}</th>`).join('')}</tr></thead>
    <tbody>${groups.map(group=>`<tr><th scope="row">${esc(group.name)}</th><td>${esc(roles[group.role])}</td>
      <td>${groupState(group)}</td><td>${esc(group.config.mic_count)}</td>${groupFacts.map(([key])=>`<td>${esc(configValue(key,group.config[key]))}</td>`).join('')}
      <td>${groupResults(results[group.id],id)}</td><td>${groupActions(group,id)}</td></tr>`).join('')}</tbody></table></div>`;
}

export async function experimentGroups(container, entry, initialGroups, onChange=()=>{}) {
  const id=entry.experiment_id;
  const groups=initialGroups||await api('research-groups',{id});
  if(!container.isConnected)return;
  groups.sort((a,b)=>Number(a.archived)-Number(b.archived)||Number(b.role==='baseline')-Number(a.role==='baseline')||naturalOrder(a.name,b.name));
  const choices=groups.map(group=>[group.id,group.name]);
  let results={};
  container.innerHTML=`<div class="row between exp-group-toolbar"><h2>实验组 <small>${groups.length} 组</small></h2><div class="row">
    ${groups.length?`<div class="segments" role="group" aria-label="实验组视图"><button type="button" data-group-view="cards">卡片</button>
      <button type="button" data-group-view="table">表格</button></div>`:''}
    <button type="button" data-group="create" class="primary">新建实验组</button></div></div>
    <div data-group-list></div>
    ${groups.length>1?`<details class="panel exp-config-compare" ${container.dataset.compareOpen==='true'?'open':''}><summary>比较保存的配置</summary>
      <div class="row"><label>基准组 <select data-group-base>${options(choices,container.dataset.base||groups[0].id)}</select></label>
        <label>比较组 <select data-group-peer>${options(choices,container.dataset.peer||groups[1].id)}</select></label></div>
      <div data-group-diff></div></details>`:''}
    <p role="status" data-group-status></p>`;
  const el=selector=>$(selector,container);
  function showGroups(mode) {
    container.dataset.view=mode;
    container.querySelectorAll('[data-group-view]').forEach(button=>button.setAttribute('aria-pressed',String(button.dataset.groupView===mode)));
    el('[data-group-list]').innerHTML=groups.length?mode==='table'?groupTable(groups,id,results)
      :`<div class="exp-group-cards">${groups.map(group=>groupCard(group,id,results[group.id])).join('')}</div>`:note('尚未保存实验组。可使用训练模板新建。');
  }
  showGroups(container.dataset.view||'cards');
  const list=el('[data-group-list]');
  if(groups.length)api('research-group-results',{id}).then(value=>{
    if(!list.isConnected)return;
    results=value;
    if(!list.contains(document.activeElement))showGroups(container.dataset.view||'cards');
  }).catch(error=>{
    if(list.isConnected)el('[data-group-status]').textContent=`组内训练与评测状态读取失败 · ${error.message}`;
  });
  const base=el('[data-group-base]'), peer=el('[data-group-peer]');
  if(base&&peer) {
    const update=()=>{
      container.dataset.base=base.value;
      container.dataset.peer=peer.value;
      const left=groups.find(group=>group.id===base.value), right=groups.find(group=>group.id===peer.value);
      el('[data-group-diff]').innerHTML=left.id===right.id?note('请选择两个不同实验组。')
        :configComparison(left.config,right.config,[left.name,right.name]);
    };
    base.onchange=peer.onchange=update;
    el('.exp-config-compare').ontoggle=event=>{container.dataset.compareOpen=String(event.target.open);};
    update();
  }
  const dependencies=()=>Promise.all([api('models'),api('training-settings'),api('calibrations')]);
  let openingConfig=false;
  container.onclick=async event=>{
    const view=event.target.closest('button[data-group-view]');
    if(view){showGroups(view.dataset.groupView);return;}
    const button=event.target.closest('button[data-group]');
    if(!button)return;
    const action=button.dataset.group, previous=groups.find(group=>group.id===button.dataset.id);
    if(action==='archive'){
      if(!confirm(`归档「${previous.name}」后将不能提交新训练。继续归档？`))return;
      button.disabled=true;
      try {
        const saved=await post('research-groups',{action,experiment_id:id,id:previous.id});
        const next=groups.map(group=>group.id===saved.id?saved:group);
        await experimentGroups(container,entry,next,onChange);
        onChange(next);
        el('[data-group-status]').textContent=`已归档「${saved.name}」`;
      } catch(error){el('[data-group-status]').textContent=error.message;button.disabled=false;}
      return;
    }
    if(openingConfig)return;
    openingConfig=button.disabled=true;
    el('[data-group-status]').textContent='正在读取训练模板和检查点…';
    try {
      const [library,settings,calibrations]=await dependencies();
      if(!container.isConnected||container.hidden)return;
      el('[data-group-status]').textContent='';
      configureGroup(container,entry,groups,action,previous,library,settings,calibrations,onChange);
    } catch(error){el('[data-group-status]').textContent=error.message;}
    finally{openingConfig=button.disabled=false;}
  };
}

function configureGroup(container,entry,groups,action,previous,library,settings,calibrations,onChange) {
    const id=entry.experiment_id;
    let config={...settings.presets.Pilot,...entry.plan,...previous?.config};
    const locked=action==='edit'&&previous.locked;
    const datasets=settings.datasets.map(row=>[row.id,row.id]);
    const devices=[['cpu','CPU'],...settings.gpus.filter(g=>g.authorized).map(g=>[`cuda:${g.index}`,`GPU ${g.index}`])];
    function configChoices(choices,value) {
      const available=choices.some(([key])=>key===value);
      return options(!value||available?choices:[...choices,[value,`${value} · 当前不可用`]],value);
    }
    const dialog=document.createElement('dialog');
    dialog.className='research-dialog exp-group-dialog';
    dialog.setAttribute('aria-labelledby','group-config-title');
    dialog.innerHTML=`<form><h2 id="group-config-title">${({create:'新建实验组',copy:'复制实验组配置',edit:'编辑实验组'})[action]}</h2>
      ${action==='create'?`<label>训练模板 <select name="preset">${options([['','实验计划'],...Object.keys(settings.presets)])}</select></label>`:''}
      <label>组名 <input autofocus required maxlength="80" name="name" value="${esc(action==='copy'?previous.name.slice(0,76)+'（副本）':previous?.name||'')}"></label>
      <label>角色 <select name="role">${options(Object.entries(roles),previous?.role||'variant')}</select></label>
      <label>研究变量与控制条件 <textarea name="note">${esc(previous?.note||'')}</textarea></label>
      <fieldset ${locked?'disabled':''}><legend>训练条件</legend><div class="grid train-fields group-fields">
      <label>数据集 <select name="dataset">${configChoices(datasets,config.dataset)}</select></label>
      <label>模型 <select name="model_name">${options(Object.keys(settings.models),config.model_name)}</select></label>
      <label>MIC <select name="mic_count">${options(settings.models[config.model_name]||[8],config.mic_count??8)}</select></label>
      <label>训练内固定增益 <select name="training_calibration"></select></label><div data-calibration-summary></div>
      <label>SpatialNet L1 权重 <input name="l1_weight" type="number" step="any" min="0" value="${config.l1_weight??0.1}" required></label>
      <label>批大小 <input name="batch_size" type="number" min="1" value="${config.batch_size??2}" required></label>
      <label>学习率 <input name="lr" type="number" min="0" step="any" value="${config.lr??0.001}" required></label>
      <label>裁剪秒数 <input name="crop_seconds" type="number" min="0" step="any" value="${config.crop_seconds??''}"></label>
      <label>固定验证场景数 <input name="validation_samples" type="number" min="1" value="${config.validation_samples??''}"></label>
      <label>训练设备 <select name="device">${configChoices(devices,config.device)}</select></label>
      <label><input name="amp" type="checkbox" ${config.amp?'checked':''}> AMP</label>
      <label>随机种子 <input name="seed" type="number" step="1" min="0" value="${config.seed??42}" required></label>
      <label>预训练来源 <select name="warm_start"></select></label>
      </div><details><summary>预算与检查点</summary><div class="grid train-fields">
        ${budgets.map(([key,label,step])=>`<label>${label} <input name="${key}" type="number" min="0" step="${step||1}" value="${config[key]??(['keep_recent','workers'].includes(key)?0:'')}"></label>`).join('')}
        <label><input name="validate_initial" type="checkbox" ${config.validate_initial?'checked':''}> 训练前验证</label>
      </div></details><div data-components></div></fieldset>
      ${previous&&!locked?`<details class="exp-config-compare" ${action==='copy'?'open':''}><summary>与保存配置比较</summary><div data-draft-diff></div></details>`:''}
      <div class="row"><button type="submit" class="primary">保存</button><button type="button" data-cancel>取消</button></div><p role="status" data-save-status></p></form>`;
    dialog.onclose=()=>dialog.remove();
    $('[data-cancel]',dialog).onclick=()=>dialog.close();
    const form=$('form',dialog), fields=form.elements;
    const calibration=bindTrainingCalibration(dialog,calibrations,library,()=>({
      sha:library.find(row=>row.id===fields.warm_start.value)?.sha256,
      dataset:fields.dataset.value,mic:Number(fields.mic_count.value),
      modelName:fields.model_name.value,
    }));
    fields.training_calibration.addEventListener('change',calibration.update);
    fields.warm_start.addEventListener('change',calibration.update);
    function updateSources(preferred=fields.warm_start.value) {
      const eligible=library.filter(row=>row.exists&&!row.integrity_error&&!row.invalidation&&
        row.model===fields.model_name.value&&Number(row.mic_count)===Number(fields.mic_count.value));
      // Preserve a saved historical source while its training conditions are unchanged.
      const saved=previous?.config;
      const keep=preferred&&saved?.warm_start===preferred&&saved.model_name===fields.model_name.value&&saved.mic_count===Number(fields.mic_count.value);
      mountModelPicker(fields.warm_start,eligible,{empty:'随机初始化',value:preferred});
      if(keep&&!fields.warm_start.value) {
        fields.warm_start.add(new Option(`已保存来源 · ${preferred}`,preferred));
        fields.warm_start.value=preferred;
      }
      calibration.update();
    }
    fields.dataset.addEventListener('change',calibration.update);
    fields.mic_count.addEventListener('change',()=>updateSources());
    updateSources(config.warm_start||'');
    calibration.apply(config.training_calibration);
    const components=trainingComponents($('[data-components]',dialog),settings.components,fields.model_name);
    components.apply(config);
    function updateMic(preferred=fields.mic_count.value) {
      fields.mic_count.innerHTML=options(settings.models[fields.model_name.value],preferred);
    }
    fields.model_name.onchange=()=>{updateMic();components.update();updateSources();};
    if(fields.preset)fields.preset.onchange=()=>{
      config=fields.preset.value?{...entry.plan,...settings.presets[fields.preset.value]}:{...settings.presets.Pilot,...entry.plan};
      fields.dataset.innerHTML=configChoices(datasets,config.dataset);
      fields.device.innerHTML=configChoices(devices,config.device);
      for(const key of ['model_name','l1_weight','batch_size','lr','crop_seconds','validation_samples','seed',...budgets.map(([id])=>id)]) {
        fields[key].value=config[key]??({l1_weight:0.1,lr:0.001,seed:42,keep_recent:0,workers:0}[key]??'');
      }
      fields.amp.checked=Boolean(config.amp);
      fields.validate_initial.checked=Boolean(config.validate_initial);
      updateMic(config.mic_count??8);
      updateSources(config.warm_start||'');
      calibration.apply(config.training_calibration);
      components.apply(config);
    };
    function draftConfig() {
        const warm=library.find(row=>row.id===fields.warm_start.value);
        const sameSource=Boolean(fields.warm_start.value&&fields.warm_start.value===previous?.config.warm_start&&
          fields.dataset.value===previous.config.dataset&&fields.model_name.value===previous.config.model_name&&Number(fields.mic_count.value)===previous.config.mic_count);
        return {...config,...components.payload(),training_calibration:calibration.value()??(sameSource&&fields.training_calibration.disabled?previous.config.training_calibration:null),dataset:fields.dataset.value,model_name:fields.model_name.value,mic_count:Number(fields.mic_count.value),
          seed:Number(fields.seed.value),l1_weight:Number(fields.l1_weight.value),resume:null,
          batch_size:Number(fields.batch_size.value),lr:Number(fields.lr.value),
          crop_seconds:fields.crop_seconds.value===''?null:Number(fields.crop_seconds.value),
          validation_samples:fields.validation_samples.value===''?null:Number(fields.validation_samples.value),
          device:fields.device.value,amp:fields.device.value!=='cpu'&&fields.amp.checked,
          warm_start:fields.warm_start.value||null,source_sha256:warm?.sha256??(sameSource?previous.config.source_sha256:null),validate_initial:fields.validate_initial.checked,
          ...Object.fromEntries(budgets.map(([key])=>[key,fields[key].value===''?null:Number(fields[key].value)]))};
    }
    const difference=$('[data-draft-diff]',dialog);
    if(difference){
      const compareDraft=()=>{difference.innerHTML=configComparison(previous.config,draftConfig(),[previous.name,'待保存配置']);};
      form.oninput=form.onchange=compareDraft;
      compareDraft();
    }
    form.onsubmit=async event=>{
      event.preventDefault();
      const data={action,experiment_id:id,id:previous?.id,name:fields.name.value,role:fields.role.value,note:fields.note.value};
      if(!locked)data.config=draftConfig();
      event.submitter.disabled=true;
      try {
        const saved=await post('research-groups',data);
        if(action==='copy'){container.dataset.base=previous.id;container.dataset.peer=saved.id;container.dataset.compareOpen='true';}
        dialog.close();
        const next=action==='edit'?groups.map(group=>group.id===saved.id?saved:group):[...groups,saved];
        await experimentGroups(container,entry,next,onChange);
        onChange(next);
        $('[data-group-status]',container).textContent=`已保存「${saved.name}」`;
        $('button[data-group="create"]',container)?.focus();
      } catch(error){$('[data-save-status]',dialog).textContent=error.message;event.submitter.disabled=false;}
    };
    container.append(dialog);dialog.showModal();
}
