import { bindTrainingCalibration } from './calibration.js';
import { trainingComponents } from './training-components.js';
import { $, api, esc, naturalOrder, note, options, post, uri } from './ui.js';
import { mountModelPicker } from './models.js';

const budgets=[['steps','新增步数'],['epochs','Epoch 上限'],['lr_decay','学习率衰减','any'],
  ['validation_interval','验证间隔'],['time_budget','训练时间预算（秒）','any'],['workers','读取进程'],
  ['keep_recent','保留最近 N 个检查点'],['keep_every','每隔 N 步长期保留']];
const roles={baseline:'基线',control:'对照组',variant:'实验组'};

export async function experimentGroups(container, entry) {
  const id=entry.experiment_id;
  const [groups, library, settings, calibrations]=await Promise.all([api('research-groups',{id}),api('models'),api('training-settings'),api('calibrations')]);
  if(!container.isConnected)return;
  groups.sort((a,b)=>Number(a.archived)-Number(b.archived)||naturalOrder(a.name,b.name));
  container.innerHTML=`<h2>实验组</h2>
    ${groups.length?'':note('既有实验记录归入默认组。')}
    ${groups.map(group=>`<article class="group-row"><div class="group-identity"><h3>${esc(group.name)}</h3>
      <small>${roles[group.role]} · ${esc(group.config.dataset)} · ${group.config.mic_count} MIC · ${group.config.loss?esc(group.config.loss.filter(term=>term.weight>0).map(term=>`${term.weight} × ${term.id}`).join(' + ')):`L1=${group.config.l1_weight}`}
      ${group.config.training_calibration?' · 训练内固定增益':' · 原始输出训练'}${group.archived?' · 已归档':group.locked?' · 配置已锁定':''}</small></div><div class="row group-actions">
      ${group.archived?'':`<a data-nav href="${esc(uri('/training',{experiment:id,group:group.id}))}">配置训练</a>`}
      <a data-nav href="${esc(uri('/models',{group:group.id}))}">模型图表</a>
      <button data-group="edit" data-id="${group.id}">编辑</button><button data-group="copy" data-id="${group.id}">复制</button>
      ${group.archived?'':`<button data-group="archive" data-id="${group.id}">归档</button>`}</div></article>`).join('')}
    <button data-group="create" class="primary">新建实验组</button><p role="status" data-group-status></p>`;
  container.onclick=event=>{
    const button=event.target.closest('button[data-group]');
    if(!button)return;
    const action=button.dataset.group, previous=groups.find(group=>group.id===button.dataset.id);
    if(action==='archive'){
      if(!confirm(`归档「${previous.name}」后将不能提交新训练。继续归档？`))return;
      button.disabled=true;
      post('research-groups',{action,experiment_id:id,id:previous.id}).then(()=>experimentGroups(container,entry))
        .catch(error=>{$('[data-group-status]',container).textContent=error.message;button.disabled=false;});
      return;
    }
    const config={...settings.presets.Pilot,...entry.plan,...previous?.config};
    const locked=action==='edit'&&previous.locked;
    const dialog=document.createElement('dialog');
    dialog.className='research-dialog';
    dialog.setAttribute('aria-label','实验组配置');
    dialog.innerHTML=`<form><h2>实验组配置</h2><label>组名 <input autofocus required maxlength="80" name="name" value="${esc(action==='copy'?previous.name+'（副本）':previous?.name||'')}"></label>
      <label>角色 <select name="role">${options(Object.entries(roles),previous?.role||'variant')}</select></label>
      <label>研究变量与控制条件 <textarea name="note">${esc(previous?.note||'')}</textarea></label>
      <fieldset ${locked?'disabled':''}><legend>训练条件</legend><div class="grid train-fields group-fields">
      <label>数据集 <select name="dataset">${options(settings.datasets.map(row=>row.id),config.dataset)}</select></label>
      <label>模型 <select name="model_name">${options(Object.keys(settings.models),config.model_name)}</select></label>
      <label>MIC <select name="mic_count">${options(settings.models[config.model_name]||[8],config.mic_count??8)}</select></label>
      <label>训练内固定增益 <select name="training_calibration"></select></label><div data-calibration-summary></div>
      <label>SpatialNet L1 权重 <input name="l1_weight" type="number" step="any" min="0" value="${config.l1_weight??0.1}" required></label>
      <label>批大小 <input name="batch_size" type="number" min="1" value="${config.batch_size??2}" required></label>
      <label>学习率 <input name="lr" type="number" min="0" step="any" value="${config.lr??0.001}" required></label>
      <label>裁剪秒数 <input name="crop_seconds" type="number" min="0" step="any" value="${config.crop_seconds??''}"></label>
      <label>固定验证场景数 <input name="validation_samples" type="number" min="1" value="${config.validation_samples??''}"></label>
      <label>训练设备 <select name="device">${options([['cpu','CPU'],...settings.gpus.filter(g=>g.authorized).map(g=>[`cuda:${g.index}`,`GPU ${g.index}`])],config.device)}</select></label>
      <label><input name="amp" type="checkbox" ${config.amp?'checked':''}> AMP</label>
      <label>随机种子 <input name="seed" type="number" step="1" min="0" value="${config.seed??42}" required></label>
      <label>预训练来源 <select name="warm_start"></select></label>
      </div><details><summary>预算与检查点</summary><div class="grid train-fields">
        ${budgets.map(([key,label,step])=>`<label>${label} <input name="${key}" type="number" min="0" step="${step||1}" value="${config[key]??(['keep_recent','workers'].includes(key)?0:'')}"></label>`).join('')}
        <label><input name="validate_initial" type="checkbox" ${config.validate_initial?'checked':''}> 训练前验证</label>
      </div></details><div data-components></div></fieldset><div class="row"><button class="primary">保存</button><button type="button" data-cancel>取消</button></div><p role="status"></p></form>`;
    dialog.onclose=()=>dialog.remove();
    $('[data-cancel]',dialog).onclick=()=>dialog.close();
    const fields=$('form',dialog).elements;
    const calibration=bindTrainingCalibration(dialog,calibrations,library,()=>({
      sha:library.find(row=>row.id===fields.warm_start.value)?.sha256,
      dataset:fields.dataset.value,mic:Number(fields.mic_count.value),
      modelName:fields.model_name.value,
    }));
    fields.training_calibration.addEventListener('change',calibration.update);
    fields.warm_start.addEventListener('change',calibration.update);
    fields.dataset.addEventListener('change',calibration.update);
    fields.mic_count.addEventListener('change',calibration.update);
    mountModelPicker(fields.warm_start,library.filter(row=>row.exists&&!row.integrity_error),
      {empty:'随机初始化',value:config.warm_start || ''});
    calibration.apply(config.training_calibration);
    const components=trainingComponents($('[data-components]',dialog),settings.components,fields.model_name);
    components.apply(config);
    fields.model_name.onchange=()=>{
      components.update();
      fields.mic_count.innerHTML=options(settings.models[fields.model_name.value],fields.mic_count.value||8);
      calibration.update();
    };
    $('form',dialog).onsubmit=async event=>{
      event.preventDefault();
      const data={action,experiment_id:id,id:previous?.id,name:fields.name.value,role:fields.role.value,note:fields.note.value};
      if(!locked){
        const warm=library.find(row=>row.id===fields.warm_start.value);
        data.config={...config,...components.payload(),training_calibration:calibration.value(),dataset:fields.dataset.value,model_name:fields.model_name.value,mic_count:Number(fields.mic_count.value),
          seed:Number(fields.seed.value),l1_weight:Number(fields.l1_weight.value),resume:null,
          batch_size:Number(fields.batch_size.value),lr:Number(fields.lr.value),
          crop_seconds:fields.crop_seconds.value===''?null:Number(fields.crop_seconds.value),
          validation_samples:fields.validation_samples.value===''?null:Number(fields.validation_samples.value),
          device:fields.device.value,amp:fields.device.value!=='cpu'&&fields.amp.checked,
          warm_start:warm?.id??null,source_sha256:warm?.sha256??null,validate_initial:fields.validate_initial.checked,
          ...Object.fromEntries(budgets.map(([key])=>[key,fields[key].value===''?null:Number(fields[key].value)]))};
      }
      event.submitter.disabled=true;
      try {await post('research-groups',data);dialog.close();await experimentGroups(container,entry);}
      catch(error){$('p',dialog).textContent=error.message;event.submitter.disabled=false;}
    };
    container.append(dialog);dialog.showModal();
  };
}
