import { $, api, esc, note, options, post, uri } from './ui.js';
import { modelLabel } from './models.js';

const roles={baseline:'基线',control:'对照组',variant:'实验组'};

export async function experimentGroups(container, entry) {
  const id=entry.experiment_id;
  const [groups, library, settings]=await Promise.all([api('research-groups',{id}),api('models'),api('training-settings')]);
  if(!container.isConnected)return;
  container.innerHTML=`<h2>实验组</h2>
    ${groups.length?'':note('既有实验记录归入默认组。')}
    ${groups.map(group=>`<div class="row group-row"><strong>${esc(group.name)}</strong>
      <small>${roles[group.role]} · ${esc(group.config.dataset)} · ${group.config.mic_count} MIC · L1=${group.config.l1_weight}
      ${group.archived?' · 已归档':group.locked?' · 配置已锁定':''}</small>
      ${group.archived?'':`<a data-nav href="${esc(uri('/training',{experiment:id,group:group.id}))}">配置训练</a>`}
      <button data-group="edit" data-id="${group.id}">编辑</button><button data-group="copy" data-id="${group.id}">复制</button>
      ${group.archived?'':`<button data-group="archive" data-id="${group.id}">归档</button>`}</div>`).join('')}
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
    dialog.innerHTML=`<form><label>组名 <input autofocus required maxlength="80" name="name" value="${esc(action==='copy'?previous.name+'（副本）':previous?.name||'')}"></label>
      <label>角色 <select name="role">${options(Object.entries(roles),previous?.role||'variant')}</select></label>
      <label>研究变量与控制条件 <textarea name="note">${esc(previous?.note||'')}</textarea></label>
      <fieldset ${locked?'disabled':''}><legend>训练条件</legend>
      <label>数据集 <select name="dataset">${options(settings.datasets.map(row=>row.id),config.dataset)}</select></label>
      <label>模型 <select name="model_name">${options(Object.keys(settings.models),config.model_name)}</select></label>
      <label>MIC <select name="mic_count">${options(settings.models[config.model_name]||[8],config.mic_count??8)}</select></label>
      <label>SpatialNet L1 权重 <input name="l1_weight" type="number" step="any" min="0" value="${config.l1_weight??0.1}" required></label>
      <label>批大小 <input name="batch_size" type="number" min="1" value="${config.batch_size??2}" required></label>
      <label>学习率 <input name="lr" type="number" min="0" step="any" value="${config.lr??0.001}" required></label>
      <label>裁剪秒数 <input name="crop_seconds" type="number" min="0" step="any" value="${config.crop_seconds??''}"></label>
      <label>固定验证场景数 <input name="validation_samples" type="number" min="1" value="${config.validation_samples??''}"></label>
      <label>训练设备 <select name="device">${options([['cpu','CPU'],...settings.gpus.filter(g=>g.authorized).map(g=>[`cuda:${g.index}`,`GPU ${g.index}`])],config.device)}</select></label>
      <label><input name="amp" type="checkbox" ${config.amp?'checked':''}> AMP</label>
      <label>随机种子 <input name="seed" type="number" step="1" min="0" value="${config.seed??42}" required></label>
      <label>预训练来源 <select name="warm_start">${options([['','随机初始化'],...library.filter(row=>row.exists).map(row=>[row.id,modelLabel(row)])],config.warm_start)}</select></label>
      </fieldset><div class="row"><button class="primary">保存</button><button type="button" data-cancel>取消</button></div><p role="status"></p></form>`;
    dialog.onclose=()=>dialog.remove();
    $('[data-cancel]',dialog).onclick=()=>dialog.close();
    const fields=$('form',dialog).elements;
    fields.model_name.onchange=()=>{
      fields.mic_count.innerHTML=options(settings.models[fields.model_name.value],fields.mic_count.value||8);
    };
    $('form',dialog).onsubmit=async event=>{
      event.preventDefault();
      const data={action,experiment_id:id,id:previous?.id,name:fields.name.value,role:fields.role.value,note:fields.note.value};
      if(!locked){
        const warm=library.find(row=>row.id===fields.warm_start.value);
        data.config={...config,dataset:fields.dataset.value,model_name:fields.model_name.value,mic_count:Number(fields.mic_count.value),
          seed:Number(fields.seed.value),l1_weight:Number(fields.l1_weight.value),resume:null,
          batch_size:Number(fields.batch_size.value),lr:Number(fields.lr.value),
          crop_seconds:fields.crop_seconds.value===''?null:Number(fields.crop_seconds.value),
          validation_samples:fields.validation_samples.value===''?null:Number(fields.validation_samples.value),
          device:fields.device.value,amp:fields.device.value!=='cpu'&&fields.amp.checked,
          warm_start:warm?.id??null,source_sha256:warm?.sha256??null};
      }
      event.submitter.disabled=true;
      try {await post('research-groups',data);dialog.close();await experimentGroups(container,entry);}
      catch(error){$('p',dialog).textContent=error.message;event.submitter.disabled=false;}
    };
    container.append(dialog);dialog.showModal();
  };
}
