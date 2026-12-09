import { $, api, esc, options, post, waitAction } from './ui.js';

export const outputModes = [
  ['deployment','模型默认部署输出'], ['raw','网络原始输出'], ['fixed','匹配的固定增益输出'],
  ['frozen','统一冻结增益输出'], ['adaptive_m0','M0 自适应增益输出'],
];

export const outputLabel = mode => outputModes.find(([key])=>key===mode)?.[1]||'历史输出方式未记录';

export function profileChoices(rows) {
  return [['','请选择已登记配置'], ...rows.map(({id,profile:p})=>[
    id, `${p.binding.dataset} · ${p.train_scene_ids.length} 个训练场景 · ${p.gains.map(g=>g.toPrecision(5)).join(' / ')}`,
  ])];
}

export function bindTrainingCalibration(root, profiles, model) {
  const choice=$('[name="training_calibration"]',root), summary=$('[data-calibration-summary]',root);
  function update() {
    const context=model();
    const eligible=profiles.filter(row=>row.profile.binding.weight_sha256===context.sha ||
      row.id===context.embedded);
    const previous=choice.value;
    choice.innerHTML=options([['','不启用训练内校准'],...profileChoices(eligible).slice(1)],previous);
    const profile=eligible.find(row=>row.id===choice.value)?.profile;
    summary.textContent=profile
      ? `FL/FR/RL/RR ${profile.gains.join(' / ')}。系数冻结，训练与验证损失使用乘增益后的输出。`
      : eligible.length?'损失使用网络原始输出。':'没有与当前预训练检查点绑定的固定增益。损失使用网络原始输出。';
  }
  return {update, apply(profile) {
    update();
    choice.value=profiles.find(row=>JSON.stringify(row.profile)===JSON.stringify(profile))?.id ||
      profiles.find(row=>profile&&row.profile.checkpoint_id===profile.checkpoint_id&&
        row.profile.gains.join()===profile.gains.join())?.id || '';
    update();
  }, value() {return profiles.find(row=>row.id===choice.value)?.profile||null;}};
}

export async function calibrationPanel(root, models, modelLabel, profileName) {
  const available=models.filter(row=>row.exists&&!row.integrity_error&&!row.invalidation);
  const listing=$('[data-calibration-list]',root);
  const form=$('form',root), message=$('[role="status"]',root);
  async function refresh() {
    const rows=await api('calibrations');
    listing.innerHTML=rows.map(({profile:p,id})=>{
      const weight=models.find(m=>m.id===p.checkpoint_id&&m.sha256===p.binding.weight_sha256)
        ||models.find(m=>m.sha256===p.binding.weight_sha256);
      const gains=p.gains.map((gain,index)=>`<div><dt>${['FL','FR','RL','RR'][index]}</dt><dd>${esc(gain.toPrecision(6))}</dd></div>`).join('');
      return `<article><strong>${esc(weight?profileName(weight):'来源检查点未出现在模型库')} · 固定分区增益</strong>
        <dl class="gain-overview">${gains}</dl>
        <p>${esc(p.binding.dataset)} · ${esc(p.train_scene_ids.at(0))} 至 ${esc(p.train_scene_ids.at(-1))} · 已登记 · ${weight?.exists?'本机权重可用':'本机权重不可用'}</p>
        <details><summary>版本、来源与绑定条件</summary><pre>${esc(JSON.stringify({id,...p},null,2))}</pre></details></article>`;
    }).join('')||'<p>尚无已登记配置。</p>';
  }
  form.elements.checkpoint.innerHTML=options([['','请选择检查点'],...available.map(m=>[m.id,modelLabel(m)])]);
  const previewHost=$('[data-calibration-preview]',root);
  let revision=0;
  form.oninput=()=>{revision++;previewHost.replaceChildren();message.textContent='';};
  form.onsubmit=async event=>{
    event.preventDefault();
    const model=available.find(m=>m.id===form.elements.checkpoint.value);
    if(!model)return;
    const button=$('button',form), current=++revision;
    const selected={checkpoint:model.id,sha256:model.sha256,
      start:Number(form.elements.start.value),count:Number(form.elements.count.value),split:'train'};
    button.disabled=true;
    previewHost.replaceChildren();
    message.textContent='正在核验训练场景及来源检查点…';
    try {
      const preview=await post('calibration-preview',selected);
      if(current!==revision||!root.isConnected)return;
      message.textContent='';
      previewHost.innerHTML=`<p>${esc(modelLabel(model))}</p>
        <p>${esc(preview.dataset)} · 训练集 · ${preview.scene_ids.length} 场景 · ${esc(preview.scene_ids.at(0))} 至 ${esc(preview.scene_ids.at(-1))}</p>
        <button class="primary" type="button">确认拟合固定分区增益（CPU）</button>`;
      const confirm=$('button',previewHost);
      confirm.onclick=async()=>{
        confirm.disabled=true;
        for(const input of form.elements)input.disabled=true;
        message.textContent='CPU 正在拟合固定增益…';
        try {
          const {task}=await post('calibration-fit',{...selected,preview_digest:preview.preview_digest});
          const result=await waitAction(task,()=>!root.isConnected,progress=>{
            if(progress.total)message.textContent=`CPU 正在拟合固定增益 · ${progress.done}/${progress.total} 场景`;
          });
          if(result){previewHost.replaceChildren();message.textContent='拟合完成，已登记冻结配置。';await refresh();}
        }catch(error){message.textContent=error.message;confirm.disabled=false;}
        finally{for(const input of form.elements)input.disabled=false;}
      };
    }catch(error){if(current===revision)message.textContent=error.message;}
    finally{button.disabled=false;}
  };
  await refresh();
}
