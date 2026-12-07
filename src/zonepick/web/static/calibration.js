import { $, api, esc, options, post, waitAction } from './ui.js';

export const outputModes = [
  ['deployment','模型部署输出'], ['raw','网络原始输出'], ['fixed','匹配的固定增益'],
  ['frozen','统一冻结增益对照'], ['adaptive_m0','M0 自适应'],
];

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

export async function calibrationPanel(root, models) {
  const available=models.filter(row=>row.exists&&!row.integrity_error&&!row.invalidation);
  const listing=$('[data-calibration-list]',root);
  const form=$('form',root), message=$('[role="status"]',root);
  async function refresh() {
    const rows=await api('calibrations');
    listing.innerHTML=rows.map(({profile:p,id})=>{
      const weight=models.find(m=>m.sha256===p.binding.weight_sha256);
      return `<article><strong>${esc(weight?`${weight.model} · ${weight.step??''} 步`:'检查点未在当前模型库')}</strong>
        <p>FL / FR / RL / RR · ${esc(p.gains.join(' / '))}</p>
        <p>${esc(p.binding.dataset)} · ${esc(p.train_scene_ids.at(0))} 至 ${esc(p.train_scene_ids.at(-1))} · ${weight?.exists?'本机权重可用':'本机权重不可用'}</p>
        <details><summary>版本、来源与绑定条件</summary><pre>${esc(JSON.stringify({id,...p},null,2))}</pre></details></article>`;
    }).join('')||'<p>尚无已登记配置。</p>';
  }
  form.elements.checkpoint.innerHTML=options([['','请选择检查点'],...available.map(m=>[m.id,`${m.model} · ${m.step??''} 步 · ${m.role}`])]);
  form.onsubmit=async event=>{
    event.preventDefault();
    const model=available.find(m=>m.id===form.elements.checkpoint.value);
    if(!model)return;
    const button=$('button',form);
    button.disabled=true;message.textContent='CPU 正在生成训练校准预测…';
    try {
      const {task}=await post('calibration-fit',{checkpoint:model.id,sha256:model.sha256,
        start:Number(form.elements.start.value),count:Number(form.elements.count.value),split:'train'});
      const result=await waitAction(task,()=>!root.isConnected);
      if(result){message.textContent='拟合完成，已登记冻结配置。';await refresh();}
    }catch(error){message.textContent=error.message;}
    finally{button.disabled=false;}
  };
  await refresh();
}
