import {zoneGrid} from './zones.js';
import { $, api, compareSeries, esc, naturalOrder, options, post, uri, waitAction } from './ui.js';

export const outputModes = [
  ['deployment','模型默认部署输出'], ['raw','网络原始输出'], ['fixed','匹配的固定增益输出'],
  ['frozen','统一冻结增益输出'], ['adaptive_m0','M0 自适应增益输出'],
];

export const outputLabel = mode => outputModes.find(([key])=>key===mode)?.[1]||'历史输出方式未记录';

export function gainSource(profile, models) {
  return models.find(row=>row.id===profile.checkpoint_id&&row.sha256===profile.binding.weight_sha256) ||
    models.find(row=>row.sha256===profile.binding.weight_sha256);
}

export function gainSourceLabel(profile, models) {
  const source=gainSource(profile,models);
  const role=source&&({best:'训练内验证最优',latest:'最新训练状态',keep:'历史保留节点',snapshot:'固定科研快照'})[source.role?.split(':')[0]];
  return source ? [source.experiment_number,source.group_name||source.experiment_title,
    source.step==null?'':`${source.step.toLocaleString()} 步`,role].filter(Boolean).join(' · ') :
    `来源检查点 ${profile.checkpoint_id}`;
}

export function profileLabel({id,profile}, models) {
  const scenes=profile.train_scene_ids;
  const range=scenes.length===1?scenes[0]:`${scenes[0]} 至 ${scenes.at(-1)}`;
  return [gainSourceLabel(profile,models),profile.binding.dataset,range,
    id==='checkpoint-config'?'随检查点保存':id&&`配置 ${id.slice(0,8)}`].filter(Boolean).join(' · ');
}

export function profileDetail(row, models) {
  return `<p>${esc(profileLabel(row,models))} · 权重 ${esc(row.profile.binding.weight_sha256.slice(0,12))}</p>
    ${zoneGrid((_,index)=>esc(row.profile.gains[index].toPrecision(7)), 'gain-overview')}`;
}

const canonical = value => JSON.stringify(value,(_,item)=>item&&typeof item==='object'&&!Array.isArray(item)
  ?Object.fromEntries(Object.keys(item).sort().map(key=>[key,item[key]])):item);

export function profileChoices(rows, models, placeholder='请选择已登记配置') {
  return [['',placeholder], ...orderedProfiles(rows,models).map(row=>[row.id,profileLabel(row,models)])];
}

export function compatibleGainProfiles(rows, {sha,dataset,mic,modelName,splitHash}, {frozen=false}={}) {
  return rows.filter(({profile:{binding}})=>binding.dataset===dataset&&binding.channel_ids.length===mic&&
    binding.model.name===modelName&&(!splitHash||binding.split_hash===splitHash)&&
    (frozen||binding.weight_sha256===sha));
}

function orderedProfiles(rows,models) {
  return rows.map(row=>({row,source:gainSource(row.profile,models)||{}})).sort((a,b)=>
    compareSeries(a.source,b.source)||(b.source.step??-1)-(a.source.step??-1)||
    naturalOrder(a.row.profile.train_scene_ids[0],b.row.profile.train_scene_ids[0])||
    a.row.profile.train_scene_ids.length-b.row.profile.train_scene_ids.length).map(({row})=>row);
}

export function bindTrainingCalibration(root, profiles, models, model) {
  const choice=$('[name="training_calibration"]',root), summary=$('[data-calibration-summary]',root);
  let selected=null;
  function update(preferred=choice.value) {
    if(typeof preferred!=='string')preferred=choice.value;
    const context=model();
    const embedded=context.resume&&context.embedded;
    const inherited=embedded&&(profiles.find(row=>canonical(row.profile)===canonical(embedded))||
      {id:'checkpoint-config',profile:embedded});
    const eligible=context.resume?(inherited?[inherited]:[]):compatibleGainProfiles(profiles,context);
    choice.innerHTML=options(profileChoices(eligible,models,'不启用训练内校准'),context.resume?inherited?.id:preferred);
    choice.disabled=context.resume||!eligible.length;
    selected=eligible.find(row=>row.id===choice.value)||null;
    summary.innerHTML=selected
      ? `${profileDetail(selected,models)}<p>${context.resume?'沿用续训检查点的内置固定增益。':'训练与验证均使用乘上冻结增益后的输出。'}</p>`
      : `<p>${context.resume?'续训检查点未启用内置固定增益。':!context.sha?'选择预训练检查点后可查看匹配配置。':
        eligible.length?'请选择固定增益配置，或保留原始输出训练。':'当前预训练检查点、数据版本和麦克风布局没有匹配的固定增益。'}</p>`;
  }
  return {update, apply(profile) {
    update(profile?(profiles.find(row=>canonical(row.profile)===canonical(profile))?.id||''):'');
  }, value() {return selected?.profile||null;}};
}

export async function calibrationPanel(root, models, modelLabel, mountModelPicker) {
  const available=models.filter(row=>row.exists&&!row.integrity_error&&!row.invalidation);
  const listing=$('[data-calibration-list]',root);
  const form=$('form',root), message=$('[role="status"]',root);
  async function refresh() {
    const rows=await api('calibrations');
    listing.innerHTML=orderedProfiles(rows,models).map(({profile:p,id})=>{
      const weight=gainSource(p,models);
      const links=weight?.id===p.checkpoint_id&&weight.experiment_id&&available.includes(weight)
        ? `<div class="row">
          <a data-nav href="${esc(uri('/evaluations',{id:weight.experiment_id,checkpoint:weight.id,gain:id}))}">用该增益评测</a>
          <a data-nav href="${esc(uri('/training',{experiment:weight.experiment_id,pretrained:weight.id,gain:id}))}">用该增益配置训练</a></div>`:'';
      return `<article><strong>${esc(gainSourceLabel(p,models))} · 固定分区增益</strong>
        ${zoneGrid((_,index)=>esc(p.gains[index].toPrecision(6)), 'gain-overview')}
        <p>${esc(p.binding.dataset)} · ${esc(p.train_scene_ids.at(0))} 至 ${esc(p.train_scene_ids.at(-1))} · 配置 ${esc(id.slice(0,8))} · ${weight?.exists?'本机权重可用':'本机权重不可用'}</p>
        ${links}
        <details><summary>版本、来源与绑定条件</summary><pre>${esc(JSON.stringify({id,...p},null,2))}</pre></details></article>`;
    }).join('')||'<p>尚无已登记配置。</p>';
  }
  const {series,checkpoint}=form.elements;
  const button=$('[type="submit"]',form);
  mountModelPicker(checkpoint,available,{seriesSelect:series,scope:row=>row.id});
  function sync() {
    checkpoint.disabled=!series.value;
    button.disabled=!checkpoint.value;
  }
  sync();
  const previewHost=$('[data-calibration-preview]',root);
  let revision=0;
  function invalidate() {
    revision++;
    previewHost.replaceChildren();
    message.textContent='';
    sync();
  }
  form.onchange=invalidate;
  form.oninput=event=>{if(event.target.type==='number')invalidate();};
  form.onsubmit=async event=>{
    event.preventDefault();
    const model=available.find(m=>m.id===checkpoint.value);
    if(!model||button.disabled)return;
    const current=++revision;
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
        finally{
          for(const input of form.elements)input.disabled=false;
          sync();
        }
      };
    }catch(error){if(current===revision)message.textContent=error.message;}
    finally{if(current===revision)sync();}
  };
  await refresh();
}
