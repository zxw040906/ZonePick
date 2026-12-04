import { $, api, esc, hero, note, options, uri } from './ui.js';

export function modelLabel(model, experiment = model.experiment_number || model.experiment_id, group = model.group_name) {
  const family = model.model === 'spatialnet_small' ? 'SpatialNet-small' : 'CNN';
  return [experiment, group, family, model.l1_weight == null ? '' : `L1=${model.l1_weight}`,
    model.step == null ? '' : `${model.step} 步`,model.role].filter(Boolean).join(' · ');
}

export async function models(view) {
  const [rows, catalog] = await Promise.all([api('models'), api('research')]);
  const names = new Map(catalog.experiments.map(e=>[e.experiment_id,e.number]));
  for(const row of rows)row.evaluated=Boolean(row.evaluations?.length);
  const groupNames = new Map(rows.map(row=>[row.group_id,row.group_name]));
  const fields = [['experiment_id','实验'],['group_id','实验组'],['model','模型结构'],['dataset','数据版本'],
    ['mic_count','MIC'],['l1_weight','L1 权重'],['role','检查点类型'],['exists','文件状态']];
  fields.push(['evaluated','评测状态']);
  const saved = JSON.parse(sessionStorage.getItem('zonepick.models') || '{}');
  view.innerHTML = hero('模型库','','查找检查点并追溯训练条件。')+
    `<div class="panel toolbar">${fields.map(([key,label])=>`<label>${label}<select data-model-filter="${key}">${options(
      [['','全部'],...[...new Set(rows.map(row=>row[key]).filter(v=>v!=null))].map(v=>[v,
        key==='exists' ? (v?'本地可用':'缺失') : key==='evaluated' ? (v?'已评测':'未评测') : names.get(v)||groupNames.get(v)||v])],saved[key]||'')}</select></label>`).join('')}</div>
    <div id="model-list" class="stack"></div>`;
  function render() {
    const filters = Array.from(view.querySelectorAll('[data-model-filter]'), field=>[field.dataset.modelFilter,field.value]);
    sessionStorage.setItem('zonepick.models',JSON.stringify(Object.fromEntries(filters)));
    const matches = rows.filter(row=>filters.every(([key,value])=>!value||String(row[key])===value));
    $('#model-list',view).innerHTML = matches.sort((a,b)=>b.date.localeCompare(a.date)||(b.step||0)-(a.step||0)).map(row=>{
      const scene = uri('/scene',{dataset:row.dataset,mic:row.mic_count,algorithm:row.model,checkpoint:row.id,split:'val'});
      const train = uri('/training',{pretrained:row.id});
      const detail = uri('/experiments',{id:row.experiment_id||'',stage:row.run_id});
      return `<section class="panel model-row"><h2>${esc(modelLabel(row,names.get(row.experiment_id)))}</h2>
        <div class="row"><small>${esc(row.dataset)} · ${esc(row.mic_count)} MIC · ${esc(row.date)} · ${row.exists?'本地可用':'文件缺失'}</small>
        ${row.exists?`<a data-nav href="${esc(scene)}">试听</a><a data-nav href="${esc(train)}">预训练初始化</a>`:''}
        ${row.experiment_id?`<a data-nav href="${esc(detail)}">实验与评测</a>`:''}</div>
        <details><summary>检查点身份与配置</summary><pre>${esc(JSON.stringify(row,null,2))}</pre></details></section>`;
    }).join('') || note('没有符合筛选条件的模型');
  }
  view.querySelector('.toolbar').addEventListener('change',render);
  render();
}
