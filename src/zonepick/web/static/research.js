import { $, esc, note, options, post, table } from './ui.js';

export const routes = {traditional:'传统信号处理',hybrid:'传统信号处理与深度学习融合',neural:'纯深度学习'};
const fields = {
  question:'研究问题', purpose:'研究目的', hypothesis:'研究假设', principle:'实验原理', design:'实验设计',
  procedure:'实验过程', analysis:'结果分析', conclusion:'实验结论', next_steps:'后续方向', note:'用户备注'
};
const status = {planned:'计划中',running:'进行中',completed:'已完成',paused:'暂停',invalidated:'失效'};
export const algorithms = {identity:'原始混合',das:'延时求和（DAS）',mvdr:'MVDR 波束形成',
  neural_baseline_v0:'CNN 基线',spatialnet_small:'SpatialNet-small',free_field:'自由场',shoebox:'鞋盒模型'};
export function markdown(text='') {
  const inline=value=>esc(value).replace(/`([^`]+)`/g,'<code>$1</code>').replace(/\*\*([^*]+)\*\*/g,'<strong>$1</strong>');
  return text.trim().split(/\n\s*\n/).filter(Boolean).map(block=>{
    const lines=block.split('\n');
    if(lines.length>2&&lines.every(line=>line.startsWith('|')&&line.endsWith('|'))
      && /^\|(?:\s*:?-+:?\s*\|)+$/.test(lines[1])) {
      const cells=line=>line.slice(1,-1).split('|').map(value=>value.trim());
      const headings=cells(lines[0]);
      return table(lines.slice(2).map(cells),headings.map((label,index)=>[index,label]));
    }
    if(lines.every(line=>/^- /.test(line)))return '<ul>'+lines.map(line=>'<li>'+inline(line.slice(2))+'</li>').join('')+'</ul>';
    return lines.map(line=>/^#{1,6} /.test(line)?'<h3>'+inline(line.replace(/^#+ /,''))+'</h3>':inline(line)).join('<br>');
  }).map(block=>block.startsWith('<h3>')||block.startsWith('<ul>')||block.startsWith('<div class="table-wrap">')?block:'<p>'+block+'</p>').join('');
}
export function description(record, keys=Object.keys(fields)) {
  return keys.filter(key=>record[key]).map(key=>`<section><h3>${fields[key]}</h3>${markdown(record[key])}</section>`).join('');
}

function dialog(view, contents) {
  const box=document.createElement('dialog');
  box.className='research-dialog';
  box.innerHTML=contents;
  const heading=$('h2',box);
  heading.id='research-dialog-title';
  box.setAttribute('aria-labelledby',heading.id);
  view.append(box);
  box.addEventListener('close',()=>box.remove(),{once:true});
  box.showModal();
  $('[data-cancel]',box).onclick=()=>box.close();
  return box;
}

export function editResearch(view, entry, tags, done) {
  const box=dialog(view,`<form><h2>${entry?'编辑实验':'新建实验'}</h2>
    <label>中文名称 <input name="title" maxlength="100" required value="${esc(entry?.title||'')}"></label>
    <div class="toolbar"><label>科研路线 <select name="route">${options([['','公共研究'],...Object.entries(routes)],entry?.route||'')}</select></label>
    <label>状态 <select name="status">${options(Object.entries(status),entry?.status||'planned')}</select></label></div>
    <fieldset><legend>标签</legend>${Object.entries(tags).map(([id,name])=>`<label><input name="tags" type="checkbox" value="${esc(id)}" ${entry?.tags?.includes(id)?'checked':''}> ${esc(name)}</label>`).join(' ')}</fieldset>
    <div class="toolbar"><label>计划数据版本 <input name="dataset" value="${esc(entry?.plan?.dataset||'')}"></label>
    <label>计划模型 <select name="model_name">${options(Object.entries(algorithms).filter(([id])=>['neural_baseline_v0','spatialnet_small'].includes(id)),entry?.plan?.model_name)}</select></label>
    <label>计划 MIC <select name="mic_count">${options([8,6,4,3,2],entry?.plan?.mic_count||8)}</select></label></div>
    <details class="exp-edit-fields" open><summary>研究设计</summary>${[...Object.entries(fields)].slice(0,6).map(([id,name])=>`<label>${name}<textarea name="${id}" rows="2" maxlength="12000">${esc(entry?.[id]||'')}</textarea></label>`).join('')}</details>
    <details class="exp-edit-fields"><summary>分析与结论</summary>${[...Object.entries(fields)].slice(6).map(([id,name])=>`<label>${name}<textarea name="${id}" rows="2" maxlength="12000">${esc(entry?.[id]||'')}</textarea></label>`).join('')}</details>
    <div class="row"><button type="submit" class="primary">保存</button><button type="button" data-cancel>取消</button></div><p role="status"></p></form>`);
  const form=$('form',box);
  form.onsubmit=async event=>{
    event.preventDefault();
    const data=new FormData(form);
    const values=Object.fromEntries(['title','route','status',...Object.keys(fields)].map(key=>[key,data.get(key)]));
    values.tags=data.getAll('tags');
    values.plan=data.get('dataset')?{dataset:data.get('dataset'),model_name:data.get('model_name'),mic_count:Number(data.get('mic_count'))}:{};
    const submit=$('button[type=submit]',form);
    submit.disabled=true;
    try {
      const saved=await post('research-edit',{action:entry?'edit':'create',id:entry?.experiment_id,revision:entry?.revision,fields:values});
      box.close();
      await done(saved.id);
    }catch(error){$('p[role=status]',box).textContent=error.message;submit.disabled=false;}
  };
}

export function manageTags(view, tags, done) {
  const rows=Object.entries(tags);
  const box=dialog(view,`<div><h2>标签管理</h2><ul>${rows.map(([id,name],i)=>`<li data-id="${esc(id)}"><input aria-label="标签名称" value="${esc(name)}"><button data-action="rename">保存名称</button><button data-action="delete">删除</button><button data-action="up" ${i===0?'disabled':''}>上移</button></li>`).join('')}</ul>
    <div class="row"><input id="new-tag" aria-label="新标签"><button data-action="add">新增</button><button data-cancel>关闭</button></div><p role="status"></p></div>`);
  box.onclick=async event=>{
    const action=event.target.dataset.action;
    if(!action)return;
    const row=event.target.closest('li'), id=row?.dataset.id;
    try {
      if(action==='up'){
        const order=rows.map(([id])=>id), index=order.indexOf(id);
        [order[index-1],order[index]]=[order[index],order[index-1]];
        await post('research-edit',{action:'tag-order',order});
      }else{
        const name=action==='add'?$('#new-tag',box).value.trim():action==='rename'?$('input',row).value.trim():'';
        if(action!=='delete'&&!name)throw Error('请输入标签名称');
        await post('research-edit',{action:'tag',id,name});
      }
      box.close();done();
    }catch(error){$('p[role=status]',box).textContent=error.message;}
  };
}

export function confirmTrash(view, entry, impact, done) {
  const box=dialog(view,`<h2>将 ${esc(entry.number)} 移至回收站</h2><p>${impact.runs.length} 个运行 · ${impact.evaluations} 项增量评测</p>
    ${table(impact.runs,[['stage','运行'],['checkpoint','最佳权重',v=>v?.id],['latest','最新权重'],['attachments','附件',v=>v.join('、')]])}
    <div class="row"><button data-trash>移至回收站</button><button data-cancel>取消</button></div><p role="status"></p>`);
  $('[data-trash]',box).onclick=async()=>{
    try {
      await post('research-edit',{action:'trash',id:entry.experiment_id,revision:entry.revision});
      box.close();done();
    }catch(error){$('p[role=status]',box).textContent=error.message;}
  };
}
