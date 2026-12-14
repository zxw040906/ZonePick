import {$,api,badge,esc,experimentLabel,note,num,options,post,table,uri} from './ui.js';
import {taskLink} from './shell.js';

export const taskKinds={train:'模型训练',evaluate:'CPU 评测','evaluation-batch':'CPU 对照评测',scene:'场景试听','scene-lab':'探索性场景 CPU 任务',
  'calibration-fit':'增益拟合',save:'实验归档',attachments:'保存附件','research-workflow':'科研流程'};
const activeStates=new Set(['running','queued','paused']);
export const activeTask=row=>activeStates.has(row.status);
const failed=row=>Boolean(row.failure||row.archive_failure||row.publication_failure||['failed','publication_failed','archive_failed'].includes(row.status));
export const taskRows=({jobs=[],actions=[]}={})=>[...jobs,...actions].map(row=>({...row,key:row.run_id||row.id}))
  .sort((a,b)=>Number(b.status==='running')-Number(a.status==='running')||(Date.parse(b.date)||0)-(Date.parse(a.date)||0));
const statuses={running:'运行中',queued:'等待资源',paused:'暂停排队',failed:'失败',archive_failed:'归档失败',
  publication_failed:'发布失败',cancelled:'已取消',discarded:'已丢弃',pending:'待归档',reused:'已复用',archived:'已归档',completed:'已完成'};
const queueActions={pause:'暂停排队',start:'恢复排队',cancel:'取消排队'};

export function taskProgress(row) {
  const p=row.progress||{};
  if(row.kind==='train'&&p.target_step>0)return `<progress aria-label="训练进度" max="${p.target_step}" value="${p.step??0}"></progress><small>${p.step??0} / ${p.target_step} 步${row.status==='running'&&Number.isFinite(p.eta)?` · 预计剩余 ${num(p.eta,0)} 秒`:''}</small>`;
  if(p.total>0)return `<progress aria-label="已完成子项" max="${p.total}" value="${p.done??0}"></progress><small>${p.done??0} / ${p.total} 个子项</small>`;
  if(Number.isFinite(p.percent))return `<progress aria-label="评测进度" max="100" value="${p.percent}"></progress><small>${p.scenes_done??0} / ${p.scenes_total??'—'} 场景</small>`;
  return '';
}

export function openTaskCenter() {
  if($('#task-center'))return;
  const dialog=document.createElement('dialog');
  dialog.id='task-center';dialog.className='research-dialog task-center';
  dialog.setAttribute('aria-labelledby','task-title');
  dialog.innerHTML=`<header class="row between"><h2 id="task-title">任务中心</h2><button type="button" data-close>关闭</button></header>
    <div class="toolbar task-filters">
      <label>查找任务 <input type="search" data-task-search placeholder="实验、组、数据集或运行 ID"></label>
      <label>状态 <select data-task-status>${options([['active','活跃与排队'],['all','全部历史'],['failed','失败'],['finished','已结束']])}</select></label>
      <label>类型 <select data-task-kind>${options([['','全部类型'],...Object.entries(taskKinds)])}</select></label>
      <button type="button" data-refresh>刷新</button></div>
    <details data-queue><summary>GPU 分配与调度</summary><div></div></details>
    <p role="status" data-task-message>正在读取任务…</p><div class="stack" data-tasks></div>
    <div class="row between" data-pages></div><section data-task-logs hidden>
      <div class="row between"><h3>终端日志</h3><button type="button" data-close-logs>关闭日志</button></div><p></p><pre></pre></section>`;
  document.body.append(dialog);
  dialog.showModal();
  const el=selector=>$(selector,dialog);
  const list=el('[data-tasks]'), message=el('[data-task-message]'), logView=el('[data-task-logs]');
  const search=el('[data-task-search]'), kind=el('[data-task-kind]'), state=el('[data-task-status]');
  const owner=api('research').then(({experiments})=>new Map(experiments.map(row=>[row.experiment_id,row]))).catch(()=>new Map());
  const rows=new Map();
  let timer,page=0,logRow,serial=0,loading=false;
  el('[data-close]').onclick=()=>dialog.close();
  dialog.onclose=()=>{clearTimeout(timer);dialog.remove();};
  function matches(row,experiments) {
    const exp=experiments.get(row.experiment_id);
    const words=[row.key,row.kind,taskKinds[row.kind],row.group_name,row.scope,row.config?.dataset,
      exp&&experimentLabel(exp),statuses[row.status],row.failure].filter(Boolean).join(' ').toLowerCase();
    return (!kind.value||kind.value===row.kind)&&words.includes(search.value.trim().toLowerCase())&&
      (state.value==='all'||(state.value==='active'&&activeTask(row))||(state.value==='failed'&&failed(row))||
       (state.value==='finished'&&!activeTask(row)));
  }
  function card(row,experiments) {
    const exp=experiments.get(row.experiment_id);
    const gpu=row.physical_gpu&&`GPU ${row.physical_gpu.index}`;
    const facts=[exp&&experimentLabel(exp),row.group_name,row.scope,row.config?.dataset,
      row.config?.mic_count&&`${row.config.mic_count} MIC`,gpu].filter(Boolean);
    const retry=row.run_id&&row.kind==='train'&&!row.invalidation&&['failed','cancelled'].includes(row.status)
      &&uri('/training',{retry:row.run_id,experiment:row.experiment_id||'',group:row.group_id||''});
    const details=taskLink(row), warning=row.failure||row.publication_failure||row.archive_failure;
    const saved=row.result?.latest_checkpoint_id||row.progress?.latest_checkpoint;
    const queue=row.kind!=='train'?[]:row.status==='queued'?['pause','cancel']:row.status==='paused'?['start','cancel']:[];
    return `<article class="panel task-record" data-task-key="${esc(row.key)}">
      <div class="row between"><strong>${esc(taskKinds[row.kind]||row.kind)}</strong>${badge(row.invalidation?'invalidated':row.status)}</div>
      ${facts.length?`<p>${esc(facts.join(' · '))}</p>`:''}<small>${esc(row.key)}</small>
      ${taskProgress(row)}${row.waiting_reason?note(row.waiting_reason):''}${warning?note(warning,true):''}
      ${saved?`<small>已记录最新检查点 · ${esc(saved)}</small>`:''}
      <div class="row">${details?`<a data-nav href="${esc(details)}">查看详情</a>`:''}
        <button type="button" data-log>查看日志</button>${retry?`<a data-nav href="${esc(retry)}">载入重试配置</a>`:''}
        ${queue.map(action=>`<button type="button" data-queue-action="${action}">${queueActions[action]}</button>`).join('')}</div>
    </article>`;
  }
  async function render(force=false) {
    const experiments=await owner;
    if(!dialog.open)return;
    const matching=taskRows({jobs:[...rows.values()]}).filter(row=>matches(row,experiments));
    const count=Math.max(1,Math.ceil(matching.length/12));
    page=Math.min(count-1,page);
    const visible=matching.slice(page*12,page*12+12);
    const keepFocus=list.contains(document.activeElement);
    if(!keepFocus||force){
      const markup=visible.map(row=>card(row,experiments)).join('')||note('没有符合条件的任务。');
      if(list.innerHTML!==markup)list.innerHTML=markup;
    }
    const pagination=`<button type="button" data-prev ${page===0?'disabled':''}>上一页</button><small>${page+1} / ${count} 页 · ${matching.length} 条</small><button type="button" data-next ${page+1===count?'disabled':''}>下一页</button>`;
    const pages=el('[data-pages]');
    if(pages.innerHTML!==pagination&&!pages.contains(document.activeElement))pages.innerHTML=pagination;
  }
  async function updateLog() {
    if(!logRow)return;
    const current=logRow, output=$('pre',logView);
    try {
      const {text}=await api('task-log',{id:current.key,action:current.id?1:0,workflow:current.workflow_id?1:0});
      if(logRow!==current||!dialog.open)return;
      const pinned=output.scrollTop+output.clientHeight+16>=output.scrollHeight;
      if(output.textContent!==text)output.textContent=text||'任务尚未产生终端输出。';
      if(pinned)output.scrollTop=output.scrollHeight;
    } catch(error){if(logRow===current)output.textContent=error.message;}
  }
  async function refresh(full=false) {
    if(loading)return;
    loading=true;clearTimeout(timer);
    try {
      const payload=await api('tasks',{compact:1,...(full?{history:1}:{})});
      if(!dialog.open)return;
      if(full)rows.clear();
      for(const row of taskRows(payload))rows.set(row.key,row);
      const all=[...rows.values()];
      message.textContent=`${all.filter(row=>row.status==='running').length} 项运行中 · ${all.filter(row=>['queued','paused'].includes(row.status)).length} 项排队或暂停`;
      await render();
      await updateLog();
    } catch(error){message.textContent=error.message;}
    finally {loading=false;if(dialog.open)timer=setTimeout(()=>refresh(),3000);}
  }
  async function queueStatus() {
    if(!el('[data-queue]').open)return;
    const host=$('div',el('[data-queue]'));
    try {
      const {gpus,concurrency,armed}=await api('training-queue');
      host.innerHTML=`<p>${armed?'队列调度中':'队列待命'} · 每卡并行上限 ${concurrency}</p>`+
        table(gpus,[['index','GPU'],['name','型号'],['used','主机已用 MiB'],['free','主机剩余 MiB'],
          ['authorized','授权',value=>value?'已授权':'未授权'],['available','状态',value=>value?'空闲':'有负载']]);
    } catch(error){host.innerHTML=note(error.message,true);}
  }
  el('[data-queue]').ontoggle=queueStatus;
  el('[data-refresh]').onclick=()=>{refresh(true);queueStatus();};
  el('[data-close-logs]').onclick=()=>{logRow=null;logView.hidden=true;search.focus();};
  search.oninput=kind.onchange=state.onchange=()=>{page=0;render(true);};
  dialog.onclick=async event=>{
    const nav=event.target.closest('a[data-nav]');
    if(nav&&!event.ctrlKey&&!event.metaKey&&!event.shiftKey&&!event.altKey)dialog.close();
    const button=event.target.closest('button');
    if(!button)return;
    if(button.matches('[data-prev],[data-next]')){page+=button.matches('[data-prev]')?-1:1;button.blur();await render(true);return;}
    const row=rows.get(button.closest('[data-task-key]')?.dataset.taskKey);
    if(!row)return;
    if(button.matches('[data-log]')){
      logRow=row;
      logView.hidden=false;
      $('p',logView).textContent=row.key;
      $('pre',logView).textContent='正在读取日志…';
      el('[data-close-logs]').focus();
      await updateLog();
    }
    if(button.dataset.queueAction){
      const current=++serial;
      button.disabled=true;
      try {await post('training-queue',{id:row.run_id,action:button.dataset.queueAction});await refresh();}
      catch(error){if(current===serial)message.textContent=error.message;}
      finally{button.disabled=false;}
    }
  };
  refresh(true);
}
