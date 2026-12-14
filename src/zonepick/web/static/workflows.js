import {$,api,badge,esc,note,options,post,table,uri} from './ui.js';
import {displayMetric} from './evaluation-metrics.js';

const stages={train:'训练与阶段归档',checkpoint:'核对检查点',evaluation:'正式评测',analysis:'统计分析',archive:'正式保存流程报告'};
const status={draft:'待启动',running:'运行中',waiting:'等待确认',paused:'已暂停',interrupted:'后台协调中断',failed:'步骤失败',completed:'已完成'};
const commands={draft:['start','启动流程'],waiting:['approve','确认当前步骤'],running:['pause','暂停后续步骤'],
  paused:['resume','恢复流程'],interrupted:['resume','恢复协调'],failed:['retry','重试失败步骤']};
const metricLabels={si_sdri_db:'SI-SDRi',si_sdr_db:'SI-SDR',empty_power:'空区功率'};
const executionLabels={reuse:'复用修订',supplement:'补算指标',derive:'复用预测',inference:'执行推理'};

function details(flow,id) {
  const task=flow.child;
  const command=commands[flow.status];
  const completed=Object.keys(stages).indexOf(flow.stage);
  const training=flow.training.map(row=>({...row,group:flow.groups.find(group=>group.id===row.group)?.name}));
  const comparison=flow.evaluation_preview;
  const controls=comparison?.controls;
  const scenes=controls?.scene_ids;
  return `<div class="row between"><h3>${esc(flow.name)}</h3><strong>${esc(status[flow.status])}</strong></div>
    <ol class="workflow-steps">${Object.entries(stages).map(([key,label],index)=>`<li ${flow.stage===key&&flow.status!=='completed'?'aria-current="step"':''}>
      <strong>${label}</strong><small>${index<completed||flow.status==='completed'?'已完成':flow.stage===key?status[flow.status]:flow.confirm.includes(key)?'手动确认':'自动推进'}</small></li>`).join('')}</ol>
    ${command?`<div class="row"><button type="button" class="${command[0]==='pause'?'':'primary'}" data-flow-action="${command[0]}">${command[1]}</button>
      ${flow.status==='failed'&&flow.stage==='evaluation'&&!task&&!flow.evaluations.length?'<button type="button" data-flow-action="repreview">重新预览评测</button>':''}</div>`:''}
    ${flow.status==='draft'?`<p>启动将按保存条件依次训练 ${flow.groups.length} 组，并归档训练阶段供正式评测。${flow.confirm.length===4?'训练后每步均须确认。':`已授权自动推进 ${Object.entries(stages).filter(([key])=>key!=='train'&&!flow.confirm.includes(key)).map(([,label])=>label).join('、')}。`}</p>`:''}
    ${flow.status==='paused'?note('已有子任务继续运行，可从任务详情管理。'):''}${flow.error?note(flow.error,true):''}
    ${task?`<div class="row"><span>${esc(task.kind==='train'?'训练子任务':'评测子任务')} ${badge(task.status)}</span>
      <a data-nav href="${esc(task.kind==='train'?uri('/training',{run:task.id}):uri('/evaluations',{id}))}">打开任务详情</a>
      <a href="${esc(uri('/api/v2/task-log',{id:task.id}))}" target="_blank" rel="noopener">查看终端日志</a></div>${task.waiting_reason?note(task.waiting_reason):''}`:''}
    <details data-flow-detail="plan" ${flow.status==='draft'?'open':''}><summary>训练与评测计划</summary>
      <p>${flow.scope.split==='val'?'验证集':'测试集'} · 起始 ${flow.scope.start} · ${flow.scope.limit} 场景 · ${flow.role==='latest'?'最终检查点':'训练验证最优检查点'}</p>
      ${table(flow.groups.map(group=>({name:group.name,dataset:group.config.dataset,mic:group.config.mic_count,
        steps:group.planned_steps,device:group.config.device,lr:group.config.lr,seed:group.config.seed})),
        [['name','组'],['dataset','数据集'],['mic','MIC'],['steps','步数'],['device','设备'],['lr','学习率'],['seed','随机种子']])}
      ${flow.groups.map(group=>`<p><strong>${esc(group.name)}</strong> · ${esc(group.array.channel_ids.join(' / '))} · ${esc(group.parameters.toLocaleString())} 参数</p><ul>
        ${group.checks.filter(check=>check.key==='split'||['warning','unknown'].includes(check.state)).map(check=>`<li>${esc(check.detail)}</li>`).join('')}</ul>`).join('')}
    </details>
    ${training.length?`<details data-flow-detail="train"><summary>训练运行 · ${training.length} 条</summary>
      ${training.map(row=>`<p><a data-nav href="${esc(uri('/training',{run:row.run_id}))}">${esc(row.group)} · ${row.step} 步</a></p>`).join('')}</details>`:''}
    ${comparison?`<details data-flow-detail="eval" ${flow.status==='waiting'&&flow.stage==='evaluation'?'open':''}><summary>已核验的检查点与评测方案</summary>
      <p>${esc(controls.dataset)} · ${esc(controls.reference)} · ${esc(scenes?.[0])} 至 ${esc(scenes?.at(-1))}</p>
      ${table(flow.checkpoints.map((check,index)=>({group:flow.groups[index].name,mic:check.mic,step:check.step,
        checkpoint:check.sha256.slice(0,12),execution:executionLabels[comparison.items[index].execution]})),
        [['group','实验组'],['mic','MIC'],['step','实际步数'],['checkpoint','权重 SHA-256'],['execution','执行方式']])}
      ${flow.checkpoints.map((check,index)=>`<a class="chip" data-nav href="${esc(uri('/models',{run:check.stage,checkpoint:check.checkpoint}))}">${esc(flow.groups[index].name)} · 模型详情</a>`).join('')}
      <p class="muted">计划摘要 ${esc(comparison.digest.slice(0,16))}</p></details>`:''}
    ${flow.evaluations.length?`<details data-flow-detail="records"><summary>已绑定的评测修订 · ${flow.evaluations.length} 项</summary>
      ${flow.evaluations.map((result,index)=>`<p><a data-nav href="${esc(uri('/evaluations',{id,stage:flow.checkpoints[index].stage,checkpoint:flow.checkpoints[index].checkpoint}))}">${esc(result.evaluation_id)} · 修订 ${result.revision}</a></p>`).join('')}</details>`:''}
    ${flow.analysis?`<details data-flow-detail="analysis"><summary>统计分析 · ${esc(metricLabels[flow.metric])}</summary>
      ${table(flow.analysis.stats.map((item,index)=>({name:flow.groups[index].name,scenes:item.scenes,
        value:displayMetric(flow.metric,item.mean)})),[['name','实验组'],['scenes','场景'],['value','场景均值']])}
      <a data-nav href="${esc(uri('/experiments',{id,tab:'analysis'}))}">打开分析工作台</a></details>`:''}
    ${flow.status==='completed'?`<a class="chip" href="${esc(uri('/api/v2/research-workflows',{id,report:flow.id}))}" download="${esc(flow.id)}.json">下载正式流程报告</a>`:''}`;
}

export function mountWorkflows(host, entry, selected='') {
  const id=entry.experiment_id;
  host.innerHTML=`<div class="row between"><h2>科研流程</h2><button type="button" data-flow-new>新建流程</button></div>
    <label data-flow-choice hidden>已保存流程 <select></select></label><p data-flow-message role="status"></p><div data-flow-content></div>`;
  const el=selector=>$(selector,host);
  const content=el('[data-flow-content]'), select=el('select'), message=el('[data-flow-message]');
  let row, busy=false, timer, stamp;
  function render(flow) {
    row=flow;
    const key=JSON.stringify([flow.id,flow.revision,flow.status,flow.child]);
    if(stamp===key)return;
    stamp=key;
    const open=new Set([...content.querySelectorAll('details[open]')].map(item=>item.dataset.flowDetail));
    content.innerHTML=details(flow,id);
    for(const item of content.querySelectorAll('details'))if(open.has(item.dataset.flowDetail))item.open=true;
  }
  async function load(full=false) {
    clearTimeout(timer);
    if(!host.isConnected)return;
    try {
      if(host.closest('[hidden]')||busy)return;
      if(full||!selected){
        const catalog=await api('research-workflows',{id});
        selected=catalog.some(item=>item.id===selected)?selected:catalog[0]?.id||'';
        select.innerHTML=options(catalog.map(item=>[item.id,item.name]),selected);
        el('[data-flow-choice]').hidden=!catalog.length;
      }
      if(selected)render(await api('research-workflows',{id,workflow:selected}));
      else content.innerHTML=note('暂无已保存流程。');
    }catch(error){message.textContent=error.message;}
    finally{if(host.isConnected)timer=setTimeout(load,2300);}
  }
  el('[data-flow-new]').onclick=async event=>{
    const button=event.currentTarget;
    button.disabled=true;
    try {
      const groups=(await api('research-groups',{id})).filter(group=>!group.archived)
        .sort((left,right)=>Number(right.role==='baseline')-Number(left.role==='baseline'));
      if(!groups.length){message.textContent='请先在「实验组」保存训练配置。';return;}
      createDialog(host,groups,async data=>{
        const saved=await post('research-workflows',data);
        selected=saved.id;message.textContent='计划已保存。核对条件后可启动。';await load(true);
      },id);
    }catch(error){message.textContent=error.message;}
    finally{button.disabled=false;}
  };
  select.onchange=()=>{selected=select.value;stamp=undefined;load();};
  content.onclick=async event=>{
    const button=event.target.closest('[data-flow-action]');
    if(!button||!row||busy)return;
    busy=true;button.disabled=true;message.textContent='';
    try {
      render(await post('research-workflows',{id,workflow:row.id,revision:row.revision,
        action:button.dataset.flowAction,preview_digest:row.evaluation_preview?.digest}));
    }catch(error){message.textContent=error.message;}
    finally{busy=false;button.disabled=false;load();}
  };
  load(true);
}

function createDialog(host,groups,save,id) {
  const dialog=document.createElement('dialog');
  dialog.className='research-dialog workflow-dialog';
  dialog.setAttribute('aria-labelledby','workflow-title');
  dialog.innerHTML=`<form><h2 id="workflow-title">新建科研流程</h2><label>流程名称 <input name="name" required maxlength="80" autofocus></label>
    <fieldset><legend>依次训练的实验组</legend>${groups.map(group=>`<label><input type="checkbox" name="groups" value="${esc(group.id)}"> ${esc(group.name)} · ${group.config.mic_count} MIC</label>`).join('')}
    <p class="muted">所选组按列表顺序运行。首组作为统计基准。</p></fieldset>
    <div class="grid train-fields"><label>检查点 <select name="role">${options([['latest','最终训练状态'],['best','训练内验证最优']])}</select></label>
      <label>评测划分 <select name="split">${options([['val','验证集'],['test','测试集']])}</select></label>
      <label>起始序号 <input type="number" name="start" required min="0" value="0"></label>
      <label>场景数量 <input type="number" name="limit" required min="1" max="1000" value="12"></label>
      <label>分析指标 <select name="metric">${options(Object.entries(metricLabels))}</select></label></div>
    <label><input type="checkbox" name="compare_mic"> 将 MIC 与通道布局作为对照变量</label>
    <details><summary>评测附加指标</summary><label><input type="checkbox" name="metrics" value="stoi"> STOI</label>
      <label><input type="checkbox" name="metrics" value="pesq_wb"> PESQ-WB</label></details>
    <fieldset><legend>需要人工确认的步骤</legend>${Object.entries(stages).slice(1).map(([key,label])=>
      `<label><input type="checkbox" name="confirm" value="${key}" checked> ${label}</label>`).join('')}</fieldset>
    <p>取消勾选即允许该步骤在核验通过后自动推进。训练完成后按原规则先归档阶段，正式评测读取这些检查点。</p>
    <div class="row"><button type="submit" class="primary">保存计划</button><button type="button" data-cancel>取消</button></div><p role="status"></p></form>`;
  host.append(dialog);dialog.showModal();
  dialog.onclose=()=>dialog.remove();
  $('[data-cancel]',dialog).onclick=()=>dialog.close();
  $('form',dialog).onsubmit=async event=>{
    event.preventDefault();
    const data=new FormData(event.target);
    if(!data.getAll('groups').length){$('[role=status]',dialog).textContent='请至少选择一个实验组。';return;}
    const button=event.submitter;
    button.disabled=true;
    try {
      await save({id,action:'create',name:data.get('name'),groups:data.getAll('groups'),role:data.get('role'),
        confirm:data.getAll('confirm'),compare_mic:data.has('compare_mic'),metric:data.get('metric'),
        scope:{split:data.get('split'),start:Number(data.get('start')),limit:Number(data.get('limit')),metrics:data.getAll('metrics')}});
      dialog.close();
    }catch(error){$('[role=status]',dialog).textContent=error.message;button.disabled=false;}
  };
}
