import { mountModelPicker } from './models.js';
import { $, api, esc, note, num, options, panel, post, table } from './ui.js';

const optional = [['stoi','STOI'],['pesq_wb','PESQ-WB'],['rms_ratio','RMS 比值'],
  ['rms_error','RMS 偏差 (dB)'],['signed_gain','投影系数'],['projection_error','|α−1|'],
  ['polarity_reversed','极性反转率'],['output_snr_db','输出 SNR'],['sd_sdr_db','SD-SDR'],
  ['output_peak','浮点峰值'],['clip_fraction','PCM 削波比例']];
const states = {missing:'未评测', not_applicable:'不适用', failed:'计算失败'};
const columns = [['si_sdr_db','SI-SDR (dB)',num],['si_sdri_db','SI-SDRi (dB)',num],
  ['empty_power','空区功率',v=>num(v,6)],['rtf','RTF (CPU)',v=>num(v,4)]];
const reasons = {imported:'历史导入', initial:'首次评测', supplement:'补算指标',
  numeric_drift:'独立数值修订', explicit_repeat:'重新评测'};
const groupRange = row=>`${row.identity.split} · ${row.identity.scene_ids[0]}–${row.identity.scene_ids.at(-1)} · ${row.identity.scene_ids.length} 场景`;
const startOf = row=>Number(row.identity.scene_ids[0].split('-').at(-1));
const keyOf = row=>`${row.stage}:${row.role}`;

const phases = {metrics:'正在计算指标', planning:'正在规划', inference:'正在推理', base:'正在计算基础指标',
  prediction_cache:'复用预测缓存', stoi:'正在计算 STOI', pesq_wb:'正在计算 PESQ-WB',
  summarizing:'正在汇总', archiving:'计算完成，正在归档', complete:'已完成'};
const algorithmStates = {pending:'待计算', inference:'正在推理', metrics:'正在计算指标',
  reused:'复用已有结果', completed:'已完成', failed:'失败'};
const labels = {identity:'Identity', das:'DAS', mvdr:'MVDR', spatialnet_small:'SpatialNet-small'};
const duration = seconds => {
  if (seconds == null) return '—';
  const total=Math.ceil(seconds), hours=Math.floor(total/3600), minutes=Math.floor(total%3600/60);
  return `${hours?hours+' 小时 ':''}${minutes?minutes+' 分 ':''}${total%60} 秒`;
};

function taskProgress(task, snapshots, open) {
  const p=task.progress;
  const step=task.step ?? snapshots.find(item=>item.stage===task.source_run &&
    item.sha256===task.weight_sha256 && item.role===task.role)?.step;
  const percent=p?.percent ?? (task.status==='archived'?100:null);
  const status=({failed:'评测失败',archive_failed:'归档失败',reused:'复用完成',
    completed:'已完成'})[p?.status] || ({failed:'评测失败',archive_failed:'归档失败',
    archived:'已完成',running:'CPU 评测运行中'})[task.status] || task.status;
  const range=task.scene_range?.join('–');
  const failure=task.failure||p?.failure;
  return `<article class="evaluation-progress" data-eval-task="${esc(task.run_id)}">
    <div class="row between"><strong>${esc(status)}</strong><strong>${percent==null?'':percent+'%'}</strong></div>
    <p class="muted">${step??'—'} 步 · ${task.role==='best'?'最佳':'最新'} · ${esc(task.dataset)}
       · ${task.split==='val'?'验证集':'测试集'} · ${esc(range)} · ${task.scenes_total} 场景</p>
    <progress aria-label="CPU 评测总体进度" max="100" ${percent==null?'':`value="${percent}"`}></progress>
    <div class="row">
      <span>场景 ${p?.scenes_done ?? (task.status==='archived'?task.scenes_total:'—')}/${task.scenes_total}</span>
      <span>当前场景 ${esc(p?.scene || '—')}</span><span>算法 ${esc(labels[p?.algorithm] || p?.algorithm || '—')}</span>
      <span>${esc(phases[p?.phase] || (task.status==='running'?'等待进度记录':status))}</span>
      <span>已运行 ${duration(p?.elapsed)}</span>
      <span>预计剩余 ${p?.eta!=null?duration(p.eta):task.status==='running'?'正在估算':'—'}</span>
    </div>
    ${failure?note(failure,true):''}
    ${p?`<details ${open?'open':''}><summary>详细进度</summary>
      <p>工作单元 ${p.units_done}/${p.units_total} · 预测缓存命中 ${p.prediction_hits} · 重新推理 ${p.prediction_misses}
      · 成功 ${p.metrics.ok} · 失败 ${p.metrics.failed} · 不适用 ${p.metrics.not_applicable}</p>
      <p>权重 SHA-256 <small>${esc(task.weight_sha256)}</small></p>
      ${table(Object.entries(p.algorithms).map(([algorithm,value])=>({
        algorithm:labels[algorithm]||algorithm,status:algorithmStates[value.status],
        scenes:value.scenes_done, metrics:[...(value.base?['基础指标']:[]),
          ...value.metrics.map(key=>optional.find(item=>item[0]===key)?.[1]||key)].join('、')||'—'
      })),[['algorithm','算法'],['status','状态'],['scenes','已处理场景'],['metrics','计划计算']])}
    </details>`:''}
  </article>`;
}

function summaryValue(row,key) {
  if (row[key]!=null) return `${num(row[key],5)}（${row[key+'_ok']} 有效）`;
  if (row[key+'_failed']) return `计算失败（${row[key+'_failed']}）`;
  return row[key+'_not_applicable']&&!row[key+'_missing'] ? '不适用' : '未评测';
}

export function evaluationPanel(container, experiment, initialStage, initialCheckpoint) {
  if (!container || !experiment) return;
  const el = selector => $(selector,container);
  container.innerHTML = panel('chart','实验评测','',`<form class="toolbar" data-eval-form>
    <label>模型阶段 <select name="snapshot"></select></label>
    <label>划分 <select name="split"><option value="val">验证集</option><option value="test">测试集</option></select></label>
    <label>起始场景序号 <input name="start" type="number" min="0" value="0" required></label>
    <label>场景上限 <input name="limit" type="number" min="1" max="1000" value="12" required></label>
    <div class="row">${optional.map(([key,label],index)=>`<label><input name="metric" type="checkbox" value="${key}" ${index<2?'checked':''}> ${label}</label>`).join('')}</div>
    <button type="submit" data-eval-run>评测 / 补充缺失指标</button>
    <button type="submit" data-eval-repeat>重新评测</button>
    </form><details><summary>同条件批量评测</summary><label>加入模型检查点 <select data-batch-picker></select></label>
    <button type="button" data-batch-add>加入对照</button><ul data-batch-models></ul>
    <button data-batch-start>提交对照评测</button></details><p data-eval-message role="status"></p><div data-eval-progress></div><div data-eval-result></div>`);
  const form=el('[data-eval-form]'), message=el('[data-eval-message]'), result=el('[data-eval-result]');
  const field=name=>form.elements.namedItem(name);
  const chooser=field('snapshot');
  const library=api('models');
  const batch=new Set();
  const batchPicker=el('[data-batch-picker]');
  let data, timer, initialized=false, requesting=false, selectedRecord, submitted;
  const snapshot=()=>data?.snapshots.find(item=>keyOf(item)===chooser.value);
  const owned=item=>data.records.filter(row=>row.identity.stage===item.stage &&
    row.identity.weight_sha256===item.sha256);
  function pick(record) {
    field('split').value=record.identity.split;
    field('start').value=startOf(record);
    field('limit').value=record.identity.scene_ids.length;
    selectedRecord=record.evaluation_id;
  }
  function detailRows(record) {
    const target=el('[data-eval-rows]'), revision=el('[data-eval-revision]'), algorithm=el('[data-eval-algorithm]');
    const prev=el('[data-eval-prev]'), next=el('[data-eval-next]');
    let page=1, serial=0;
    const load=async()=>{
      const request=++serial;
      try {
        const view=await api('evaluation-rows',{id:experiment,evaluation:record.evaluation_id,
          revision:revision.value,algorithm:algorithm.value,page});
        if(request!==serial||!target.isConnected)return;
        const values=view.rows.map(row=>({...row,
          base:row.failure?'计算失败':row.si_sdr_db!=null?num(row.si_sdr_db,4):'不适用',
          ...Object.fromEntries(optional.map(([key])=>[key,row[key]!=null?num(row[key],5):
            states[row[key+'_status']] || (row.failure?'计算失败':'未评测')]))}));
        target.innerHTML=`<p>第 ${page} 页 · ${view.total} 行 · ${esc(view.timing.device)} · ${esc(view.timing.processor)}
          · ${esc(view.timing.workers)} worker · ${esc(view.timing.run_id)}</p>`+
          table(values,[['scene_id','场景'],['zone','区域'],['base','SI-SDR (dB)'],...optional,['failure','推理失败']]);
        prev.disabled=page<=1;
        next.disabled=page*30>=view.total;
      } catch(error) {if(target.isConnected)target.innerHTML=note(error.message,true);}
    };
    target.parentElement.ontoggle=()=>{if(target.parentElement.open)load();};
    revision.onchange=algorithm.onchange=()=>{page=1;load();};
    prev.onclick=()=>{page--;load();};
    next.onclick=()=>{page++;load();};
  }
  function render() {
    const current=snapshot();
    if (!current) {
      form.hidden=!data.snapshots.length;
      result.innerHTML=note(data.snapshots.length?'请选择具体检查点。':'此实验暂无固定训练权重。');
      return;
    }
    form.hidden=false;
    const available=owned(current), start=Number(field('start').value), split=field('split').value;
    const limit=Math.min(Number(field('limit').value),(current.counts[split]??Infinity)-start);
    const matches=available.filter(row=>row.identity.split===split &&
      startOf(row)===start && row.identity.scene_ids.length===limit);
    const record=matches.find(row=>row.evaluation_id===selectedRecord)||matches.at(-1);
    const stageTasks=data.tasks.filter(task=>task.source_run===current.stage &&
      (!task.weight_sha256||task.weight_sha256===current.sha256));
    const running=stageTasks.some(task=>task.status==='running');
    form.querySelectorAll('button').forEach(button=>{button.disabled=requesting||running||!current.exists||!Object.keys(current.counts).length;});
    if (!current.exists) message.textContent='本机缺少该权重，可以查看已有档案。';
    const comparison=record ? data.records.filter(row=>!row.invalidation&&row.parts.identity.key===record.parts.identity.key &&
        row.identity.neural_version===record.identity.neural_version)
      .flatMap(row=>row.summary.filter(value=>value.algorithm===(row.identity.model.name || 'neural_baseline_v0')).map(value=>({
        ...value, ...Object.fromEntries(optional.map(([key])=>[key,summaryValue(value,key)])),
        snapshot:data.snapshots.find(item=>item.sha256===row.identity.weight_sha256 &&
          item.stage===row.identity.stage)?.step ?? '—', weight:row.identity.weight_sha256.slice(0,12)
      }))).sort((a,b)=>a.snapshot-b.snapshot) : [];
    const summaries=record?.summary.map(row=>({...row,...Object.fromEntries(
      optional.map(([key])=>[key,summaryValue(row,key)]))}))||[];
    result.innerHTML=`<p>检查点 ${esc(current.checkpoint)} · SHA-256 <small>${esc(current.sha256)}</small></p>
      ${available.length?`<label>已有评测范围 <select data-eval-existing>${options([['','选择已有评测'],...available.map(row=>[row.evaluation_id,groupRange(row)])],record?.evaluation_id||'')}</select></label>`:''}
      ${record?`<p>${running?'历史评测结果 · ':''}${esc(groupRange(record))} · ${esc(record.identity.reference)} · 修订 ${record.revision}</p>
      <p>缺失指标 ${esc([...record.missing,...(record.missing_amplitude||[])].map(key=>optional.find(item=>item[0]===key)[1]).join('、')||'无')}</p>
      ${table(summaries,[['algorithm','算法'],...columns,...optional.filter(([key])=>record.metrics.includes(key))])}
      ${comparison.length>1?`<h3>同条件阶段对比</h3>${table(comparison,[['snapshot','累计步'],['weight','权重 SHA 摘要'],...columns,...optional.filter(([key])=>record.metrics.includes(key))])}`:''}
      <details><summary>逐场景指标、修订与计时</summary>
      <div class="toolbar"><label>修订 <select data-eval-revision>${options(record.revisions.map(item=>[item.revision,`${item.revision} · ${reasons[item.note]||item.note}`]),record.revision)}</select></label>
      <label>算法 <select data-eval-algorithm>${options(Object.keys(record.parts),record.identity.model.name||'neural_baseline_v0')}</select></label>
      <button data-eval-prev>上一页</button><button data-eval-next>下一页</button></div>
      <div data-eval-rows></div></details>`:note('此模型在当前场景范围尚无评测。')}
      <details><summary>后台任务</summary>${table(stageTasks,
        [['run_id','运行'],['status','状态',status=>({running:'运行中',archived:'已归档',failed:'失败'})[status]||status],
         ['failure','失败原因']])}</details>`;
    const existing=el('[data-eval-existing]');
    if (existing) existing.onchange=()=>{const row=available.find(item=>item.evaluation_id===existing.value);
      if(row){pick(row);render();}};
    if (record) detailRows(record);
  }
  function renderProgress() {
    const target=el('[data-eval-progress]');
    const open=new Set([...target.querySelectorAll('details[open]')].map(detail=>detail.parentElement.dataset.evalTask));
    const tasks=data.tasks.filter(task=>task.scene_range);
    const active=tasks.filter(task=>task.status==='running');
    const current=snapshot();
    const recent=tasks.find(task=>task.source_run===current?.stage && task.weight_sha256===current.sha256);
    const visible=recent && !active.includes(recent) ? [...active,recent] : active;
    target.innerHTML=visible.map(task=>taskProgress(task,data.snapshots,open.has(task.run_id))).join('');
  }
  async function refresh(finished) {
    const next=await api('experiment-evaluations',{id:experiment});
    if(!container.isConnected)return;
    data=next;
    const picks=[...data.snapshots].sort((a,b)=>b.step-a.step);
    const indexed=await library;
    if(!container.isConnected)return;
    const rows=picks.map(item=>({...indexed.find(row=>row.id===item.checkpoint&&row.experiment_id===experiment),...item}));
    const preferred=initialCheckpoint ? picks.find(item=>item.checkpoint===initialCheckpoint) :
      picks.find(item=>(!initialStage||item.stage===initialStage)&&item.role==='best');
    finished ||= submitted && data.tasks.find(item=>item.run_id===submitted.run_id && item.status==='archived');
    const task=(finished && data.tasks.find(item=>item.run_id===finished.run_id)) || (!initialized && !initialCheckpoint && data.tasks.find(item=>item.status==='running' && item.scene_range));
    const matching=task && picks.find(item=>item.stage===task.source_run && item.sha256===task.weight_sha256
      && item.role===task.role);
    const storageKey=`zonepick.evaluation.${experiment}`;
    const prior=(matching && keyOf(matching)) || chooser.value ||
      (initialCheckpoint ? preferred && keyOf(preferred) : sessionStorage.getItem(storageKey) || (preferred && keyOf(preferred)));
    for(const row of rows)if(row.integrity_error) {
      const item=data.snapshots.find(item=>keyOf(item)===keyOf(row));
      item.exists=false;
    }
    mountModelPicker(chooser,rows,{key:keyOf,value:prior||''});
    chooser.onchange=()=>sessionStorage.setItem(storageKey,chooser.value);
    mountModelPicker(batchPicker,rows.filter(row=>row.exists&&!row.integrity_error),{key:keyOf});
    renderBatch();
    if (snapshot()) {
      const record=finished ? data.records.find(item=>item.evaluation_id===finished.evaluation_id) :
        !initialized && owned(snapshot()).find(row=>row.identity.split==='val');
      if (record) pick(record);
    }
    initialized=true;
    render();
    renderProgress();
  }
  function schedule() {
    clearTimeout(timer);
    if(container.isConnected)timer=setTimeout(poll, data?.tasks.some(task=>task.status==='running')?1500:4000);
  }
  async function poll() {
    if(!container.isConnected)return;
    try {
      if (!data) await refresh();
      else if (!requesting) {
        const prior=new Map(data.tasks.map(task=>[task.run_id,task.status]));
        const tasks=await api('evaluation-tasks',{id:experiment});
        if(!container.isConnected || requesting)return;
        const finished=tasks.find(task=>task.status==='archived' && prior.get(task.run_id)!=='archived');
        if (finished) {
          await refresh(finished);
          message.textContent='已更新评测结果。';
        } else {
          const changed=tasks.some(task=>task.status!==prior.get(task.run_id));
          data.tasks=tasks;
          if(changed)render();
          renderProgress();
        }
      }
      if(message.dataset.disconnected) {
        delete message.dataset.disconnected;
        if(message.textContent==='暂时无法读取进度，正在重连。')message.textContent='';
      }
    } catch {
      message.dataset.disconnected='true';
      message.textContent='暂时无法读取进度，正在重连。';
    } finally {schedule();}
  }
  function renderBatch() {
    const list=el('[data-batch-models]');
    list.innerHTML=(data?.snapshots||[]).filter(item=>batch.has(keyOf(item))).map(item=>
      `<li>${item.step} 步 · ${esc(item.role.split(':')[0])} · SHA-256 ${esc(item.sha256.slice(0,12))}
      <button type="button" data-remove-model="${esc(keyOf(item))}">移除</button></li>`).join('');
    list.onclick=event=>{
      const key=event.target.dataset.removeModel;
      if(key){batch.delete(key);renderBatch();}
    };
  }
  el('[data-batch-add]').onclick=()=>{
    if(batchPicker.value&&batch.size<8){batch.add(batchPicker.value);renderBatch();}
  };
  el('[data-batch-start]').onclick=async event=>{
    const button=event.currentTarget;
    const selected=batch;
    const models=data?.snapshots.filter(item=>selected.has(keyOf(item))).map(({stage,role,sha256,checkpoint})=>({stage,role,sha256,checkpoint}))||[];
    if(models.length<2||models.length>8){message.textContent='请选择 2 到 8 个检查点';return;}
    if(!form.reportValidity())return;
    button.disabled=true;
    try {
      await post('research-evaluate-batch',{id:experiment,models,split:field('split').value,
        start:Number(field('start').value),limit:Number(field('limit').value),metrics:new FormData(form).getAll('metric'),force:false});
      message.textContent='对照评测已提交，可在任务中心查看。';
    }catch(error){message.textContent=error.message;}
    finally{button.disabled=false;}
  };
  form.oninput=event=>{
    if(event.target.name==='start'||event.target.name==='limit')render();
  };
  form.onchange=event=>{
    if(event.target.name!=='metric'){render();renderProgress();}
  };
  form.onsubmit=async event=>{
    event.preventDefault();
    if(requesting || !snapshot())return;
    const current=snapshot();
    requesting=true; render();
    try {
      const response=await api('experiment-evaluate',null,{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({id:experiment,stage:current.stage,role:current.role,sha256:current.sha256,checkpoint:current.checkpoint,split:field('split').value,
          start:Number(field('start').value),limit:Number(field('limit').value),metrics:new FormData(form).getAll('metric'),
          force:event.submitter?.matches('[data-eval-repeat]')||false})});
      submitted=response;
      selectedRecord=response.evaluation_id;
      message.textContent=response.status==='reused'?'已复用现有评测。':'CPU 评测已提交。';
    }catch(error){message.textContent=error.message;}
    finally{
      try {await refresh(submitted?.status==='reused'?submitted:null);}
      catch {message.textContent='暂时无法读取进度，正在重连。';}
      finally {requesting=false;submitted=null;if(data)render();schedule();}
    }
  };
  poll();
}
