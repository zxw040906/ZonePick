import { $, api, esc, note, num, options, panel, table } from './ui.js';

const optional = [['stoi','STOI'],['pesq_wb','PESQ-WB']];
const states = {missing:'未评测', not_applicable:'不适用', failed:'计算失败'};
const columns = [['si_sdr_db','SI-SDR (dB)',num],['si_sdri_db','SI-SDRi (dB)',num],
  ['empty_power','空区功率',v=>num(v,6)],['rtf','RTF (CPU)',v=>num(v,4)]];
const reasons = {imported:'历史导入', initial:'首次评测', supplement:'补算指标',
  numeric_drift:'独立数值修订', explicit_repeat:'重新评测'};
const groupRange = row=>`${row.identity.split} · ${row.identity.scene_ids[0]}–${row.identity.scene_ids.at(-1)} · ${row.identity.scene_ids.length} 场景`;
const startOf = row=>Number(row.identity.scene_ids[0].split('-').at(-1));
const keyOf = row=>`${row.stage}:${row.role}`;

function summaryValue(row,key) {
  if (row[key]!=null) return `${num(row[key],5)}（${row[key+'_ok']} 有效）`;
  if (row[key+'_failed']) return `计算失败（${row[key+'_failed']}）`;
  return row[key+'_not_applicable']&&!row[key+'_missing'] ? '不适用' : '未评测';
}

export function evaluationPanel(container, experiment, initialStage) {
  if (!container || !experiment) return;
  const el = selector => $(selector,container);
  container.innerHTML = panel('chart','实验评测','',`<form class="toolbar" data-eval-form>
    <label>模型阶段 <select name="snapshot"></select></label>
    <label>划分 <select name="split"><option value="val">验证集</option><option value="test">测试集</option></select></label>
    <label>起始场景序号 <input name="start" type="number" min="0" value="0" required></label>
    <label>场景上限 <input name="limit" type="number" min="1" max="1000" value="12" required></label>
    <div class="row">${optional.map(([key,label])=>`<label><input name="metric" type="checkbox" value="${key}" checked> ${label}</label>`).join('')}</div>
    <button type="submit" data-eval-run>评测 / 补充缺失指标</button>
    <button type="submit" data-eval-repeat>重新评测</button>
    </form><p data-eval-message role="status"></p><div data-eval-result></div>`);
  const form=el('[data-eval-form]'), message=el('[data-eval-message]'), result=el('[data-eval-result]');
  const field=name=>form.elements.namedItem(name);
  const chooser=field('snapshot');
  let data, timer, initialized=false, requesting=false, selectedRecord;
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
      form.hidden=true;
      result.innerHTML=note('此实验暂无固定训练权重。');
      return;
    }
    form.hidden=false;
    const available=owned(current), start=Number(field('start').value), split=field('split').value;
    const limit=Math.min(Number(field('limit').value),(current.counts[split]??Infinity)-start);
    const matches=available.filter(row=>row.identity.split===split &&
      startOf(row)===start && row.identity.scene_ids.length===limit);
    const record=matches.find(row=>row.evaluation_id===selectedRecord)||matches.at(-1);
    const stageTasks=data.tasks.filter(task=>task.source_run===current.stage);
    const running=stageTasks.some(task=>task.status==='running');
    form.querySelectorAll('button').forEach(button=>{button.disabled=requesting||running||!current.exists||!Object.keys(current.counts).length;});
    if (running) message.textContent='CPU 评测运行中。完成后自动刷新。';
    else if (stageTasks[0]?.status==='failed') message.textContent=stageTasks[0].failure || '评测失败';
    else if (!current.exists) message.textContent='本机缺少该权重，可以查看已有档案。';
    else if (message.textContent==='CPU 评测运行中。完成后自动刷新。') message.textContent='评测已更新。';
    const comparison=record ? data.records.filter(row=>row.parts.identity.key===record.parts.identity.key &&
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
      ${record?`<p>${esc(groupRange(record))} · ${esc(record.identity.reference)} · 修订 ${record.revision}</p>
      <p>缺失指标 ${esc(record.missing.map(key=>optional.find(item=>item[0]===key)[1]).join('、')||'无')}</p>
      ${table(summaries,[['algorithm','算法'],...columns,...optional])}
      ${comparison.length>1?`<h3>同条件阶段对比</h3>${table(comparison,[['snapshot','累计步'],['weight','权重 SHA 摘要'],...columns,...optional])}`:''}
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
  async function refresh() {
    try {
      data=await api('experiment-evaluations',{id:experiment});
      if(!container.isConnected)return;
      const picks=[...data.snapshots].sort((a,b)=>b.step-a.step);
      const preferred=picks.find(item=>(!initialStage||item.stage===initialStage)&&item.role==='best');
      const prior=chooser.value || (preferred && keyOf(preferred));
      chooser.innerHTML=options(picks.map(item=>[keyOf(item),
        `${item.step} 步 · ${item.role==='best'?'最佳':'最新'}${item.exists?'':'（归档）'}`]),prior);
      if (!initialized && snapshot()) {
        const first=owned(snapshot()).find(row=>row.identity.split==='val');
        if (first) pick(first);
        initialized=true;
      }
      render();
      clearTimeout(timer);
      if(data.tasks.some(task=>task.status==='running'))timer=setTimeout(refresh,1500);
    } catch(error) {message.textContent=error.message;}
  }
  form.onchange=event=>{
    if(event.target===chooser) {
      const first=snapshot() && owned(snapshot()).find(row=>row.identity.split===field('split').value);
      if(first)pick(first);
    }
    if(event.target.name!=='metric')render();
  };
  form.onsubmit=async event=>{
    event.preventDefault();
    if(requesting || !snapshot())return;
    const current=snapshot();
    requesting=true; render();
    try {
      const response=await api('experiment-evaluate',null,{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({id:experiment,stage:current.stage,role:current.role,split:field('split').value,
          start:Number(field('start').value),limit:Number(field('limit').value),metrics:new FormData(form).getAll('metric'),
          force:event.submitter?.matches('[data-eval-repeat]')||false})});
      selectedRecord=response.evaluation_id;
      message.textContent=response.status==='reused'?'已复用现有评测。':'CPU 评测已提交。';
    }catch(error){message.textContent=error.message;}
    finally{requesting=false;await refresh();}
  };
  refresh();
}
