import { $, api, archiveDownloadName, badge, esc, note, uri } from './ui.js';
import {timingLabels} from './evaluation-metrics.js';

const labels = {
  'metadata.json':'运行元数据','config.json':'实际配置','statistics.json':'阶段统计',
  'training_history.csv':'训练曲线','per_scene_metrics.csv':'逐场景指标','per_zone_metrics.csv':'逐区指标',
  'summary.csv':'汇总指标','crosstalk_matrix.json':'串扰矩阵','console.log':'终端日志',
};
const isTraining = run => run.metadata.evaluation_protocol === 'neural-training-validation-v1';
const stats = run => run['statistics.json'] || {};
const show = value => esc(value == null || value === '' ? '未记录' : value);
const facts = pairs => '<dl class="evidence-facts">'+pairs.map(([key,value]) =>
  `<dt>${esc(key)}</dt><dd>${show(value)}</dd>`).join('')+'</dl>';

export function runLabel(run, groupNames) {
  const m=run.metadata, s=stats(run);
  const mic=m.mic_counts?.join('/') || m.model?.mic_count;
  const name=groupNames.get(s.group_id) || s.group_name;
  const parts=[name, mic ? `${mic} 麦` : '麦数未记录'];
  if (isTraining(run)) {
    const end=s.end_step??m.training_steps;
    parts.push(s.training_series_stage!=null ? `阶段 ${s.training_series_stage}` : '训练',
      end==null?'步数未记录':`${s.start_step!=null?s.start_step+' → ':''}${end} 步`);
    if(!name)parts.push(m.run_id?.slice(-8));
  } else parts.push(m.dataset_version,m.date);
  return parts.filter(Boolean).join(' · ');
}

function files(entry,run) {
  return [...(run.files||[]).map(name=>[name,'export']),...(run.attachments||[]).map(name=>[name,'attachment'])]
    .map(([name,route])=>{
      const path=uri('/api/v2/'+route,{id:entry.experiment_id,run:run.metadata.run_id,file:name});
      const title=Object.hasOwn(labels,name)?labels[name]+' · '+name:name;
      return `<a href="${esc(path)}" download="${esc(archiveDownloadName(entry,run,name))}">${esc(title)}</a>`;
    }).join('') || note('本运行暂无可下载文件。');
}

function runDetails(entry,run,groupNames) {
  const m=run.metadata, s=stats(run), cfg=run.config||{};
  const state=run.invalidation?'invalidated':m.status;
  const overview=[['数据版本',m.dataset_version],['参考信号',cfg.reference]];
  const identity=[['运行 ID',m.run_id],['划分 SHA-256',m.split_hash],
    ['代码提交',m.code_commit],['记录协议',m.evaluation_protocol]];
  if (isTraining(run)) {
    overview.push(['初始学习率',cfg.train?.lr],['批大小',cfg.train?.batch_size],['随机种子',m.seed],
      ['参数量',s.parameters?.toLocaleString('zh-CN')],['训练内验证索引数',cfg.validation_indices?.length]);
    identity.push(['实验组 ID',s.group_id]);
    for(const [role,label] of [['best','验证最优'],['latest','阶段末']]){
      const id=s[role+'_checkpoint_id'];
      const snapshot=id?s.checkpoint_snapshots?.find(x=>x.id===id):null;
      const hash=s[role+'_checkpoint_sha256']??snapshot?.sha256??(id&&m.checkpoint?.id===id?m.checkpoint.sha256:null);
      identity.push([label+'检查点',id],[label+'步数',snapshot?.step??(role==='best'?s.best_checkpoint_step:null)],
        [label+' SHA-256',hash]);
    }
    if(m.checkpoint?.id && ![s.best_checkpoint_id,s.latest_checkpoint_id].includes(m.checkpoint.id))
      identity.push(['归档检查点',m.checkpoint.id],['归档 SHA-256',m.checkpoint.sha256]);
  }
  const parts=[m.model?.name,isTraining(run)?m.date:null,m.development_validation?'开发划分':'',
    cfg.train?.l1_weight!=null?'L1 '+cfg.train.l1_weight:null,
    cfg.train?.training_calibration?'含训练内校准':null].filter(Boolean);
  return `<details class="evidence-run">
    <summary>${esc(runLabel(run,groupNames))} ${badge(state||'状态未记录')}
      <small>${esc(parts.join(' · '))}</small></summary>
    ${run.display?.state && run.display.state!=='active'?note('此记录不在当前有效展示范围内。'):''}
    ${isTraining(run)?`<a data-nav href="${esc(uri('/training',{experiment:entry.experiment_id,run:m.run_id}))}">查看训练曲线与阶段详情</a>`:''}
    ${facts(overview)}<div class="evidence-links">${files(entry,run)}</div>
    <details class="evidence-ids"><summary>复现标识</summary>${facts(identity)}</details></details>`;
}

export function archivePanel(detail,groupNames) {
  const entry=detail.experiment, runs=detail.runs;
  const n=runs.filter(isTraining).length;
  return `<h2>归档与复现</h2>
    <p>${runs.length} 条归档运行 · ${n} 条训练记录</p>
    ${n?'<p class="muted">训练内验证用于监控和选存。正式评测按阶段、权重和修订单独核对。</p>':''}
    <details><summary>档案身份与时间</summary>${facts([
      ['展示编号',entry.number],['内部编号',entry.experiment_id],['创建',entry.created_at||entry.date],
      ['最后修改',entry.updated_at],['来源目录',entry.result_path]])}</details>
    ${runs.map(run=>runDetails(entry,run,groupNames)).join('')||note('尚未归档运行；实验计划和关联任务不计入此处。')}
    ${entry.number&&runs.length?`<div class="evidence-eval">
      <button type="button" data-read-evidence>核对正式评测记录</button>
      <div data-evidence-results role="status"></div></div>`:''}
    <div data-workflow-reports></div>`;
}

export function evaluationEvidence(entry, runs, groupNames, records) {
  if(!records.length)return note('未找到本实验的独立评测修订。早期汇总表仍可在上方运行中下载。');
  const stages=new Map(runs.map(run=>[run.metadata.run_id,run]));
  return note('仅列各评测身份当前采用的修订。配对比较请在「分析与结论」核对场景、参考与训练条件。')+records.map(row=>{
    const i=row.identity;
    if(i.experiment!==entry.experiment_id)return note('评测与本实验不匹配，已跳过。',true);
    const run=stages.get(i.stage), s=run&&stats(run);
    const hash=i.weight_sha256;
    const checkpoints=run ? [run.metadata.checkpoint,...(s.checkpoint_snapshots||[]),
      {id:s.best_checkpoint_id,sha256:s.best_checkpoint_sha256},
      {id:s.latest_checkpoint_id,sha256:s.latest_checkpoint_sha256}] : [];
    const bound=run && isTraining(run) && row.checkpoint_id && /^[a-f0-9]{64}$/.test(hash) &&
      checkpoints.some(c=>c?.id===row.checkpoint_id && c.sha256===hash);
    const inactive=entry.status==='invalidated'||row.invalidation||run?.invalidation||
      ['failed','invalidated'].includes(run?.metadata.status)||(run?.display?.state||'active')!=='active'||(row.display?.state||'active')!=='active';
    const label=bound?runLabel(run,groupNames):'阶段或权重待核对';
    const split=({val:'验证集',train:'训练集',test:'测试集'})[i.split]||i.split||'划分未记录';
    const scope=`${split} · ${i.scene_ids?.length??'未知'} 场景 · 修订 ${row.revision}`;
    const timing=Object.entries(row.timing_status||{}).map(([name,key])=>
      [name+' 计时',timingLabels[key]||'待核对']);
    const variants={complete:'完整模型',append:'附加处理',replace:'替换处理',ablate:'消融'};
    return `<details class="evidence-run"><summary>${esc(label)}${inactive?' · 非活动或失效':''}
      <small>${esc(scope)} · ${esc(variants[row.semantic]||'处理方式待核对')} · ${esc(row.evaluation_id.slice(0,13))}</small></summary>
      ${facts([['评测 ID',row.evaluation_id],['评测运行',row.run_id],['训练阶段 ID',i.stage],
      ['检查点',row.checkpoint_id],['权重 SHA-256',hash],['评测协议',i.protocol],['数据版本',i.dataset],
      ['参考信号',i.reference],['通道',i.channel_ids?.join('、')],['场景首末编号',i.scene_ids?.length?
         i.scene_ids[0]+' / '+i.scene_ids.at(-1):null],...timing])}</details>`;
  }).join('');
}

export function bindEvidence(host, detail, groupNames) {
  const button=$('[data-read-evidence]',host);
  if(!button)return;
  const results=$('[data-evidence-results]',host);
  button.onclick=async()=>{
    const controller=new AbortController();
    const timer=setTimeout(()=>controller.abort(),30000);
    button.disabled=true;
    results.innerHTML=note('正在核对已归档的评测修订…');
    try{
      const {records}=await api('experiment-evaluations',{id:detail.experiment.experiment_id},{signal:controller.signal});
      if(host.isConnected)results.innerHTML=evaluationEvidence(detail.experiment,detail.runs,groupNames,records);
    }catch(error){
      if(host.isConnected)results.innerHTML=note('读取失败，可重新核对：'+(controller.signal.aborted?'等待超时':error.message),true);
    }finally{
      clearTimeout(timer);
      button.disabled=false;
      button.textContent='重新核对正式评测记录';
    }
  };
}
