// node tests/test_archive_evidence.cjs
const assert=require('node:assert/strict');
(async()=>{
  const {archivePanel,evaluationEvidence,runLabel}=await import('../src/zonepick/web/static/archive-evidence.js');
  const entry={experiment_id:'R-x',number:'EXP-0001'};
  const groups=new Map();
  const run={metadata:{run_id:'stage-ABCDEFGH',status:'failed',mic_counts:[6],
    evaluation_protocol:'neural-training-validation-v1',checkpoint:{id:'best.pt',sha256:'a'.repeat(64)}},
    'statistics.json':{latest_checkpoint_id:'latest.pt',latest_checkpoint_sha256:'b'.repeat(64)}};
  const identity={experiment:'R-x',stage:run.metadata.run_id,weight_sha256:'b'.repeat(64)};
  const row={evaluation_id:'EVAL-abc',identity,checkpoint_id:'latest.pt',revision:2,timing_status:{a:'cache_only'}};
  const render=(changes={})=>evaluationEvidence(entry,[run],groups,[{...row,...changes}]);
  assert.match(runLabel(run,groups),/6 麦 · 训练 · 步数未记录 · ABCDEFGH/);
  assert.match(archivePanel({experiment:entry,runs:[run]},groups),/失败/);
  assert.match(render(),/非活动或失效/);
  assert.match(render(),/复用缓存，无完整计时/);
  assert.doesNotMatch(render(),/阶段或权重待核对/);
  assert.match(render({checkpoint_id:'best.pt'}),/阶段或权重待核对/);
  assert.match(render({identity:{...identity,stage:'other'}}),/阶段或权重待核对/);
  assert.match(render({identity:{...identity,weight_sha256:'c'.repeat(64)}}),/阶段或权重待核对/);
  assert.match(render({identity:{...identity,experiment:'R-other'}}),/已跳过/);
  run.metadata.status='completed';
  run.display={state:'hidden'};
  assert.match(render(),/非活动或失效/);
  console.log('PASS 缺失数据、无组名、非活动记录、计时和评测身份校验');
})().catch(error=>{console.error(error);process.exitCode=1;});
