const assert = require('node:assert/strict');
const test = require('node:test');

test('evaluation bars retain signed ranges, missing values and metric targets', async () => {
  const { metricBars } = await import('../src/zonepick/web/static/evaluations.js');
  const bar = (values, key = 'empty_power') =>
    metricBars(values.map((value, label) => ({ label, [key]: value })), key, row => row.label, key);

  assert.match(bar([1, 2]), /--zero:0%/);
  assert.match(bar([-1, -2]), /--zero:100%/);
  assert.match(bar([-1, 1]), /--zero:50%/);
  assert.match(bar([0, 0]), /0\.0000/);
  assert.match(bar([null, undefined]), /暂无有效数据/);
  assert.match(bar([1e-17]), /1\.000e-17/);
  assert.match(bar([-1e308, 1e308]), /--zero:50%/);
  assert.doesNotMatch(bar([-1e308, 1e308]), /NaN/);
  assert.match(bar([0.5], 'polarity_reversed'), /50%/);
  assert.match(bar([-1, 2], 'signed_gain'), /目标 1\.0000/);
});

test('gain choices match the actual file and display its registered training source', async () => {
  const { compatibleGainProfiles, profileChoices } = await import('../src/zonepick/web/static/calibration.js');
  const profile = (id,sha) => ({id,profile:{checkpoint_id:id+'.pt',train_scene_ids:['train-000000'],
    binding:{weight_sha256:sha,split_hash:'split',dataset:'small_v2',model:{name:'spatialnet_small'},
      channel_ids:['M0','M1']}}});
  const latest=profile('latest-config','latest-sha');
  const best=profile('best-config','best-sha');
  const context={sha:'latest-sha',dataset:'small_v2',mic:2,modelName:'spatialnet_small',splitHash:'split'};
  assert.deepEqual(compatibleGainProfiles([best,latest],context),[latest]);
  assert.deepEqual(compatibleGainProfiles([best,latest],{...context,splitHash:'other'}),[]);
  assert.deepEqual(compatibleGainProfiles([best,latest],context,{frozen:true}),[best,latest]);
  const models=[{id:'latest-config.pt',sha256:'latest-sha',experiment_number:'EXP-0011',
    group_name:'B组 · 增强重建约束',step:1000,role:'latest'}];
  assert.match(profileChoices([latest],models)[1][1],/EXP-0011.*B组.*1,000 步.*最新训练状态.*train-000000/);
});

test('metric display keeps zeros, missing states, unverified timing and gain targets distinct',async()=>{
  const {displayMetric,summaryMetric,metricInfo}=await import('../src/zonepick/web/static/evaluation-metrics.js');
  assert.equal(displayMetric('empty_power',0),'0.0000');
  assert.equal(displayMetric('empty_power',1e-11,3),'1.00e-11');
  assert.equal(displayMetric('clip_fraction',1e-12),'1.000e-10%');
  assert.equal(displayMetric('stoi',Infinity),'—');
  assert.equal(summaryMetric({rtf:1,timing_status:'cache_only'},'rtf'),'复用缓存，无完整计时');
  assert.equal(summaryMetric({stoi_failed:1},'stoi'),'计算失败（1）');
  assert.equal(summaryMetric({stoi_not_applicable:1},'stoi'),'不适用');
  assert.equal(summaryMetric({},'stoi'),'未评测');
  for(const key of ['target_gain','rms_ratio','signed_gain'])assert.equal(metricInfo(key).direction,'接近 1');
});
