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
