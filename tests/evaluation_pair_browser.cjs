// Read real checkpoints and verify the pair preview without starting a job.
const assert = require('node:assert/strict');
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const base = process.env.ZONEPICK_URL || 'http://127.0.0.1:8022';

async function main() {
  const browser = await chromium.launch({args:['--no-sandbox','--no-proxy-server']});
  try {
    const page = await browser.newPage({viewport:{width:760,height:940}});
    page.setDefaultTimeout(25000);
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.route('**/api/v2/**', route => {
      const path = new URL(route.request().url()).pathname;
      return route.request().method() === 'GET' || path.endsWith('/evaluation-preview')
        || path.endsWith('/inference-variants') ? route.continue() : route.abort();
    });
    const catalog = await (await page.request.get(base+'/api/v2/research')).json();
    const {experiment_id:id} = catalog.experiments.find(row => row.number === 'EXP-0012');
    await page.goto(`${base}/evaluations?id=${id}`);
    await page.locator('[data-eval-new] > summary').click();
    await page.locator('[data-eval-mode]').selectOption('groups');
    await page.locator('[data-eval-compact]').check();
    const groups = page.locator('[data-group-picks] input');
    await groups.nth(1).waitFor();
    assert.equal(await groups.count(), 2);
    await groups.nth(0).check();
    await groups.nth(1).check();
    await page.locator('[data-group-budget]').fill('120000');
    await page.locator('[data-batch-groups]').click();
    assert.equal(await page.locator('[data-batch-models] > li').count(), 2);

    const runPreview = async () => {
      const pending = page.waitForResponse(r => r.url().endsWith('/api/v2/evaluation-preview'));
      await page.locator('[data-batch-start]').click();
      const response = await pending;
      assert.equal(response.status(), 200);
      return response.json();
    };
    const blocked = await runPreview();
    assert.equal(blocked.can_submit, false);
    await page.getByRole('heading',{name:'阻止提交的条件'}).waitFor();
    assert.match(await page.locator('[data-plan-preview]').innerText(), /麦克风数量/);
    const variables = page.locator('[data-variable="mic_count"]').locator('xpath=ancestor::details[1]');
    await variables.locator(':scope > summary').click();
    await page.locator('[data-variable="mic_count"]').check();
    const allowed = await runPreview();
    assert.equal(allowed.can_submit, true);
    assert.deepEqual(allowed.items.map(item => item.step), [120000,120000]);
    assert.deepEqual(allowed.items.map(item => item.mic_count).sort(), [6,8]);
    assert.equal(allowed.controls.scene_ids.length, 12);
    await page.locator('[data-plan-submit]').waitFor();
    assert.match(await page.locator('[data-plan-preview]').innerText(), /训练监控/);
    assert.match(await page.locator('[data-plan-preview]').innerText(), /30 Epoch/);
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));

    const task = process.env.ZONEPICK_COMPARISON_TASK;
    if (task) {
      const button = page.locator(`[data-collection="${task}"][data-action="compare"]`);
      for (let attempt=0; attempt<2; attempt++) {
        if(attempt) await page.reload();
        await button.waitFor({state:'attached'});
        await page.locator('details').filter({has:page.locator('[data-comparison-sets]')}).locator(':scope > summary').filter({hasText:'对照分析'}).click();
        await button.locator('..').locator(':scope > summary').click();
        await button.click();
        const table = page.getByRole('region',{name:'对照指标表'});
        await table.waitFor();
        assert.match(await table.innerText(), /8 MIC/);
        assert.match(await table.innerText(), /6 MIC/);
        await page.getByText(/相对第一个方案的配对差值/).first().waitFor();
        const detail = await (await page.request.get(`${base}/api/v2/evaluation-collections?id=${id}&collection=${task}`)).json();
        assert.equal(detail.results.length,2);
        assert.equal(detail.comparisons.si_sdr_db['2−1'].scenes,12);
        for (const {result} of detail.results) {
          const range = await (await page.request.get(`${base}/api/v2/evaluation-rows?id=${id}&evaluation=${result.evaluation_id}&revision=${result.revision}&algorithm=spatialnet_small&zone=FL`)).json();
          assert.equal(range.total,12);
          assert.deepEqual(range.rows.map(row=>row.scene_id),allowed.controls.scene_ids);
        }
      }
    }
    assert.deepEqual(errors, []);
    console.log('PASS EXP-0012 真实对照预检、字段冲突、训练预算与配对显示');
  } finally {
    await browser.close();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
