// Read actual archived evaluations. Send writes only when launched against isolated workbench state.
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || 'playwright');

const host = process.env.ZONEPICK_URL || 'http://127.0.0.1:8022';
const imageDir = process.env.ZONEPICK_SCREENSHOTS;
async function main() {
  const browser=await chromium.launch({
    headless:true,args:['--no-sandbox'],...(process.env.CHROME_PATH?{executablePath:process.env.CHROME_PATH}:{}),
  });
  const page=await browser.newPage({viewport:{width:1440,height:960},acceptDownloads:true});
  const errors=[];
  page.on('pageerror',error=>errors.push(error.message));
  const waitForStats=()=>page.locator('[data-lab-status]').filter({hasText:'已读取'}).waitFor();
  const capture=async name=>{
    if(imageDir){
      await fs.mkdir(imageDir,{recursive:true});
      await page.screenshot({path:path.join(imageDir,name)});
    }
  };
  try{
    const catalog=await (await page.request.get(host+'/api/v2/research')).json();
    const exp=catalog.experiments.find(row=>row.number==='EXP-0011');
    assert.ok(exp);
    await page.route('**/api/v2/**',async route=>{
      const request=route.request(), pathname=new URL(request.url()).pathname;
      if(request.method()==='GET'||pathname.endsWith('/evaluation-analysis'))return route.continue();
      if(pathname.endsWith('/evaluation-analysis-state')&&process.env.ZONEPICK_ISOLATED_STATE==='1')return route.continue();
      return route.abort();
    });
    await page.goto(`${host}/experiments?id=${exp.experiment_id}&tab=analysis`);
    const lab=page.locator('.statistics-lab'), chart=lab.locator('[data-lab-chart]');
    await waitForStats();
    assert.match(await lab.locator('[data-lab-status]').textContent(),/已读取 1 项/);
    assert.equal(await chart.locator('svg').count(),1);
    await capture('phase6-1440-overview.png');

    const analyses=await (await page.request.get(host+'/api/v2/evaluation-analysis-sources',{params:{id:exp.experiment_id}})).json();
    const [collection]=Object.entries(analyses.collections).find(([,item])=>item.name.includes('B 组四种增益方案'));
    await lab.locator('[name="collection"]').selectOption(collection);
    await lab.locator('[data-lab-apply]').click();
    await waitForStats();
    assert.match(await lab.locator('[data-lab-status]').textContent(),/4 项评测 · 2,048 条/);
    assert.equal(await lab.locator('.lab-pair > .lab-table tbody tr').count(),3);
    assert.match(await lab.locator('.lab-pair').textContent(),/正式对照/);
    assert.match(await lab.locator('.lab-pair').textContent(),/Holm p/);

    await lab.locator('.lab-filter-panel summary').click();
    await lab.locator('[name="filterDimension"]').selectOption('zone');
    await lab.locator('[name="filterCategory"]').selectOption('FL');
    await lab.locator('[data-add-filter]').click();
    await lab.locator('[data-lab-apply]').click();
    await waitForStats();
    assert.match(await lab.locator('[data-lab-status]').textContent(),/512 条/);
    await lab.locator('[data-remove-filter="zone"]').click();
    await lab.locator('[data-lab-apply]').click();
    await waitForStats();

    for(const kind of ['line','box','histogram','scatter','heat','crosstalk','cdf','pareto']){
      await chart.locator('[name="chartType"]').selectOption(kind);
      await waitForStats();
      if(kind==='pareto')await chart.locator('[data-lab-figure]').waitFor();
      else assert.equal(await chart.locator('svg').count(),1,kind);
    }
    await chart.locator('[name="chartType"]').selectOption('crosstalk');
    await waitForStats();
    await chart.locator('svg').waitFor();
    assert.match(await chart.locator('[data-chart-description]').textContent(),/输出区/);
    await chart.scrollIntoViewIfNeeded();
    await capture('phase6-1440-crosstalk.png');
    await chart.locator('.lab-paper summary').click();
    const signatures={svg:'<svg',png:'\x89PNG',pdf:'%PDF',csv:'\xef\xbb\xbf',json:'{'};
    for(const [kind,signature] of Object.entries(signatures)){
      const [download]=await Promise.all([
        page.waitForEvent('download'),chart.locator(`[data-chart-export="${kind}"]`).click(),
      ]);
      assert.equal(await download.failure(),null);
      const file=await fs.readFile(await download.path());
      assert.ok(file.subarray(0,signature.length).equals(Buffer.from(signature,'latin1')),kind);
      if(kind==='json')assert.equal(JSON.parse(file).query.sources.length,4);
    }

    await chart.locator('[name="chartType"]').selectOption('waveform');
    await chart.locator('[data-signal-load]').click();
    await chart.locator('[data-figure-status]').filter({hasText:'16,000 Hz'}).waitFor();
    await chart.locator('[name="chartType"]').selectOption('spectrogram');
    await chart.locator('[data-signal-load]').click();
    await chart.locator('[data-lab-figure] svg image').waitFor();

    const failures=lab.locator('[data-lab-failures]');
    const links=failures.locator('a[data-case-link]');
    assert.ok(await links.count()>0);
    const scene=new URL(await links.first().getAttribute('href'),host);
    assert.equal(scene.searchParams.get('experiment'),exp.experiment_id);
    assert.match(scene.searchParams.get('scene'),/^val-/);
    assert.match(scene.searchParams.get('zone'),/^(FL|FR|RL|RR)$/);
    if(process.env.ZONEPICK_ISOLATED_STATE==='1'){
      await failures.locator('[data-case-edit]').first().click();
      await page.locator('dialog[open] [name="favorite"]').check();
      await page.locator('dialog[open] [name="note"]').fill('浏览器隔离测试备注');
      await page.locator('dialog[open] .primary').click();
      await lab.locator('[data-lab-status]').filter({hasText:'研究记录已保存'}).waitFor();
      await failures.locator('[name="caseScope"]').selectOption('favorite');
      await failures.getByText('浏览器隔离测试备注').waitFor();
      await lab.locator('[data-lab-save]').click();
      await page.locator('dialog[open] [name="name"]').fill('隔离方案');
      await page.locator('dialog[open] .primary').click();
      await lab.locator('[data-lab-status]').filter({hasText:'已保存「隔离方案」'}).waitFor();
    }

    for(const width of [760,390]){
      await page.setViewportSize({width,height:900});
      await page.evaluate(()=>{document.documentElement.dataset.theme='dark';});
      await lab.locator('.lab-header').scrollIntoViewIfNeeded();
      await capture(`phase6-${width}-dark.png`);
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
    }
    await links.first().click();
    await page.waitForURL(url=>url.pathname==='/scene'&&url.searchParams.get('scene')===scene.searchParams.get('scene'));
    await page.getByRole('heading',{name:'场景试听',exact:true}).waitFor();
    assert.deepEqual(errors,[]);
    console.log('Phase 6 browser verification passed');
  } finally { await browser.close(); }
}
main().catch(error=>{console.error(error);process.exitCode=1;});
