// 指向使用公开仓库原始归档、临时空运行目录的工作台。浏览器拒绝所有写请求。
const assert=require('node:assert/strict');
const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'playwright');
const base=process.env.ZONEPICK_URL||'http://127.0.0.1:8022';

(async()=>{
  const browser=await chromium.launch({executablePath:process.env.ZONEPICK_CHROMIUM,
    args:['--no-sandbox','--no-proxy-server']});
  try{
    for(const width of [1440,390]){
      const errors=[],writes=[];
      const page=await browser.newPage({viewport:{width,height:915},colorScheme:width<600?'dark':'light'});
      page.setDefaultTimeout(15000);
      page.on('pageerror',error=>errors.push(error.message));
      await page.route('**/api/v2/**',route=>{
        if(route.request().method()==='GET')return route.continue();
        writes.push(route.request().url());return route.abort();
      });
      const catalog=await (await page.request.get(base+'/api/v2/research')).json();
      const id=n=>catalog.experiments.find(row=>row.number===n).experiment_id;
      const archive=page.locator('#experiment-files');
      await page.goto(base+'/experiments?tab=files&id='+id('EXP-0012'));
      await archive.waitFor();
      if(!(await page.locator('#filter-id').isVisible())) await page.locator('#toggle-catalog').click();
      await page.locator('#filter-id').fill('6 麦四区拾音基线');
      assert.equal(await page.locator('#experiment-list .experiment-card').count(),1);
      assert.equal(await archive.locator(':scope > .evidence-run').count(),2);
      for(const count of [6,8]){
        const run=archive.locator(':scope > .evidence-run').filter({hasText:count+' 麦'});
        await run.locator(':scope > summary').click();
        assert.match(await run.innerText(),/0 → 1000 步/);
        assert.match(await run.innerText(),/0\.0001/);
        assert.match(await run.innerText(),/training_history\.csv/);
        const link=run.locator('a[download]').filter({hasText:'实际配置'});
        const config=await (await page.request.get(new URL(await link.getAttribute('href'),base).href)).json();
        assert.equal(config.architecture.mic_count,count);
        assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
        if(process.env.ZONEPICK_SCREENSHOTS && count===6)
          await archive.screenshot({path:process.env.ZONEPICK_SCREENSHOTS+'/archive-'+width+'.png'});
        assert.doesNotMatch(await run.innerText(),/SHA-256/);
        await run.getByText('复现标识').click();
        assert.match(await run.innerText(),/验证最优 SHA-256/);
        assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
        const url=new URL(await run.locator('a[data-nav]').getAttribute('href'),base);
        assert.equal(url.searchParams.get('experiment'),id('EXP-0012'));
        assert.match(url.searchParams.get('run'),new RegExp(count+'MIC'));
        await run.locator(':scope > summary').click();
      }
      const load=archive.locator('[data-read-evidence]');
      const results=archive.locator('[data-evidence-results]');
      await page.route('**/api/v2/experiment-evaluations?*',url=>url.fulfill({status:503,json:{error:'服务暂不可用'}}),{times:1});
      await load.click();
      await results.getByText(/读取失败/).waitFor();
      await load.click();
      await results.locator('.evidence-run').first().waitFor();
      assert.equal(await results.locator('.evidence-run').count(),2);
      for(const count of [6,8]){
        const evaluation=results.locator('.evidence-run').filter({hasText:`${count} 麦`});
        await evaluation.locator('summary').click();
        assert.match(await evaluation.innerText(),/验证集 · 12 场景 · 修订 1/);
        assert.match(await evaluation.innerText(),/physical-M0-reverberant-v1/);
        assert.match(await evaluation.innerText(),/val-000000 \/ val-000011/);
      }
      await page.route('**/api/v2/experiment-evaluations?*',route=>route.fulfill({json:{records:[]}}),{times:1});
      await load.click();
      await results.getByText(/未找到本实验的独立评测修订/).waitFor();
      await page.goto(base+'/experiments?tab=files&id='+id('EXP-0011'));
      await load.click();
      await results.locator('.evidence-run').first().waitFor();
      const real=await (await page.request.get(base+'/api/v2/experiment-evaluations?id='+id('EXP-0011'))).json();
      assert.equal(await results.locator('.evidence-run').count(),real.records.length);
      assert.match(await results.textContent(),/仅记录后处理/);
      assert.doesNotMatch(await results.textContent(),/阶段或权重待核对/);
      await results.locator('summary').first().click();
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
      assert.deepEqual(errors,[]);
      assert.deepEqual(writes,[]);
      console.log('PASS',width,'档案筛选、真实配置及检查点、缺失与重试、评测修订数',real.records.length);
      await page.close();
    }
  }finally{await browser.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
