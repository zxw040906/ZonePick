// Read-only smoke test against an already running workbench.
const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'playwright');
const assert=require('node:assert/strict');
(async()=>{
  const browser=await chromium.launch({args:['--no-sandbox','--no-proxy-server']});
  try{
    const page=await browser.newPage({colorScheme:'dark',reducedMotion:'reduce'});
    const errors=[];
    page.on('pageerror',error=>errors.push(error.message));
    page.setDefaultTimeout(10000);
    const base=process.env.ZONEPICK_URL||'http://127.0.0.1:8022';
    await page.goto(base);
    await page.waitForSelector('.overview-stats');
    const setting=key=>page.locator('html').getAttribute('data-'+key);
    assert.equal(await setting('theme'),'dark');
    await page.click('#look');
    await page.selectOption('#appearance','light');
    await page.check('#density');
    await page.selectOption('[name=accent]','teal');
    await page.keyboard.press('Escape');
    assert.equal(await page.evaluate(()=>document.activeElement.id),'look');
    await page.reload();
    assert.equal(await setting('theme'),'light');
    assert.equal(await setting('density'),'compact');
    assert.equal(await setting('accent'),'teal');
    await page.click('#rail-toggle');
    assert.equal(await setting('rail'),'closed');
    await page.keyboard.press('Control+k');
    await page.fill('#command-input','数据集管理');
    await page.keyboard.press('Enter');
    await page.waitForSelector('main .panel');
    assert.equal(new URL(page.url()).pathname,'/datasets');
    await page.click('#look');await page.click('#reset-look');
    assert.equal(await setting('theme'),'dark');
    await page.keyboard.press('Escape');
    await page.context().setOffline(true);
    await page.waitForSelector('#network');
    await page.context().setOffline(false);
    await page.waitForSelector('#network',{state:'hidden'});
    await page.route('**/api/v2/datasets',route=>route.fulfill({status:503,json:{error:'暂时无法连接'}}));
    await page.reload();
    await page.waitForSelector('#page-retry');
    await page.unroute('**/api/v2/datasets');
    await page.click('#page-retry');
    await page.waitForSelector('main .panel');
    assert.deepEqual(errors,[]);
    console.log('Shell smoke passed');
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
