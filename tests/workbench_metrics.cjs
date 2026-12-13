// Read-only archive verification. Select a registered evaluation, compare raw API values.
const assert=require('node:assert/strict');
const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'playwright');
(async()=>{
  const browser=await chromium.launch({args:['--no-sandbox','--no-proxy-server']});
  try{
    const base=process.env.ZONEPICK_URL||'http://127.0.0.1:8022';
    const page=await browser.newPage({permissions:['clipboard-read','clipboard-write'],viewport:{width:1440,height:940}});
    const errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    page.setDefaultTimeout(15000);
    const data=await (await page.request.get(base+'/api/v2/research')).json();
    const id=data.experiments.find(item=>item.number==='EXP-0011').experiment_id;
    await page.goto(base+'/evaluations?id='+id);
    await page.waitForSelector('[data-core] button:enabled');
    const card=page.locator('[data-core] [data-key]:enabled').first();
    await card.click();
    assert.equal(await page.evaluate(()=>navigator.clipboard.readText()),await card.getAttribute('title'));
    const fetchRows=()=>page.waitForResponse(r=>r.url().includes('/api/v2/evaluation-rows?'));
    const pending=fetchRows();
    await page.locator('details:has(> [data-eval-rows]) > summary').click();
    const raw=await (await pending).json();
    assert.ok(raw.rows.length);
    await page.click('[data-page-copy]');
    assert.deepEqual(JSON.parse(await page.evaluate(()=>navigator.clipboard.readText())),raw.rows);
    const sorted=fetchRows();
    await page.selectOption('[data-row-filter][name=sort]','si_sdri_db');
    const scores=(await (await sorted).json()).rows.map(r=>r.si_sdri_db).filter(v=>v!=null);
    assert.ok(scores.length);
    assert.deepEqual(scores,[...scores].sort((a,b)=>a-b));
    const filtered=fetchRows();
    await page.selectOption('[data-row-filter][name=zone]','FL');
    const result=await (await filtered).json();
    assert.ok(result.rows.length&&result.rows.every(r=>r.zone==='FL'));
    await page.waitForFunction(total=>document.querySelector('[data-eval-rows]').innerText.includes(total+' 行'),result.total);
    if(process.env.ZONEPICK_SCREENSHOTS)await page.screenshot({path:process.env.ZONEPICK_SCREENSHOTS+'/metrics.png'});
    assert.deepEqual(errors,[]);
    console.log(raw.total,'archive rows,',result.total,'FL rows, raw JSON and ordering verified');
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
