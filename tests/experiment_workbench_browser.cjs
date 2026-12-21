// Read the registered groups from a local workbench. Intercept saves in the browser.
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || 'playwright');

const base = process.env.ZONEPICK_URL || 'http://127.0.0.1:8022';
const screenshots = process.env.ZONEPICK_SCREENSHOTS;

async function main() {
  const browser = await chromium.launch({headless:true,args:['--no-sandbox']});
  try {
    const page = await browser.newPage({viewport:{width:1440,height:960}});
    const errors=[];
    page.on('pageerror',error=>errors.push(error.message));
    const get=async (route,params)=>{
      const response=await page.request.get(`${base}/api/v2/${route}`,{params});
      assert.ok(response.ok(),`${route}: ${response.status()}`);
      return response.json();
    };
    const catalog=await get('research');
    const {experiment_id:id}=catalog.experiments.find(row=>row.number==='EXP-0012');
    const groups=await get('research-groups',{id});
    const eight=groups.find(group=>group.config.mic_count===8&&group.role==='baseline');
    const six=groups.find(group=>group.config.mic_count===6&&group.role==='control');
    assert.deepEqual({...eight.config,mic_count:6},six.config);
    const writes=[];
    let releaseGroupResults;
    const groupResultsGate=new Promise(resolve=>{releaseGroupResults=resolve;});
    let groupResultsLoaded=false;
    await page.route('**/api/v2/research-group-results?*',async route=>{
      await groupResultsGate;
      const result=await route.fetch();
      await route.fulfill({response:result});
      groupResultsLoaded=true;
    },{times:1});
    await page.route('**/api/v2/**',async route=>{
      const request=route.request();
      if(new URL(request.url()).pathname==='/api/v2/research-group-results')return route.fallback();
      if(request.method()==='GET')return route.continue();
      writes.push({path:new URL(request.url()).pathname,payload:request.postDataJSON()});
      if(writes.at(-1).path==='/api/v2/research-groups') {
        const payload=writes.at(-1).payload;
        return route.fulfill({json:{...eight,id:'G-browser-isolated-copy',name:payload.name,role:payload.role,config:payload.config}});
      }
      return route.abort();
    });

    if(screenshots)await fs.mkdir(screenshots,{recursive:true});
    const capture=async name=>{if(screenshots)await page.screenshot({path:path.join(screenshots,name)});};
    const detail=page.locator('#experiment-detail');
    const tab=key=>page.locator(`#tab-${key}`);
    const currentTab=()=>new URL(page.url()).searchParams.get('tab');
    await page.goto(`${base}/experiments?id=${id}`);
    await detail.locator('.exp-number').waitFor();
    assert.equal(await detail.locator('.exp-number').textContent(),'EXP-0012');
    await page.getByRole('heading',{name:'研究假设'}).waitFor();
    assert.equal(currentTab(),'overview');
    await tab('overview').focus();
    await page.keyboard.press('ArrowRight');
    await page.locator('.exp-group-card').first().waitFor();
    assert.equal(currentTab(),'groups');
    assert.equal(await tab('groups').getAttribute('aria-selected'),'true');
    assert.equal(await page.locator('.exp-group-card').count(),groups.length);
    await page.locator('.exp-config-compare summary').click();
    const savedDiff=page.locator('[data-group-diff]');
    await savedDiff.getByText('1 项配置差异').waitFor();
    assert.deepEqual(await savedDiff.locator('td').allTextContents(),['麦克风数量','8 MIC','6 MIC']);
    await capture('after1440-exp0012-groups.png');

    await page.getByRole('button',{name:'表格',exact:true}).click();
    const grid=page.getByRole('region',{name:'实验组表格'});
    assert.equal(await grid.locator('tbody tr').count(),groups.length);
    // Complete the group readout while the copy dialog is still loading its configuration.
    await page.route('**/api/v2/training-settings',async route=>{
      releaseGroupResults();
      await page.waitForFunction(()=>Array.from(document.querySelectorAll('tbody tr')).some(row=>row.textContent.includes('12 场景')));
      await route.continue();
    },{times:1});
    await grid.locator('tbody tr').filter({hasText:eight.name}).getByRole('button',{name:'复制配置'}).click();
    const dialog=page.getByRole('dialog',{name:'复制实验组配置'});
    const draft=dialog.locator('[data-draft-diff]');
    await draft.getByText('配置一致').waitFor();
    assert.equal(groupResultsLoaded,true);
    await dialog.locator('[name="mic_count"]').selectOption('6');
    await dialog.locator('[name="role"]').selectOption('control');
    await dialog.locator('[name="name"]').fill('浏览器隔离六麦副本');
    assert.deepEqual(await draft.locator('td').allTextContents(),['麦克风数量','8 MIC','6 MIC']);
    await capture('after1440-exp0012-copy.png');
    await dialog.getByRole('button',{name:'保存',exact:true}).click();
    await page.getByRole('status').filter({hasText:'已保存「浏览器隔离六麦副本」'}).waitFor();
    assert.equal(writes.length,1);
    const submitted=writes[0].payload;
    assert.equal(submitted.action,'copy');
    assert.equal(submitted.id,eight.id);
    assert.equal(submitted.experiment_id,id);
    assert.equal(submitted.role,'control');
    assert.deepEqual(submitted.config,six.config);
    assert.equal(await page.locator('[data-group-base]').inputValue(),eight.id);
    assert.equal(await page.locator('[data-group-peer]').inputValue(),'G-browser-isolated-copy');

    await page.getByRole('button',{name:'新建实验组'}).click();
    const create=page.getByRole('dialog',{name:'新建实验组'});
    assert.equal(await create.locator('[name="mic_count"]').inputValue(),'6');
    await create.locator('[name="preset"]').selectOption('Small');
    assert.equal(await create.locator('[name="dataset"]').inputValue(),'small_v2');
    await page.keyboard.press('Escape');
    await create.waitFor({state:'detached'});

    await page.reload();
    await page.locator('.exp-group-card').first().waitFor();
    assert.equal(await page.locator('.exp-group-card').count(),groups.length);
    await tab('listening').click();
    for(const [group,mic] of [[eight,'8'],[six,'6']]) {
      const href=await detail.getByRole('link',{name:`${group.name} · ${mic} MIC`}).getAttribute('href');
      const selection=new URL(href,base);
      assert.equal(selection.pathname,'/scene');
      assert.equal(selection.searchParams.get('dataset'),group.config.dataset);
      assert.equal(selection.searchParams.get('scene'),'val-000000');
      assert.equal(selection.searchParams.get('mic'),mic);
    }
    await tab('files').click();
    await detail.getByText('档案身份与时间').waitFor();
    await page.goto(`${base}/evaluations?id=${id}`);
    await detail.getByText('评测工作台',{exact:true}).waitFor();
    assert.equal(await tab('eval').getAttribute('aria-selected'),'true');

    await page.goto(`${base}/experiments?id=${id}&tab=groups`);
    await page.locator('.exp-group-card').first().waitFor();
    for(const width of [760,390]) {
      await page.setViewportSize({width,height:940});
      await page.emulateMedia({colorScheme:'dark'});
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth));
      await capture(`after${width}-dark-exp0012-groups.png`);
    }
    assert.deepEqual(errors,[]);
    assert.deepEqual(await get('research-groups',{id}),groups);
    console.log('PASS EXP-0012 真实配置、键盘标签、历史路由、卡片/表格、复制差异及窄屏');
  } finally {
    await browser.close();
  }
}

main().catch(error=>{console.error(error);process.exitCode=1;});
