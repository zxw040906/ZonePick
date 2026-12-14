// Uses a preview-only service over the existing ZonePick catalog and datasets.
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || 'playwright');

const base = process.env.ZONEPICK_URL || 'http://127.0.0.1:8022';
const screenshots = process.env.ZONEPICK_SCREENSHOTS;

async function main() {
  const browser=await chromium.launch({headless:true,args:['--no-sandbox']});
  try {
    const page=await browser.newPage({viewport:{width:1440,height:980}});
    const errors=[];
    page.on('pageerror',error=>errors.push(error.message));
    const api=async (resource,params)=>{
      const answer=await page.request.get(`${base}/api/v2/${resource}`,{params});
      if(!answer.ok())throw Error(`${resource}: ${await answer.text()}`);
      return answer.json();
    };
    const {experiments}=await api('research');
    const exp=experiments.find(row=>row.number==='EXP-0012');
    const groups=await api('research-groups',{id:exp.experiment_id});
    const {jobs}=await api('tasks',{compact:1,history:1});
    const history=jobs.find(row=>row.kind==='train'&&row.status==='archived');
    assert.ok(history);
    assert.ok(jobs.every(row=>!row.resolved&&!row.progress?.scene_ids));
    let pendingModels;
    await page.route('**/api/v2/**',async route=>{
      const request=route.request(), target=new URL(request.url()).pathname;
      if(pendingModels&&target==='/api/v2/models'&&new URL(request.frame().url()).pathname==='/training')await pendingModels;
      if(request.method()==='GET'||target==='/api/v2/training-plan')return route.continue();
      throw Error(`Unexpected write ${target}`);
    });
    if(screenshots)await fs.mkdir(screenshots,{recursive:true});
    const capture=async name=>{if(screenshots)await page.screenshot({path:path.join(screenshots,`${name}.png`)});};
    await page.goto(base);
    const lead=page.locator('.overview-lead .exp-number');
    await lead.waitFor();
    assert.equal(await lead.textContent(),'EXP-0012');
    for(const group of groups.filter(row=>!row.archived)){
      const card=page.locator(`[data-overview-group="${group.id}"]`);
      assert.match(await card.innerText(),new RegExp(`${group.config.mic_count} MIC`));
    }
    await page.locator('#overview-tasks [data-open-tasks]').click();
    const center=page.getByRole('dialog',{name:'任务中心'});
    await center.locator('[data-task-status]').selectOption('all');
    await center.locator('[data-task-search]').fill(history.run_id);
    const record=center.locator(`[data-task-key="${history.run_id}"]`);
    await record.waitFor();
    await record.getByRole('button',{name:'查看日志'}).click();
    await page.waitForFunction(()=>{
      const log=document.querySelector('[data-task-logs] pre');
      return log?.textContent&&!log.textContent.includes('正在读取日志');
    });
    await capture('tasks-1440');
    await center.locator('[data-close]').click();
    await capture('overview-1440');

    const group=groups.find(row=>row.config.mic_count===6);
    await page.getByRole('link',{name:'打开实验组',exact:true}).click();
    const header=page.locator('.exp-header');
    await header.waitFor();
    assert.ok(await header.evaluate(node=>node.getBoundingClientRect().top>=document.querySelector('#topbar').getBoundingClientRect().bottom));
    await header.getByRole('button',{name:'选择实验组训练'}).click();
    let releaseModels;
    pendingModels=new Promise(resolve=>{releaseModels=resolve;});
    await page.locator('.exp-group-card').filter({hasText:group.name}).getByRole('link',{name:'配置训练',exact:true}).click();
    await page.locator('#train-loading').waitFor();
    assert.ok(await page.locator('#train-config').isHidden());
    releaseModels();pendingModels=null;
    await page.locator('#train-checks').getByText('已核对',{exact:true}).first().waitFor();
    assert.match(await page.locator('#train-checks').innerText(),/划分清单 SHA-256 [a-f0-9]{64}/);
    assert.equal(await page.locator('#train-advanced').getAttribute('open'),null);
    assert.ok(JSON.parse(await page.locator('#train-effective').textContent()).parameters===1587768);
    assert.match(await page.locator('#train-config > .notice').innerText(),/EXP-0012.*六麦基线.*6 MIC/);
    assert.equal(await page.locator('[name=steps]').inputValue(),String(group.config.steps));
    assert.equal(await page.locator('[name=lr]').inputValue(),String(group.config.lr));
    assert.equal(await page.locator('#job-scope').inputValue(),'context');
    assert.equal(await page.locator('#training-history-scope').inputValue(),'context');
    await page.locator('#train-check-heading').scrollIntoViewIfNeeded();
    await capture('training-6mic-1440');

    const detail=await api('datasets',{details:1});
    const dataset=detail.versions.find(row=>row.id===group.config.dataset);
    assert.ok(dataset.inventory.manifest.matches);
    assert.ok(detail.references[dataset.id].some(item=>item.id===exp.experiment_id&&item.groups.includes(group.name)));
    await page.goto(`${base}/datasets?id=${dataset.id}`);
    const card=page.locator(`#dataset-${dataset.id}`);
    await card.getByText('场景分布',{exact:true}).click();
    await card.locator('.dataset-distribution table').first().waitFor();
    await capture('dataset-1440');

    await page.setViewportSize({width:390,height:920});
    await page.emulateMedia({colorScheme:'dark'});
    await page.goto(base);
    await page.locator('.overview-lead').waitFor();
    await page.locator('#overview-tasks [data-open-tasks]').waitFor();
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth));
    await capture('overview-dark-390');
    await page.getByRole('link',{name:'打开实验组',exact:true}).click();
    await header.waitFor();
    await page.waitForFunction(()=>document.querySelector('.exp-header')?.getBoundingClientRect().top>=document.querySelector('#topbar').getBoundingClientRect().bottom);
    assert.match(await header.innerText(),/EXP-0012[\s\S]*计划中[\s\S]*6麦四区拾音基线/);
    await capture('exp0012-groups-dark-390');
    await page.goto(`${base}/experiments?id=${exp.experiment_id}&tab=groups`);
    await header.waitFor();
    await page.waitForFunction(()=>document.querySelector('.exp-header')?.getBoundingClientRect().top>=document.querySelector('#topbar').getBoundingClientRect().bottom);
    assert.deepEqual(errors,[]);
    console.log('PASS EXP-0012 真配置、原生六麦预检查、任务历史与日志、数据分布及引用');
  } finally {await browser.close();}
}

main().catch(error=>{console.error(error);process.exitCode=1;});
