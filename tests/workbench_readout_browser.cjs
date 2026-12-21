// Chromium reads real Web assets; all HTTP responses are isolated fixtures, never a training backend.
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'playwright');
const assets=path.resolve(__dirname,'../src/zonepick/web/static');
const capture=process.env.ZONEPICK_SCREENSHOTS;
const config={model_name:'spatialnet_small',dataset:'small_v2',mic_count:6,lr:.0001,steps:119000};
const job={kind:'train',run_id:'trial-1000',config,status:'running',progress:{
  step:1000,target_step:120000,epoch:.25,lr:.0001,loss:-1.35,validation_loss:-.512,
  val_si_sdr_db:8.12,val_si_sdri_db:11.1,val_empty_power:1.96e-8,speed:2.5,eta:47600,device:'cpu'
}};
const evaluation={kind:'evaluate',run_id:'inspect',status:'pending',config,result:{run:'inspect'}};
const experiment_id='R-12';
const series=[6,8].map(mic=>({
  model:config.model_name,dataset:config.dataset,visibility:'research',id:'series-'+mic,
  mic_count:mic,step:1000,epoch:0,number:1,
  stages:[{experiment_id,run_id:'archive-'+mic,number:1,start_step:0,end_step:1000,steps_per_epoch:4000,config}],
  history:[{split:'val',run_id:'archive-'+mic,step:1000,empty_power:7.498e-7,loss:1.2}]
}));
const responses={
  'training-settings':{datasets:[{id:'small_v2'}],models:{spatialnet_small:[6,8]},gpus:[],presets:{Pilot:config},
    resumes:[],components:{spatial:{},optimizer_parameters:{},losses:{},optimizers:{},schedulers:{exponential:'指数'}}},
  'training-plan':{config,initial_step:0,planned_steps:119000,train_scenes:8000,samples:238000,
    steps_per_epoch:4000,dataset_bytes:7e9,command:'demo',checks:[{state:'verified',detail:'校验示例'}]},
  'training-series':series,models:[],'research-groups':[],
  research:{experiments:[{experiment_id,number:'EXP-0012',title:'少麦对照',evaluation_protocol:'neural-training'}],tags:{}},
  experiment:{runs:[6,8].map(mic=>({metadata:{run_id:'archive-'+mic,mic_counts:[mic],training_steps:1000,environment:{}},history:[]}))},tasks:{jobs:[]},datasets:{versions:[]},
  'evaluation-summary':[1.96e-8,7.498e-7,2.737e-6,0,null].map((v,i)=>({
    algorithm:'算法 '+i,empty_power:v,si_sdr_db:3.75,si_sdri_db:12.94,rtf:.0123,timing_status:i?'measured':'cache_only'
  })),
  system:{gpu:[],training:{...job.progress,run_id:job.run_id,model:config.model_name,dataset:config.dataset}}
};
(async()=>{
  const browser=await chromium.launch({headless:true,...(process.env.CHROMIUM_PATH?{executablePath:process.env.CHROMIUM_PATH}:{})});
  try{
    const page=await browser.newPage({viewport:{width:1440,height:940}});
    page.setDefaultTimeout(15000);
    const errors=[];
    page.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});
    let fail=false;
    await page.route('**/*',route=>{
      const req=route.request(),url=new URL(req.url()),key=url.pathname.split('/').at(-1);
      if(url.pathname==='/training')return route.fulfill({path:path.join(assets,'app.html')});
      if(url.pathname.startsWith('/static/'))return route.fulfill({path:path.join(assets,key)});
      if(req.method()!=='GET'&&key!=='training-plan'){errors.push(key);return route.abort()}
      if(key==='training-runs')return route.fulfill({json:{runs:[job,evaluation],selected:url.searchParams.get('selected')==='inspect'?evaluation:job}});
      if(fail&&key==='evaluation-summary')return route.fulfill({status:503,json:{error:'读取失败'}});
      if(!Object.hasOwn(responses,key)){errors.push(key);return route.abort()}
      return route.fulfill({json:responses[key]});
    });
    if(capture)fs.mkdirSync(capture,{recursive:true});
    const shot=async name=>{if(capture)await page.screenshot({path:path.join(capture,name+'.png')})};
    await page.goto('http://127.0.0.1/training');
    await page.waitForSelector('#job-detail progress');
    assert.match(await page.locator('#job-detail').innerText(),/训练损失/);
    assert.match(await page.locator('#job-detail').innerText(),/1.96e-8/);
    assert.match(await page.locator('#train-plan').innerText(),/29.75 轮/);
    assert.match(await page.locator('#series-detail').innerText(),/约 0.25 轮/);
    assert.match(await page.locator('#series-detail').innerText(),/7.50e-7/);
    assert.match(await page.locator('#series-detail').textContent(),/×10\^-7/);
    assert.deepEqual(await page.locator('#series-select option').evaluateAll(a=>a.map(el=>el.textContent.slice(0,5))),['6 MIC','8 MIC']);
    await shot('training');
    await page.click('[data-train-jump="job-select"]');
    assert.equal(await page.evaluate(()=>document.activeElement.id),'job-select');
    await page.locator('#job-select').evaluate(el=>el.scrollIntoView({block:'center'}));
    await shot('monitor');
    for(const width of [390,320]){
      await page.setViewportSize({width,height:844});
      await page.emulateMedia({colorScheme:'dark'});
      await page.locator('#job-select').evaluate(el=>el.scrollIntoView({block:'center'}));
      await page.waitForFunction(()=>document.documentElement.dataset.theme==='dark');
      await page.evaluate(()=>Promise.all(document.getAnimations().filter(animation=>animation instanceof CSSTransition).map(a=>a.finished.catch(()=>{}))));
      await shot('monitor-'+width);
      assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),width);
    }
    fail=true;
    await page.selectOption('#job-select','inspect');
    await page.waitForFunction(()=>document.querySelector('#job-message').textContent.includes('读取失败'));
    assert.equal(await page.locator('#job-result').innerText(),'');
    fail=false;
    await page.click('#job-refresh');
    await page.waitForSelector('#job-result tbody');
    assert.deepEqual(await page.locator('#job-result tbody td:nth-child(4)').allTextContents(),
      ['1.96e-8','7.50e-7','2.74e-6','0','—']);
    assert.match(await page.locator('#job-result').innerText(),/复用缓存，无完整计时/);
    await page.goto('http://127.0.0.1/training?experiment=R-12&run=archive-6');
    await page.waitForFunction(()=>document.querySelector('#job-detail')?.innerText.includes('未找到该本地任务'));
    await page.waitForFunction(()=>document.querySelector('#training-run')?.value==='archive-6' &&
      document.querySelector('#series-select')?.value==='series-6');
    assert.equal(await page.locator('#stop-job').count(),0);
    assert.equal(await page.inputValue('#training-experiment'),'R-12');
    assert.equal(await page.inputValue('#training-run'),'archive-6');
    assert.equal(await page.inputValue('#series-select'),'series-6');
    await page.selectOption('#series-select','series-8');
    await page.click('#series-refresh');
    assert.equal(await page.inputValue('#series-select'),'series-8');
    assert.deepEqual(errors,[]);
    console.log('训练预检、曲线与深链、低功率、计时来源、503 重试及窄屏通过');
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
