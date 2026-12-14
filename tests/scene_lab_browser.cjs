const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const os=require('node:os');
const {spawn}=require('node:child_process');
const {once}=require('node:events');
const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'playwright');

const root=path.resolve(__dirname,'..');
const script=`
from http.server import ThreadingHTTPServer
from pathlib import Path
import sys
from zonepick.application.datasets import dataset_paths
from zonepick.web.server import build_handler
from zonepick.web.workbench import Workbench
from zonepick.workbench import devices
devices.inventory = lambda _project: []
wb = Workbench(Path.cwd(), Path(sys.argv[1]), dataset_paths)
with ThreadingHTTPServer(("127.0.0.1", 0), build_handler(wb.runs, workbench=wb, request_logging=False)) as server:
    print(server.server_port, flush=True)
    server.serve_forever()
`;
async function isolate(scratch){
  const child=spawn(process.env.ZONEPICK_TEST_PYTHON||'python',['-u','-c',script,scratch],{
    cwd:root,env:{...process.env,PYTHONPATH:path.join(root,'src'),CUDA_VISIBLE_DEVICES:'',OMP_NUM_THREADS:'1',MKL_NUM_THREADS:'1',OPENBLAS_NUM_THREADS:'1'},
  });
  child.stderr.pipe(process.stderr);
  const [port]=await Promise.race([
    once(child.stdout,'data'),once(child,'exit').then(([code])=>{throw Error(`隔离工作台退出 ${code}`);}),
  ]);
  return {child,base:`http://127.0.0.1:${Number(String(port).trim())}`};
}
const screenshots=process.env.ZONEPICK_SCREENSHOTS||'runs/scene-lab-acceptance';
const render=process.env.ZONEPICK_BROWSER_RENDER==='1';
const scene={dataset:'pilot_v2',split:'val',scene:'val-000000',mic:8,algorithm:'identity',checkpoint:''};

(async()=>{
  fs.mkdirSync(screenshots,{recursive:true});
  const scratch=fs.mkdtempSync(path.join(os.tmpdir(),'zonepick-lab-browser-'));
  let browser,service;
  try {
    service=await isolate(scratch);
    const {base}=service;
    browser=await chromium.launch({headless:true,args:['--no-sandbox']});
    const page=await browser.newPage({viewport:{width:1440,height:900}});
    const errors=[],posts=[];
    page.on('pageerror',error=>errors.push(error.message));
    page.on('request',request=>{if(request.method()==='POST')posts.push(new URL(request.url()).pathname);});
    const get=async(route,params)=>{
      const response=await page.request.get(base+'/api/v2/'+route+(params?'?'+new URLSearchParams(params):''));
      assert.ok(response.ok(),await response.text());return response.json();
    };
    const post=async(route,data)=>{
      const response=await page.request.post(base+'/api/v2/'+route,{data});
      assert.ok(response.ok(),await response.text());return response.json();
    };
    async function waitTask(task){
      for (let attempt=0;attempt<140;attempt++) {
        const row=await get('action-status',{id:task});
        if (row.status==='completed') return row.result;
        if (row.status==='failed') throw Error(row.error);
        await new Promise(resolve=>setTimeout(resolve,250));
      }
      throw Error('CPU 任务超时');
    }
    async function prepare(algorithm){
      const {task}=await post('scene',{...scene,algorithm,background:true});
      return waitTask(task);
    }
    if (render) await Promise.all(['identity','das'].map(prepare));
    await page.goto(base+'/presentation?'+new URLSearchParams({...scene,baseline_algorithm:'das'}));
    await page.locator('.presentation-cabin svg').waitFor();
    assert.equal(await page.locator('#sidebar').isVisible(),false);
    await page.locator('.presentation [data-track="mixture"] canvas[data-ready]').waitFor();
    await page.locator('[data-edit]').click();
    await page.locator('[data-name]').fill('实际场景 · 两个条目');
    await page.locator('[data-edit-slide="0"] input[value="signed_gain"]').check();
    await page.locator('[data-add]').click();
    await page.locator('[data-edit-slide="1"] [name=scene]').fill('val-000001');
    await page.locator('[data-edit-slide="1"] [name=scene]').blur();
    await page.locator('[data-edit-slide="1"] [data-shift="-1"]').click();
    await page.locator('[data-save]').click();
    await page.locator('.presentation-title h2').getByText('实际场景 · 两个条目').waitFor();
    assert.match(await page.locator('.presentation-title p').innerText(),/val-000001/);
    await page.reload();
    await page.locator('.presentation-title').waitFor();
    assert.match(await page.locator('.presentation-title p').innerText(),/val-000001/);
    await page.locator('[data-next]').click();
    await page.waitForFunction(()=>document.querySelector('.presentation-title p')?.textContent.includes('val-000000'));
    if (render) {
      assert.equal(await page.locator('[data-output] option').count(),3);
      assert.match(await page.locator('.presentation-metrics').innerText(),/有符号投影/);
    }
    await page.locator('[data-fullscreen]').click();
    await page.waitForFunction(()=>document.fullscreenElement?.classList.contains('presentation'));
    await page.locator('[data-track=mixture] [data-track-action=play]').click();
    await page.waitForFunction(()=>document.querySelector('[data-slide]')?.dataset.studioRunning==='true');
    await page.waitForFunction(()=>document.querySelector('[data-slide] [data-studio-position]')?.value>.1);
    assert.ok(await page.locator('.presentation [data-track=RR]').evaluate(target=>target.getBoundingClientRect().bottom<=innerHeight));
    await page.screenshot({path:path.join(screenshots,'presentation-fullscreen.png')});
    await page.locator('[data-fullscreen]').click();
    await page.waitForFunction(()=>!document.fullscreenElement);
    assert.deepEqual(posts,[],'演示只读取已有数据');
    await page.getByRole('link',{name:'返回场景试听'}).click();
    await page.locator('nav a[href="/scene-lab"]').click();
    await page.locator('#lab-form').waitFor();
    assert.match(await page.locator('#lab-open-scene').getAttribute('href'),/\/scene\?/);
    await page.locator('#lab-form input[name=name]').fill('Phase 7 实景验收');
    await page.locator('#lab-form input[name=seconds]').fill('0.8');
    await page.locator('#lab-form input[name=batch]').fill('2');
    await page.locator('#lab-form select[name=noise]').selectOption('white');
    await page.locator('[data-model="1"] [name=model_mic]').selectOption('2');
    await page.locator('[data-model="1"] [name=model_key]').selectOption('das');
    await page.locator('[data-lab-preview]').click();
    await page.getByText('探索参数核对通过。').waitFor();
    await page.locator('[data-lab-save]').click();
    await page.getByText('模板已保存在本机。').waitFor();
    if (render) {
      const runRows=await get('scene-lab-records');
      const id=runRows.templates.find(row=>row.name==='Phase 7 实景验收').id;
      await page.reload();
      assert.equal(new URL(page.url()).pathname,'/scene-lab');
      await page.locator('[data-template]').selectOption(id);
      assert.equal(await page.locator('#lab-form input[name=batch]').inputValue(),'2');
      assert.equal(await page.locator('[data-model="1"] [name=model_mic]').inputValue(),'2');
      await page.locator('[data-lab-replay]').click();
      await page.locator('#lab-event option').nth(1).waitFor({state:'attached',timeout:60000});
      const run=(await get('scene-lab-records')).runs.find(row=>row.name==='Phase 7 实景验收');
      const detail=await get('scene-lab-result',{id:run.id});
      assert.equal(detail.events.length,2);
      assert.equal(detail.events[1].seed,43);
      assert.equal(detail.events[0].models.length,2);
      for(const event of detail.events){
        assert.equal(event.rir.backend,'shoebox');
        assert.ok(Math.abs(event.noise.measured_snr_db-10)<1e-6);
        assert.deepEqual(event.models[1].model.channel_ids,['M9','M8']);
        assert.equal(event.models[1].model.baseline_native_channel,'M9');
        assert.equal(event.models[1].model.baseline_reference_channel,'M0');
        assert.equal(event.models[1].zones.length,4);
      }
      await page.locator('#lab-event').selectOption('1');
      await page.locator('[data-lab-model]').selectOption('1');
      await page.locator('#lab-outcome [data-track=FL] canvas[data-ready]').waitFor();
      await page.locator('#lab-outcome [data-track=FL] [data-track-action=play]').click();
      await page.waitForFunction(()=>document.querySelector('#lab-event-data')?.dataset.studioRunning==='true');
      await page.getByText('模型分区结果',{exact:true}).click();
      assert.match(await page.locator('#lab-outcome').innerText(),/M9 混合按公开代表点时延对齐至物理 M0/);
      await page.getByText('信号分析',{exact:true}).click();
      await page.locator('#lab-outcome [data-analysis-kind]').selectOption('overlay');
      await page.locator('#lab-outcome [data-lab-analysis] canvas[data-ready]').waitFor();
      await page.screenshot({path:path.join(screenshots,'scene-lab-1440.png'),fullPage:true});
      const models=await get('models');
      const trained=models.find(model=>model.model==='spatialnet_small'&&model.exists&&!model.integrity_error&&model.mic_count===8);
      if(trained) {
        const presets=await get('scene-lab-catalog');
        const noise=presets.noise.includes('ambient')?'ambient':'white';
        const neural=await post('scene-lab-run',{...detail.plan.spec,name:'真实训练检查点与环境噪声',
          batch:1,noise,models:[{algorithm:trained.model,mic:trained.mic_count,checkpoint:trained.id,sha256:trained.sha256}]});
        const done=await waitTask(neural.task);
        const details=await get('scene-lab-result',{id:done.id});
        const first=details.events[0];
        assert.equal(first.noise.kind,noise);
        assert.equal(first.models[0].model.sha256,trained.sha256);
        assert.ok(first.models[0].zones,first.models[0].failure);
        console.log(`真实检查点 ${trained.id} · ${noise} · CPU 四区输出通过`);
      }
    }
    await page.setViewportSize({width:760,height:900});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
    await page.screenshot({path:path.join(screenshots,'scene-lab-760.png'),fullPage:true});
    await page.goto(base+'/presentation');
    await page.locator('.presentation-cabin svg').waitFor();
    await page.emulateMedia({colorScheme:'dark'});
    await page.setViewportSize({width:390,height:780});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
    await page.screenshot({path:path.join(screenshots,'presentation-390-dark.png'),fullPage:true});
    assert.deepEqual(errors,[]);
    console.log('全屏演示、顺序恢复、模板复现、真实鞋盒场景、8/2 MIC 双模型、试听及分析通过');
  } finally {
    await browser?.close();
    if(service && service.child.exitCode===null && service.child.signalCode===null) {
      const stopped=once(service.child,'exit');
      service.child.kill();
      await stopped;
    }
    fs.rmSync(scratch,{recursive:true,force:true});
  }
})().catch(error=>{console.error(error);process.exitCode=1;});
