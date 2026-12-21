/* 用隔离工作区完成 CPU 训练控制台的浏览器验收。 */
const assert = require('node:assert/strict');
const {spawn, spawnSync} = require('node:child_process');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const {once} = require('node:events');
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || 'playwright');

const project = path.resolve(__dirname, '..');
const scratch = fs.mkdtempSync(path.join(os.tmpdir(), 'zonepick-console-browser-'));
const python = process.env.ZONEPICK_TEST_PYTHON || 'python';
const env = {...process.env, PYTHONPATH:[path.join(project,'src'),path.join(project,'tests'),
    path.join(project,'data/cache/pytest-runtime')].join(':'), CUDA_VISIBLE_DEVICES:'',
    OMP_NUM_THREADS:'1', MKL_NUM_THREADS:'1', OPENBLAS_NUM_THREADS:'1'};
const server = `
from http.server import ThreadingHTTPServer
from pathlib import Path
import sys
from zonepick.web.server import build_handler
from zonepick.web.workbench import Workbench
from zonepick.workbench import devices
devices.inventory = lambda _project: []
root = Path(sys.argv[1])
wb = Workbench(root, root / "runs", lambda: {})
with ThreadingHTTPServer(("127.0.0.1", int(sys.argv[2])), build_handler(wb.runs, workbench=wb,
                          request_logging=False)) as http:
    print(http.server_port, flush=True)
    http.serve_forever()
`;
const services = [];
async function start(port=0) {
  const child = spawn(python,['-u','-c',server,scratch,String(port)],{env});
  services.push(child);
  child.stderr.on('data',data=>{if(process.env.ZONEPICK_BROWSER_DEBUG) console.error(String(data));});
  const [data] = await Promise.race([once(child.stdout,'data'), once(child,'exit').then(([code])=>{
    throw Error(`test server exited ${code}`);
  })]);
  const value=Number(String(data).trim());
  assert(value>0);
  return {process:child,port:value};
}
async function stop(service) {
  if(service.process.exitCode!==null||service.process.signalCode!==null)return;
  const finished=once(service.process,'exit');
  service.process.kill();
  await finished;
}

(async()=>{
  const setup=spawnSync(python,['-c','from pathlib import Path; import sys; from test_training_console import fixture_workbench; fixture_workbench(Path(sys.argv[1]))',scratch],{env,encoding:'utf8'});
  assert.equal(setup.status,0,setup.stderr);
  let service=await start();
  const browser=await chromium.launch({headless:true,args:['--no-sandbox','--disable-gpu','--disable-dev-shm-usage','--no-zygote']});
  try {
    const page=await browser.newPage({viewport:{width:1440,height:1000}});
    const errors=[];
    page.on('pageerror',error=>errors.push(error.message));
    page.on('dialog',dialog=>dialog.accept());
    const url=`http://127.0.0.1:${service.port}`;
    const waitText=async(selector,text)=>page.waitForFunction(
      ([selector,text])=>document.querySelector(selector)?.textContent.includes(text),[selector,text]);
    if(process.env.ZONEPICK_BROWSER_STORAGE_ONLY==='1'){
      const cache=path.join(scratch,'runs','web-v2-preview');
      fs.mkdirSync(cache,{recursive:true});
      const target=path.join(cache,'a'.repeat(64)+'.npy');
      fs.writeFileSync(target,Buffer.alloc(1024*1024));
      await page.goto(url+'/system');
      await page.locator('#inventory-run').click();
      await waitText('#inventory-results','1 M');
      await page.locator('#cache-preview').click();
      await waitText('#storage-message','没有需要清理');
      await page.locator('#cache-days').fill('0');
      await page.locator('#cache-preview').click();
      await page.locator('#cache-clean').waitFor();
      await page.locator('#cache-gib').fill('0.5');
      assert.equal(await page.locator('#cache-clean').count(),0);
      await page.locator('#cache-preview').click();
      await page.locator('#cache-clean').waitFor();
      fs.appendFileSync(target,'change');
      await page.locator('#cache-clean').click();
      await waitText('#storage-message','重新预览');
      assert(fs.existsSync(target));
      await page.locator('#cache-preview').click();
      await page.locator('#cache-clean').click();
      await waitText('#storage-message','已清理 1 个文件');
      await waitText('#inventory-results','全部可清理缓存 · 0 个文件');
      assert(!fs.existsSync(target));
      assert.deepEqual(errors,[]);
      console.log('PASS storage');
      return;
    }
    await page.goto(url+'/training');
    await page.locator('select[name=model_name]').selectOption('spatialnet_small');
    await page.locator('select[name=dataset]').selectOption('pilot_v2');
    await page.locator('select[name=mic_count]').selectOption('6');
    await page.locator('select[name=device]').selectOption('cpu');
    await page.locator('#train-advanced summary').first().click();
    await page.locator('input[name=crop_seconds]').fill('0.032');
    await page.locator('input[name=crop_seconds]').blur();
    await waitText('#train-effective','1587768');
    const sixPlan=JSON.parse(await page.locator('#train-effective').textContent());
    assert.deepEqual(sixPlan.array.channel_ids,['M0','M1','M2','M3','M4','M7']);
    assert.equal(sixPlan.array.reference,'M0');
    console.log('SpatialNet-small 6 MIC plan shows native parameter count, array and M0');
    if(process.env.ZONEPICK_BROWSER_PLAN_ONLY==='1')return;
    await page.locator('select[name=model_name]').selectOption('neural_baseline_v0',{timeout:10000}).catch(async error=>{
      console.error(await page.locator('body').innerText(),errors,
        await (await page.request.get(url+'/api/v2/training-settings')).text());
      throw error;
    });
    await page.locator('select[name=dataset]').selectOption('pilot_v2');
    await page.locator('select[name=mic_count]').selectOption('8');
    await page.locator('select[name=device]').selectOption('cpu');
    for(const [field,value] of Object.entries({steps:'50000',crop_seconds:'0.032',workers:'0',batch_size:'1',
        validation_interval:'25',validation_samples:'1',time_budget:'120'})){
      await page.locator(`input[name=${field}]`).fill(value);
      await page.locator(`input[name=${field}]`).blur();
    }
    await waitText('#train-plan','最多新增 50000 步');
    await page.locator('#start-train').click();
    await waitText('#train-message','已启动');
    await page.waitForFunction(()=>Number(document.querySelector('#job-detail progress')?.value)>0);
    const id=await page.locator('#job-select').inputValue();
    await page.reload();
    await waitText('#job-detail',id);
    await stop(service);
    service=await start(service.port);
    await page.reload();
    await waitText('#job-detail','运行中');
    await page.locator('#stop-job').click();
    await waitText('#job-detail','待归档');
    assert.equal(await page.locator('#job-select').inputValue(),id);
    assert.deepEqual(await (await page.request.get(url+'/api/experiments')).json(),[]);
    await page.locator('#job-logs summary').click();
    await waitText('#job-log','val_loss=');
    await page.locator('#save-job').click();
    await waitText('#save-size','当前选择');
    await page.locator('#save-dialog select[name=visibility]').selectOption('research');
    await page.locator('#confirm-save').click();
    await waitText('#job-detail','已归档');
    await page.getByRole('link',{name:'载入续训配置'}).click();
    await page.waitForFunction(()=>document.querySelector('select[name=resume]')?.value.endsWith('.latest.pt'));
    await page.locator('input[name=steps]').fill('2');
    await page.locator('input[name=steps]').blur();
    await waitText('#train-plan','最多新增 2 步');
    await page.locator('#start-train').click();
    await page.waitForFunction(id=>document.querySelector('#job-select')?.value!==id,id);
    await waitText('#job-detail','已归档');
    const resumed=await page.locator('#job-select').inputValue();
    await page.locator('#attach-job').click();
    await page.locator('input[name=artifact][value=latest]').check();
    await page.locator('#confirm-save').click();
    await page.locator('#save-dialog').waitFor({state:'hidden'});
    assert.equal((await (await page.request.get(url+'/api/experiments')).json()).length,1);
    const archive=await (await page.request.get(url+'/api/v2/experiment?id=EXP-0001')).json();
    assert.equal(archive.runs.length,2);
    await page.getByRole('link',{name:'验证场景试听'}).click();
    await page.locator('#run-inference').click();
    const output = page.locator('[data-track="estimate-FL"] canvas[data-ready]');
    await output.waitFor({state:'attached'});
    assert.equal((await page.request.get(new URL(await output.getAttribute('data-source'),url).href)).status(),200);
    await page.goto(url+'/experiments?id=EXP-0001&stage='+encodeURIComponent(resumed));
    const evaluation=page.locator('#experiment-eval');
    await page.waitForFunction(()=>document.querySelector('#experiment-eval select[name=snapshot]')?.value);
    await evaluation.getByText('新建评测',{exact:true}).click();
    await evaluation.locator('[data-eval-compact]').check();
    await evaluation.locator('[data-eval-form] input[name=limit]').fill('1');
    await evaluation.locator('select[name=metric_preset]').selectOption('basic');
    await evaluation.locator('[data-eval-run]').click();
    await evaluation.locator('[data-plan-submit]').click();
    await evaluation.locator('[data-history-plots]').getByText('MVDR',{exact:true}).waitFor();
    await page.goto(url+'/training');
    await page.waitForFunction(()=>document.querySelector('#job-select')?.options.length===2);
    await page.goto(url+'/experiments');
    await page.locator('#research-tags').click();
    await page.locator('#new-tag').fill('浏览器验收');
    await page.locator('[data-action=add]').click();
    await page.locator('#filter-tags option').first().waitFor({state:'attached'});
    await page.locator('#research-new').click();
    await page.locator('dialog input[name=title]').fill('B15 计划');
    await page.locator('dialog input[name=dataset]').fill('pilot_v2');
    await page.locator('dialog input[name=tags]').check();
    await page.locator('dialog select[name=model_name]').selectOption('neural_baseline_v0');
    await page.locator('dialog button.primary').click();
    await waitText('#experiment-detail','B15 计划');
    const owner=new URL(page.url()).searchParams.get('id');
    assert(owner.startsWith('R-'));
    await page.locator('#research-edit').click();
    await page.locator('dialog input[name=title]').fill('B15 已更新');
    await page.locator('dialog button.primary').click();
    await waitText('#experiment-detail','B15 已更新');
    await page.locator('#research-trash').click();
    await page.locator('[data-trash]').click();
    await page.getByRole('link',{name:'回收站',exact:true}).click();
    await waitText('#experiment-detail','B15 已更新');
    await page.locator('#research-restore').click();
    await page.getByRole('link',{name:'配置训练（未选组）',exact:true}).click();
    await page.waitForFunction(owner=>document.querySelector('select[name=experiment_id]')?.value===owner,owner);
    assert.equal(await page.locator('select[name=device]').inputValue(),'cpu');
    await page.goto(url+'/system');
    await page.locator('#inventory-run').click();
    await waitText('#inventory-results','模型检查点');
    await page.locator('#cache-days').fill('0');
    await page.locator('#cache-preview').click();
    await page.locator('#cache-clean').click();
    await waitText('#storage-message','已清理');
    assert.deepEqual(errors,[]);
    console.log('PASS CPU 训练、刷新与服务重启、停止、续训、首次保存、自动追加、试听、归属评测、缓存清理');
  } finally {
    await browser.close();
  }
})().catch(error=>{console.error(error);process.exitCode=1;}).finally(async()=>{
  await Promise.all(services.map(process=>stop({process})));
  // 验收失败时保留隔离证据，成功时按自动清理约定移除。
  if(process.exitCode)console.error(scratch);
  else fs.rmSync(scratch,{recursive:true,force:true});
});
