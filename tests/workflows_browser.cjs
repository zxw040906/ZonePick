// Actual CPU training and evaluation inside an automatically cleaned workbench.
const assert=require('node:assert/strict');
const {spawn,spawnSync}=require('node:child_process');
const fs=require('node:fs');
const os=require('node:os');
const path=require('node:path');
const {once}=require('node:events');
const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'playwright');

const project=path.resolve(__dirname,'..');
const scratch=fs.mkdtempSync(path.join(os.tmpdir(),'zonepick-workflows-browser-'));
const python=process.env.ZONEPICK_TEST_PYTHON||'python';
const env={...process.env,PYTHONPATH:[path.join(project,'src'),path.join(project,'tests'),path.join(project,'data/cache/pytest-runtime')].join(':'),
  CUDA_VISIBLE_DEVICES:'',OMP_NUM_THREADS:'1',MKL_NUM_THREADS:'1',OPENBLAS_NUM_THREADS:'1'};
const setup=`
from pathlib import Path
import sys
from test_training_console import fixture_workbench
from zonepick.workbench.groups import Groups
wb=fixture_workbench(Path(sys.argv[1]))
owner=wb.jobs.research().mutate(dict(action='create', fields=dict(title='隔离流程浏览器验证')))['id']
Groups(wb.jobs).mutate(dict(action='create',experiment_id=owner,name='CPU 基线',role='baseline',
    config=dict(dataset='pilot_v2',device='cpu',steps=1,batch_size=1,crop_seconds=.032,validation_samples=1,validation_interval=1)))
print(owner)
`;
const server=`
from http.server import ThreadingHTTPServer
from pathlib import Path
import sys
from zonepick.web.server import build_handler
from zonepick.web.workbench import Workbench
from zonepick.workbench import devices
devices.inventory=lambda _: []
root=Path(sys.argv[1]); wb=Workbench(root,root/'runs',lambda: {})
with ThreadingHTTPServer(('127.0.0.1',int(sys.argv[2])),build_handler(wb.runs,workbench=wb,request_logging=False)) as http:
    print(http.server_port,flush=True)
    http.serve_forever()
`;
let service;
async function start(port=0) {
  service=spawn(python,['-u','-c',server,scratch,String(port)],{env});
  if(process.env.ZONEPICK_BROWSER_DEBUG)service.stderr.on('data',data=>console.error(String(data)));
  const [item]=await Promise.race([once(service.stdout,'data'),once(service,'exit').then(([code])=>{throw Error(`fixture server ${code}`);})]);
  return Number(String(item).trim());
}
async function stop() {
  if(!service||service.exitCode!==null||service.signalCode!==null)return;
  const exited=once(service,'exit');service.kill();await exited;
}

async function main() {
  const built=spawnSync(python,['-c',setup,scratch],{env,encoding:'utf8'});
  assert.equal(built.status,0,built.stderr);
  const id=built.stdout.trim();
  const port=await start(), base=`http://127.0.0.1:${port}`;
  const browser=await chromium.launch({headless:true,args:['--no-sandbox']});
  try {
    const page=await browser.newPage({viewport:{width:1440,height:940}});
    const errors=[];
    page.on('pageerror',error=>errors.push(error.message));
    const read=async(route,params)=>{
      const response=await page.request.get(`${base}/api/v2/${route}`,{params});
      if(!response.ok())throw Error(await response.text());
      return response.json();
    };
    const button=label=>page.getByRole('button',{name:label,exact:true});
    await page.goto(`${base}/experiments?id=${id}&tab=training`);
    await button('新建流程').click();
    const dialog=page.getByRole('dialog',{name:'新建科研流程'});
    await dialog.locator('[name=name]').fill('浏览器隔离单组');
    await dialog.locator('[name=groups]').check();
    await dialog.locator('[name=limit]').fill('1');
    for(const stage of ['checkpoint','analysis','archive'])await dialog.locator(`[name=confirm][value=${stage}]`).uncheck();
    await button('保存计划').click();
    await button('启动流程').waitFor();
    assert.deepEqual(await read('training-runs'),[]);
    assert.match(await page.locator('[data-flow-content]').innerText(),/已授权自动推进/);
    await button('启动流程').click();
    await button('暂停后续步骤').waitFor();
    await button('暂停后续步骤').click();
    await button('恢复流程').waitFor();
    await button('恢复流程').click();
    await button('暂停后续步骤').waitFor();
    await stop();
    assert.equal(await start(port),port);
    await page.reload();
    await button('确认当前步骤').waitFor({timeout:60000});
    assert.match(await page.locator('[data-flow-content]').innerText(),/val-000000 至 val-000000/);
    const [flow]=await read('research-workflows',{id});
    assert.equal(flow.status,'waiting');
    assert.equal((await read('training-runs')).filter(item=>item.kind==='evaluate').length,0);
    await button('确认当前步骤').click();
    const report=page.getByRole('link',{name:'下载正式流程报告'});
    await report.waitFor({timeout:60000});
    const result=await read('research-workflows',{id,report:flow.id});
    assert.equal(result.evaluations[0].revision,1);
    assert.equal(result.analysis.stats[0].scenes,1);
    assert.equal((await read('training-runs')).filter(item=>item.kind==='train').length,1);
    const results=Object.values(await read('research-group-results',{id}));
    assert.equal(results[0].evaluation.revision,1);
    assert.ok(results[0].checkpoints.some(row=>row.checkpoint===result.checkpoints[0].checkpoint));
    await page.locator('#tasks-button').click();
    await page.locator('[data-task-status]').selectOption('all');
    await page.locator('[data-task-search]').fill(flow.id);
    await page.locator(`[data-task-key="${flow.id}"]`).getByRole('button',{name:'查看日志'}).click();
    await page.locator('[data-task-logs]').getByText(/已完成流程报告归档/).waitFor();
    await page.keyboard.press('Escape');
    await page.getByRole('tab',{name:'归档',exact:true}).click();
    await page.locator('[data-workflow-reports] a').waitFor();
    await page.getByRole('tab',{name:'训练',exact:true}).click();
    await page.setViewportSize({width:390,height:900});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth));
    const screenshots=process.env.ZONEPICK_SCREENSHOTS;
    if(screenshots){fs.mkdirSync(screenshots,{recursive:true});await page.screenshot({path:path.join(screenshots,'workflow-390.png')});}
    assert.deepEqual(errors,[]);
    console.log('PASS 显式启动、服务重启、评测确认、分析及报告自动归档、全局任务日志');
  }finally{await browser.close();}
}

main().catch(error=>{console.error(error);process.exitCode=1;}).finally(async()=>{
  await stop();
  if(process.exitCode)console.error(scratch);
  else fs.rmSync(scratch,{recursive:true,force:true});
});
