// 通过本地服务和 Pilot 数据验收科研工作台的浏览器交互。
const assert = require('node:assert/strict');
const path = require('node:path');
const fs = require('node:fs');
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright');

const base = process.env.ZONEPICK_URL || 'http://127.0.0.1:8022';
const screenshots = process.env.ZONEPICK_SCREENSHOTS || 'runs/web-v2-acceptance/screenshots';
const pages = [['/','dashboard'],['/scene','scene'],['/experiments?id=EXP-0004','experiments'],
  ['/training','training'],['/datasets','datasets'],['/system','system']];

async function main() {
  fs.mkdirSync(screenshots,{recursive:true});
  const browser = await chromium.launch({headless:true,args:['--no-sandbox', '--autoplay-policy=no-user-gesture-required']});
  try {
    const page=await browser.newPage({viewport:{width:1440,height:900},acceptDownloads:true});
    const errors=[];
    page.on('pageerror',error=>errors.push(error.message));
    page.on('console', message => { if (message.type() === 'error') errors.push(message.text()); });
    await page.goto(base + '/scene?dataset=pilot_v1&split=test&scene=test-000000&mic=8&algorithm=identity');
    await page.locator('.cabin').waitFor();
    const read = async (selector)=>page.locator(selector).evaluate(audio=>({duration:audio.duration,paused:audio.paused,time:audio.currentTime}));
    const ready = async selector=>page.waitForFunction(selector=>document.querySelector(selector)?.readyState>=1,selector);
    const runInference=async ()=>{
      const button=await page.locator('#run-inference').elementHandle();
      const response=page.waitForResponse(result=>new URL(result.url()).pathname==='/api/v2/scene' &&
        result.request().method()==='POST');
      await button.click();
      assert.ok((await response).ok());
      await button.waitForElementState('hidden');
      await page.locator('#estimate-FL').waitFor({timeout:45000});
    };
    await ready('#mixture');
    assert.equal((await read('#mixture')).duration,6);
    assert.equal(await page.locator('[data-microphone]').count(),10);
    const backend = await (await page.request.get(base+'/api/geometry/car')).json();
    assert.equal(await page.locator('[data-microphone=M0]').getAttribute('data-position'),backend.microphones.M0.join(','));
    const layouts = {
      2:['M9','M8'], 3:['M0','M3','M8'], 4:['M0','M3','M4','M7'],
      6:['M0','M1','M2','M3','M4','M7'], 8:['M0','M1','M2','M3','M4','M5','M6','M7'],
    };
    for (const count of [2,3,4,6,8]) {
      await page.locator(`[data-mic="${count}"]`).click();
      await page.waitForFunction(count=>document.querySelector('#mixture-channel')?.options.length===count,count);
      assert.equal(await page.locator('#scene-id').inputValue(),'test-000000');
      assert.deepEqual(await page.locator('#mixture-channel option').evaluateAll(items=>items.map(o=>o.value)),layouts[count]);
      for (let mode=0;mode<2;mode++) {
        assert.deepEqual((await page.locator('.cabin-mic.active .mic-label').allTextContents())
          .map(label=>label.split(' ')[0]).sort(),[...layouts[count]].sort());
        assert.equal(await page.locator('.mic-ref').evaluate(ref=>ref.closest('[data-microphone]').dataset.microphone),'M0');
        if (count===2) {
          assert.equal(await page.locator('[data-microphone=M0]').getAttribute('aria-pressed'),null);
          assert.match(await page.locator('[data-microphone=M9] title').textContent(),/评价参考 否 · 阵列原生参考 是/);
          assert.equal(await page.locator('.cabin-mic[aria-pressed=true]').getAttribute('data-microphone'),'M9');
        }
        for (const all of [false,true]) {
          await page.locator('#all-mics').setChecked(all);
          const labels=await page.locator('.mic-label').evaluateAll(items=>items.map(label=>{
            const {x,y,width,height}=label.getBBox();
            return {x,y,width,height};
          }));
          assert.equal(labels.length,all?10:count+Number(count===2));
          labels.forEach((a,i)=>{
            assert.ok(a.x>=0 && a.x+a.width<=325 && a.y>=0 && a.y+a.height<=357);
            for (const b of labels.slice(i+1)) {
              assert.ok(a.x+a.width<=b.x || b.x+b.width<=a.x || a.y+a.height<=b.y || b.y+b.height<=a.y,
                `MIC 标签重叠 · ${count} MIC · 视图 ${mode}`);
            }
          });
        }
        await page.locator('#all-mics').uncheck();
        await page.locator('#geometry-mode').click();
      }
    }
    for(const algorithm of ['identity','das','mvdr','neural_baseline_v0']) {
      await page.selectOption('#algorithm',algorithm);
      await page.locator('#run-inference').waitFor();
      if(algorithm==='neural_baseline_v0') {
        const development=await (await page.request.get(base+'/api/v2/experiment?id=EXP-0005')).json();
        const checkpoint=development.runs.findLast(run=>run.metadata.training_steps===16).metadata.checkpoint.id;
        await page.goto(base+`/scene?dataset=pilot_v1&split=test&scene=test-000000&mic=8&algorithm=neural_baseline_v0&checkpoint=${encodeURIComponent(checkpoint)}`);
        await page.waitForFunction(()=>document.querySelector('#checkpoint')?.options.length>1);
        const ids=await page.locator('#checkpoint option').evaluateAll(options=>options.slice(1).map(option=>option.value));
        await page.selectOption('#checkpoint',ids.at(-1));
        await page.locator('#run-inference').waitFor();
      }
      await runInference();
      for(const zone of ['FL','FR','RL','RR']){
        await ready(`#estimate-${zone}`);
        await ready(`#reference-${zone}`);
        assert.notEqual(await page.locator(`#estimate-${zone}`).getAttribute('src'),await page.locator(`#reference-${zone}`).getAttribute('src'));
        await page.locator(`#estimate-${zone}`).evaluate(audio=>audio.play());
        assert.equal((await read(`#estimate-${zone}`)).duration,6);
      }
      if (algorithm==='neural_baseline_v0') {
        const checkpoint=await page.locator('#checkpoint').inputValue();
        assert.ok(checkpoint);
        await page.locator('[data-microphone=M7] .mic-label-bg').click();
        assert.equal(await page.locator('#checkpoint').inputValue(),checkpoint);
        assert.equal(await page.locator('#mixture-channel').inputValue(),'M7');
        assert.equal(await page.locator('audio[id^=estimate-]').count(),4);
      }
    }
    await page.locator('#ab-player').evaluate(audio=>{audio.currentTime=2;return audio.play();});
    await page.selectOption('#ab-kind','reference');
    await page.waitForFunction(()=>document.querySelector('#ab-player').currentTime>=1.9);
    await page.selectOption('#ab-kind','estimate');
    await page.waitForFunction(()=>document.querySelector('#ab-player').currentTime>=1.9);
    await page.selectOption('#ab-algorithm','mvdr');
    await page.locator('#ab-compare').click();
    await page.waitForFunction(()=>document.querySelector('#comparison-message')?.textContent.includes('mvdr'));
    await page.locator('#spectral summary').click();
    await page.waitForFunction(()=>document.querySelector('canvas.spectrum')?.dataset.ready==='true');
    await page.waitForFunction(()=>document.querySelector('[data-wave=mixture]')?.dataset.ready==='true');
    await page.selectOption('#algorithm','das');
    await page.locator('[data-mic="2"]').click();
    await page.waitForFunction(()=>document.querySelector('#mixture-channel')?.value==='M9');
    await runInference();
    await ready('#estimate-RR');
    await page.locator('#estimate-RR').evaluate(audio=>audio.play());
    await page.locator('#mixture').evaluate(audio=>audio.play());
    assert.equal((await read('#estimate-RR')).paused,true);
    const requests=[];
    const collect=request=>requests.push(request);
    const estimates=await page.locator('audio[id^=estimate-]').elementHandles();
    const metrics=await page.locator('.zone .metrics').allTextContents();
    assert.ok(metrics.some(value=>/\d/.test(value)));
    const waveform=page.locator('[data-wave=mixture]');
    await page.waitForFunction(()=>document.querySelector('[data-wave=mixture]')?.dataset.ready==='true');
    const initialWave=await waveform.evaluate(canvas=>canvas.toDataURL());
    await page.locator('#mixture').evaluate(audio=>{audio.currentTime=2;return audio.play();});
    page.on('request',collect);
    await page.locator('[data-microphone=M8] .mic-dot').click();
    assert.equal(await page.locator('#mixture-channel').inputValue(),'M8');
    assert.match(await page.locator('#mic-info').textContent(),/M8 · \(.*\) m · 已启用/);
    await page.waitForFunction(()=>document.querySelector('#mixture').currentTime>=1.9);
    await page.waitForFunction(()=>document.querySelector('[data-wave=mixture]')?.dataset.ready==='true');
    assert.notEqual(await waveform.evaluate(canvas=>canvas.toDataURL()),initialWave);
    assert.match(await page.locator('#mixture').getAttribute('src'),/kind=mixture&channel=M8$/);
    assert.equal(await page.locator('[data-microphone=M8] .mic-ring').evaluate(ring=>getComputedStyle(ring).opacity),'1');
    await page.selectOption('#mixture-channel','M9');
    await page.waitForFunction(()=>document.querySelector('[data-wave=mixture]')?.dataset.ready==='true');
    assert.equal(await waveform.evaluate(canvas=>canvas.toDataURL()),initialWave);
    assert.equal(await page.locator('[data-microphone=M9]').getAttribute('aria-pressed'),'true');
    await page.locator('[data-microphone=M8]').press('Enter');
    await page.waitForFunction(()=>document.querySelector('#mixture').readyState>=1 &&
      document.querySelector('[data-wave=mixture]').dataset.ready==='true');
    assert.equal(await page.locator('#mixture-channel').inputValue(),'M8');
    assert.equal((await read('#mixture')).duration,6);
    assert.equal(await page.locator('#algorithm').inputValue(),'das');
    assert.equal(await page.locator('#scene-id').inputValue(),'test-000000');
    assert.deepEqual(await page.locator('.zone .metrics').allTextContents(),metrics);
    for (const estimate of estimates) assert.ok(await estimate.evaluate(audio=>audio.isConnected));
    assert.ok(requests.length>0);
    assert.ok(requests.every(request=>request.method()==='GET' &&
      new URL(request.url()).pathname==='/api/v2/audio' && new URL(request.url()).searchParams.get('kind')==='mixture'),
      requests.map(request=>`${request.method()} ${request.url()}`).join('\n'));
    page.off('request',collect);
    const audioURL=await page.locator('#mixture').getAttribute('src');
    const range=await page.request.get(new URL(audioURL,base).href,{headers:{Range:'bytes=0-43'}});
    assert.equal(range.status(),206);
    assert.equal((await range.body()).length,44);
    await page.locator('#scene-find').click();
    await page.locator('.cabin').waitFor();
    for(const [width,height] of [[1440,900],[1920,1080],[700,900],[1280,720]]) {
      await page.setViewportSize({width,height});
      for(const [route,name] of pages){
        await page.goto(base+route);
        await page.locator('.hero').waitFor();
        assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),`overflow ${route} ${width}`);
        if(name==='scene') await page.waitForFunction(()=>[...document.querySelectorAll('audio')].length>0 &&
          [...document.querySelectorAll('audio')].every(audio=>audio.readyState>=1));
        if(name==='experiments') await page.locator('#experiment-chart svg').waitFor();
        if(width!==1280) await page.screenshot({path:path.join(screenshots,`${name}-${width}.png`),fullPage:true});
      }
    }
    await page.locator('nav a[href="/training"]').click();
    await page.locator('#training-run').waitFor();
    await page.locator('#training-refresh').click();
    await page.locator('#live-training .panel').waitFor();
    assert.ok(await page.locator('#training-content .chart').count());
    await page.reload();
    await page.locator('#training-run').waitFor();
    await page.goto(base+'/experiments?id=EXP-0004');
    await page.locator('#experiment-chart svg').waitFor();
    await page.selectOption('#experiment-metric','si_sdri_db');
    await page.locator('#scene-metrics-detail summary').click();
    await page.getByText('第 1 页 · 6000 行').waitFor();
    await page.locator('#scene-metrics-next').click();
    await page.getByText('第 2 页 · 6000 行').waitFor();
    await page.locator('summary').filter({hasText:'归档图表'}).click();
    await page.waitForFunction(()=>document.querySelector('.gallery img')?.naturalWidth>0);
    const download=page.waitForEvent('download');
    await page.locator('a[download="summary.csv"]').click();
    assert.equal((await download).suggestedFilename(),'summary.csv');
    await page.fill('#filter-id','EXP-NO');
    await page.getByText('没有匹配的实验').waitFor();
    await page.locator('#filter-reset').click();
    await page.locator('.experiment-card').first().waitFor();
    const v2='dataset=pilot_v2&split=test&scene=test-000000&mic=2&algorithm=identity';
    const detail=await (await page.request.get(base+'/api/v2/scene?'+v2)).json();
    await page.goto(base+'/scene?'+v2);
    await page.locator('.cabin').waitFor();
    const actual=await page.locator('[data-microphone]').evaluateAll(markers=>
      Object.fromEntries(markers.map(m=>[m.dataset.microphone,m.dataset.position.split(',').map(Number)])));
    assert.deepEqual(actual,detail.geometry.microphones);
    assert.notDeepEqual(actual.M0,backend.microphones.M0);
    assert.equal(await page.locator('[data-microphone=M0] .mic-ref').textContent(),'Ref');
    await page.locator('#geometry-mode').click();
    await page.locator('#cabin-picture').screenshot({path:path.join(screenshots,'cabin-2mic-v2.png')});
    assert.equal(errors.length,0,errors.join('\n'));
    console.log('六页布局、8/2 MIC 音频、四算法、A/B、频谱、归档下载及控制台验收通过');
  } finally { await browser.close(); }
}
main().catch(error=>{console.error(error);process.exitCode=1;});
