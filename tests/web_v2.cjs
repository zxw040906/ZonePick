// Browser acceptance against a running, local ZonePick workbench with Pilot data.
const assert = require('node:assert/strict');
const path = require('node:path');
const fs = require('node:fs');
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright');

const base = process.env.ZONEPICK_URL || 'http://127.0.0.1:8000';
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
    await ready('#mixture');
    assert.equal((await read('#mixture')).duration,6);
    assert.equal(await page.locator('[data-microphone]').count(),10);
    const backend = await (await page.request.get(base+'/api/geometry/car')).json();
    assert.equal(await page.locator('[data-microphone=M0]').getAttribute('data-position'),backend.microphones.M0.join(','));
    await page.locator('#geometry-mode').click();
    await page.locator('#geometry-mode').click();
    for (const count of [2,3,4,6,8]) {
      await page.locator(`[data-mic="${count}"]`).click();
      await page.waitForFunction(count=>document.querySelector('#mixture-channel')?.options.length===count,count);
      assert.equal(await page.locator('#scene-id').inputValue(),'test-000000');
    }
    for(const algorithm of ['identity','das','mvdr','neural_baseline_v0']) {
      await page.selectOption('#algorithm',algorithm);
      await page.locator('#run-inference').waitFor();
      if(algorithm==='neural_baseline_v0') {
        await page.waitForFunction(()=>document.querySelector('#checkpoint')?.options.length>1);
        const ids=await page.locator('#checkpoint option').evaluateAll(options=>options.slice(1).map(option=>option.value));
        await page.selectOption('#checkpoint',ids.at(-1));
        await page.locator('#run-inference').waitFor();
      }
      await page.locator('#run-inference').click();
      await page.locator('#estimate-FL').waitFor({timeout:45000});
      for(const zone of ['FL','FR','RL','RR']){
        await ready(`#estimate-${zone}`);
        await ready(`#reference-${zone}`);
        assert.notEqual(await page.locator(`#estimate-${zone}`).getAttribute('src'),await page.locator(`#reference-${zone}`).getAttribute('src'));
        await page.locator(`#estimate-${zone}`).evaluate(audio=>audio.play());
        assert.equal((await read(`#estimate-${zone}`)).duration,6);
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
    await page.locator('#run-inference').click();
    await page.locator('#estimate-RR').waitFor();
    await ready('#estimate-RR');
    await page.locator('#estimate-RR').evaluate(audio=>audio.play());
    await page.locator('#mixture').evaluate(audio=>audio.play());
    assert.equal((await read('#estimate-RR')).paused,true);
    await page.selectOption('#mixture-channel','M8');
    await ready('#mixture');
    assert.equal((await read('#mixture')).duration,6);
    const audioURL=await page.locator('#mixture').getAttribute('src');
    const range=await page.request.get(base+audioURL,{headers:{Range:'bytes=0-43'}});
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
    assert.equal(errors.length,0,errors.join('\n'));
    console.log('六页布局、8/2 MIC 音频、四算法、A/B、频谱、归档下载及控制台验收通过');
  } finally { await browser.close(); }
}
main().catch(error=>{console.error(error);process.exitCode=1;});
