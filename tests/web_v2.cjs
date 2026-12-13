// 浏览器回归。对真实场景执行有限 CPU 试听时使用独立运行目录。
const assert = require('node:assert/strict');
const path = require('node:path');
const fs = require('node:fs');
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || 'playwright');

const base = process.env.ZONEPICK_URL || 'http://127.0.0.1:8022';
const screenshots = process.env.ZONEPICK_SCREENSHOTS || 'runs/web-v2-acceptance/screenshots';
const pages = [['/','dashboard'],['/scene','scene'],['/experiments','experiments'],['/evaluations','evaluations'],
  ['/models','models'],['/training','training'],['/datasets','datasets'],['/system','system']];
const layouts = {
  2:['M9','M8'], 3:['M0','M3','M8'], 4:['M0','M3','M4','M7'],
  6:['M0','M1','M2','M3','M4','M7'], 8:['M0','M1','M2','M3','M4','M5','M6','M7'],
};
const zones = ['FL','FR','RL','RR'];
const selectors = {
  map:'#cabin-picture svg',
  mixer:'[data-track="mixture"]',
  wave:id=>`[data-track="${id}"] canvas[data-ready]`,
  play:id=>`[data-track="${id}"] button[data-track-action=play]`,
  gain:id=>`[data-track="${id}"] [data-gain]`,
  analysis:'#studio-analysis canvas[data-ready]',
};

async function main() {
  fs.mkdirSync(screenshots,{recursive:true});
  const browser = await chromium.launch({headless:true,args:['--no-sandbox']});
  try {
    const page = await browser.newPage({viewport:{width:1440,height:960},acceptDownloads:true});
    const errors=[], posts=[];
    page.on('pageerror',error=>errors.push(error.message));
    page.on('request',request=>{
      if (request.method()==='POST' && new URL(request.url()).pathname==='/api/v2/scene') posts.push(request.postDataJSON());
    });
    const details = async(params)=>(await page.request.get(base+'/api/v2/scene?'+new URLSearchParams(params))).json();
    const position = async()=>Number(await page.locator('[data-studio-position]').inputValue());
    const rate = page.locator('[data-studio-position]');
    const seek = async(time)=>rate.evaluate((input,value)=>{
      input.value=value; input.dispatchEvent(new Event('input',{bubbles:true}));
    },time);
    const waitTracks = async(ids)=>page.waitForFunction(expected=>{
      const studio=document.querySelector('#scene-content');
      return studio?.dataset.studioRunning==='true' && studio.dataset.studioTracks===expected;
    },ids.join(','));
    const runInference = async(button, track)=>{
      const response = page.waitForResponse(result=>new URL(result.url()).pathname==='/api/v2/scene' &&
        result.request().method()==='POST');
      await page.locator(button).click();
      assert.ok((await response).ok());
      await page.locator(selectors.wave(track)).waitFor({timeout:45000});
    };
    const scene = {dataset:'pilot_v2',split:'val',scene:'val-000000',mic:8,algorithm:'identity'};
    const query = new URLSearchParams({...scene,zone:'FR',baseline_algorithm:'das',baseline_mic:6});
    await page.goto(base+'/scene?'+query);
    await page.locator(selectors.map).waitFor();
    await page.locator(selectors.wave('mixture')).waitFor();
    await page.waitForFunction(()=>document.querySelector('#comparison-message')?.textContent.includes('6 MIC'));
    assert.equal(posts.length,0,'打开下钻场景时只读取');
    assert.equal(await page.locator('#ab-zone').inputValue(),'FR');
    assert.equal(await page.locator('#ab-mic').inputValue(),'6');
    assert.equal(await rate.getAttribute('max'),'6');
    assert.deepEqual(await page.locator('[data-card]').evaluateAll(items=>items.map(item=>item.dataset.card)),zones);
    await page.locator('#all-mics').check();
    const initial = await details(scene);
    const actual = await page.locator('[data-microphone]').evaluateAll(markers=>
      Object.fromEntries(markers.map(m=>[m.dataset.microphone,m.dataset.position.split(',').map(Number)])));
    assert.deepEqual(actual,initial.geometry.microphones);
    const original = await (await page.request.get(base+'/api/geometry/car')).json();
    assert.notDeepEqual(actual.M0,original.microphones.M0);
    await page.locator('#all-mics').uncheck();
    for (const count of [2,3,4,6,8]) {
      await page.locator(`[data-mic="${count}"]`).click();
      await page.waitForFunction(value=>document.querySelector('#mixture-channel')?.options.length===value,count);
      assert.deepEqual(await page.locator('#mixture-channel option').evaluateAll(items=>items.map(o=>o.value)),layouts[count]);
      assert.deepEqual((await page.locator('[data-microphone].active').evaluateAll(items=>items.map(item=>item.dataset.microphone))).sort(),[...layouts[count]].sort());
      assert.ok((await page.locator('[data-microphone="M0"] title').textContent()).includes('评价参考'));
      await page.locator('#all-mics').check();
      const labels=await page.locator('[data-microphone] text, .studio-zone-map text').evaluateAll(items=>items.map(label=>{
        const {x,y,width,height}=label.getBBox();return {x,y,width,height};
      }));
      assert.equal(labels.length,14);
      labels.forEach((a,i)=>{
        assert.ok(a.x>=0 && a.x+a.width<=360 && a.y>=0 && a.y+a.height<=428);
        for (const b of labels.slice(i+1)) assert.ok(a.x+a.width<=b.x || b.x+b.width<=a.x || a.y+a.height<=b.y || b.y+b.height<=a.y);
      });
      await page.locator('#all-mics').uncheck();
    }
    assert.equal(posts.length,0,'切换阵列时只读取');
    await page.locator('#cabin-measure').click();
    await page.locator('[data-microphone=M0] rect').click();
    await page.locator('[data-microphone=M1]').press('Enter');
    const feet=initial.geometry.microphones;
    const distance=Math.hypot(...feet.M0.map((value,index)=>value-feet.M1[index])).toFixed(3);
    assert.match(await page.locator('#cabin-measure-result').innerText(),new RegExp(`三维 ${distance} m`));
    await page.locator('#cabin-measure').click();
    await page.locator('[data-mic="2"]').click();
    await page.waitForFunction(()=>document.querySelector('#mixture-channel')?.value==='M9');
    await page.locator(selectors.wave('mixture')).waitFor();
    const m9=await page.locator(selectors.wave('mixture')).evaluate(canvas=>canvas.toDataURL());
    await page.locator('[data-microphone=M8] rect').click();
    await page.locator(selectors.wave('mixture')).waitFor();
    assert.equal(await page.locator('#mixture-channel').inputValue(),'M8');
    assert.notEqual(await page.locator(selectors.wave('mixture')).evaluate(canvas=>canvas.toDataURL()),m9);
    await page.locator('#mixture-channel').selectOption('M9');
    await page.locator(selectors.wave('mixture')).waitFor();
    assert.equal(await page.locator(selectors.wave('mixture')).evaluate(canvas=>canvas.toDataURL()),m9);
    await page.locator('[data-mic="8"]').click();
    await page.waitForFunction(()=>document.querySelector('#mixture-channel')?.options.length===8);
    await page.locator('#cabin-zoom').selectOption('1.2');
    assert.notEqual(await page.locator(selectors.map).getAttribute('viewBox'),'0 0 360 428');
    await page.locator('#cabin-zoom').selectOption('1');
    await page.locator('#studio-compact').click();
    assert.equal(await page.locator('#studio-cards').getAttribute('data-layout'),'compact');
    await page.locator('#studio-expand').click();
    assert.equal(await page.locator('#studio-cards').getAttribute('data-layout'),'expanded');
    await page.locator('#studio-expand').click();
    await page.locator('#studio-fullscreen').click();
    await page.waitForFunction(()=>Boolean(document.fullscreenElement));
    await page.locator('#studio-fullscreen').click();
    await page.waitForFunction(()=>!document.fullscreenElement);

    await page.locator('#ab-zone').selectOption(initial.zones.find(zone=>zone.active).id);
    await page.locator('#ab-kind').selectOption('mixture');
    await page.locator('#ab-b-kind').selectOption('reference');
    await page.locator(selectors.wave('b')).waitFor();
    const wav=await page.locator(selectors.wave('mixture')).getAttribute('data-source');
    const range = await page.request.get(new URL(wav,base).href,{headers:{Range:'bytes=0-43'}});
    assert.equal(range.status(),206);
    assert.equal((await range.body()).readUInt16LE(20),3);
    await seek(1.2);
    await page.locator(selectors.play('a')).click();
    await waitTracks(['a','b']);
    const before=await position();
    await page.locator('[data-side="b"]').click();
    assert.ok(await position()>=before);
    await page.waitForFunction(()=>document.querySelector('[data-track="b"] meter').value>0);
    assert.equal(await page.locator(selectors.gain('a')).innerText(),'×0.000');
    assert.equal(await page.locator('[data-studio-mode]').inputValue(),'original');
    await page.locator('[data-studio-mode]').selectOption('common');
    assert.equal(await page.locator(selectors.gain('b')).innerText(),'×0.250');
    await page.locator('[data-studio-mode]').selectOption('manual');
    await page.locator('[data-studio-manual]').fill('-6');
    assert.equal(await page.locator(selectors.gain('b')).innerText(),'×0.501');
    await page.locator('[data-studio-mode]').selectOption('matched');
    assert.notEqual(await page.locator(selectors.gain('b')).innerText(),'×0.250');
    await page.locator('[data-track="b"] [data-track-action="mute"]').click();
    assert.equal(await page.locator(selectors.gain('b')).innerText(),'×0.000');
    await page.locator('[data-track="b"] [data-track-action="mute"]').click();
    const group=initial.estimate_available?'estimate':'reference';
    await page.locator('[data-studio-sync]').click();
    await waitTracks(zones.map(zone=>`${group}-${zone}`));
    const solo = page.locator(`[data-track="${group}-FR"] [data-track-action="solo"]`);
    await solo.click();
    assert.equal(await solo.getAttribute('aria-pressed'),'true');
    assert.equal(await page.locator(selectors.gain(`${group}-RL`)).innerText(),'×0.000');
    await page.locator('[data-studio-toggle]').click();
    await seek(1.0);
    await page.locator('[data-studio-in]').fill('1');
    await page.locator('[data-studio-out]').fill('1.6');
    await page.locator('[data-studio-speed]').selectOption('2');
    await page.locator('[data-studio-loop]').check();
    await page.locator('[data-studio-toggle]').click();
    await page.waitForTimeout(850);
    assert.ok((await position())>=1 && (await position())<=1.6);
    assert.equal(await page.locator('#scene-content').getAttribute('data-studio-running'),'true');
    await page.locator('[data-studio-toggle]').click();
    const waveform=page.locator(`${selectors.mixer} canvas`);
    const beforeMic=await waveform.evaluate(canvas=>canvas.toDataURL());
    await page.locator('[data-microphone=M7] rect').click();
    await page.locator(selectors.wave('mixture')).waitFor();
    assert.equal(await page.locator('#mixture-channel').inputValue(),'M7');
    assert.notEqual(await waveform.evaluate(canvas=>canvas.toDataURL()),beforeMic);
    assert.match(await waveform.getAttribute('data-source'),/kind=mixture&channel=M7/);
    assert.match(await page.locator('#mic-info').textContent(),/M7 · \(.*\) m · 已启用/);
    assert.equal(posts.length,0,'试听已有音频与检查空间图时只读取');

    if (process.env.ZONEPICK_BROWSER_RENDER==='1') {
      await runInference('#run-inference','estimate-FL');
      assert.equal(posts.length,1);
      await page.locator('#ab-mic').selectOption('6');
      await page.locator('#ab-algorithm').selectOption('das');
      await page.locator('#ab-kind').selectOption('estimate');
      await page.locator('#ab-b-kind').selectOption('');
      await page.locator('#ab-compare').click();
      await page.waitForFunction(()=>document.querySelector('#comparison-message')?.textContent.startsWith('B · 6 MIC'));
      assert.equal(posts.length,1,'读取 B 缓存不启动生成');
      if (await page.locator('#ab-render').isVisible()) {
        await runInference('#ab-render','b');
        assert.equal(posts.length,2);
        assert.equal(posts[1].mic,6);
        assert.equal(posts[1].scene,posts[0].scene);
      } else {
        await page.locator(selectors.wave('b')).waitFor();
      }
      const current=await details(scene);
      await page.getByText('串扰矩阵',{exact:true}).click();
      const row=page.locator('#studio-coupling tbody tr').first();
      assert.ok(current.coupling);
      assert.equal(await row.locator('td').nth(1).textContent(),current.coupling[0][0].toFixed(4));
      await page.locator('#ab-zone').selectOption('FR');
      await page.locator(selectors.wave('a')).waitFor();
      await page.locator(selectors.wave('b')).waitFor();
      await page.locator(selectors.play('a')).click();
      await waitTracks(['a','b']);
      await page.locator('[data-side="b"]').click();
      assert.match(await page.locator(selectors.wave('b')).getAttribute('data-source'),/mic=6/);
      for (const analysis of ['residual','overlay']) {
        await page.locator('[data-analysis-kind]').selectOption(analysis);
        await page.locator('[data-analysis-source]').selectOption('b');
        await page.locator(selectors.analysis).waitFor();
        assert.match(await page.locator('[data-analysis-note]').innerText(),/physical-M0-reverberant-v1/);
      }
      await page.locator('[data-studio-toggle]').click();
    }
    for (const analysis of ['wave','stft','mel','power']) {
      await page.locator('[data-analysis-kind]').selectOption(analysis);
      await page.locator(selectors.analysis).waitFor();
      if (analysis!=='wave') assert.match(await page.locator('[data-analysis-note]').innerText(),/−90 至 0 dBFS/);
    }
    await page.locator('[data-analysis-kind]').selectOption('wave');
    await page.locator(selectors.analysis).waitFor();
    await page.locator('[data-analysis-zoom]').click();
    await page.locator(selectors.analysis).waitFor();
    assert.notEqual(await page.locator('[data-analysis-out]').inputValue(),'6');
    await page.locator('[data-analysis-reset]').click();
    assert.equal(await page.locator('[data-analysis-out]').inputValue(),'6');
    await page.screenshot({path:path.join(screenshots,'scene-analysis-1440.png'),fullPage:true});
    await page.locator(selectors.play('mixture')).click();
    await waitTracks(['mixture']);
    const oldRoot=await page.locator('#scene-content').elementHandle();
    await page.locator('nav a[href="/models"]').click();
    await page.locator('.hero h1').waitFor();
    assert.equal(await oldRoot.evaluate(root=>root.dataset.studioRunning),'false');
    for(const [width,height] of [[1440,900],[1920,1080],[700,900],[1280,720]]){
      await page.setViewportSize({width,height});
      for(const [route,name] of pages){
        await page.goto(base+route);
        await page.locator('.hero').waitFor();
        if (name==='scene') await page.locator(selectors.wave('mixture')).waitFor();
        assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),`overflow ${route} ${width}`);
        if(width===1440||width===700) await page.screenshot({path:path.join(screenshots,`${name}-${width}.png`),fullPage:true});
      }
    }
    await page.goto(base+'/training');
    await page.locator('#training-run').waitFor();
    await page.locator('#training-refresh').click();
    await page.locator('#live-training .panel').first().waitFor();
    await page.locator('#training-content .chart').first().waitFor();
    await page.reload();
    await page.locator('#training-run').waitFor();
    await page.goto(base+'/experiments?id=EXP-0004&tab=eval');
    await page.locator('#experiment-chart svg').waitFor();
    await page.locator('#experiment-metric').selectOption('si_sdri_db');
    await page.locator('#scene-metrics-detail summary').click();
    await page.getByText('第 1 页 · 6000 行').waitFor();
    await page.locator('#scene-metrics-next').click();
    await page.getByText('第 2 页 · 6000 行').waitFor();
    await page.locator('summary').filter({hasText:'归档图表'}).click();
    await page.locator('.gallery img').first().scrollIntoViewIfNeeded();
    await page.waitForFunction(()=>document.querySelector('.gallery img')?.naturalWidth>0);
    const download=page.waitForEvent('download');
    await page.locator('#experiment-eval a[download][href$="file=summary.csv"]').click();
    const filename=(await download).suggestedFilename();
    assert.match(filename,/^EXP\d{4}-.+-summary\.csv$/);
    const downloaded=await page.request.get(base+await page.locator('#experiment-eval a[download][href$="file=summary.csv"]').getAttribute('href'));
    assert.ok(downloaded.ok());
    assert.match(await downloaded.text(),/^algorithm,mic_count,/);
    await page.locator('#filter-id').fill('EXP-NO');
    await page.getByText('没有匹配的实验').waitFor();
    await page.locator('#filter-reset').click();
    await page.locator('.experiment-card').first().waitFor();
    assert.deepEqual(errors,[]);
    console.log('八页布局、真实车厢阵列、四区播放、增益、A/B 和频谱通过');
  } finally {
    await browser.close();
  }
}

main().catch(error=>{console.error(error);process.exitCode=1;});
