// Read-only smoke test against an already running workbench.
const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'playwright');
const assert=require('node:assert/strict');
(async()=>{
  const browser=await chromium.launch({args:['--no-sandbox','--no-proxy-server']});
  try{
    const page=await browser.newPage({colorScheme:'dark',reducedMotion:'reduce'});
    const errors=[];
    page.on('pageerror',error=>errors.push(error.message));
    page.setDefaultTimeout(10000);
    const base=process.env.ZONEPICK_URL||'http://127.0.0.1:8022';
    await page.goto(base);
    await page.waitForSelector('.overview-header');
    const setting=key=>page.locator('html').getAttribute('data-'+key);
    assert.equal(await setting('theme'),'dark');
    await page.click('#look');
    await page.selectOption('#appearance','light');
    await page.check('#density');
    await page.selectOption('[name=accent]','teal');
    const appearance=()=>page.evaluate(()=>{
      const surface=getComputedStyle(document.querySelector('#topbar'));
      const sample=document.querySelector('.appearance-preview-rail');
      return {opacity:surface.backgroundColor,blur:surface.backdropFilter,
        sampleWidth:sample.getBoundingClientRect().width,sidebarWidth:document.querySelector('#sidebar').getBoundingClientRect().width};
    });
    async function drag(name, check) {
      const input=page.locator(`#preferences [name="${name}"]`);
      const box=await input.boundingBox();
      const prior=await appearance();
      await page.mouse.move(box.x+box.width*.55,box.y+box.height/2);
      await page.mouse.down();
      await page.mouse.move(box.x+box.width-8,box.y+box.height/2,{steps:6});
      check(await appearance(),prior);
      await page.mouse.up();
      return input.inputValue();
    }
    const applied={
      opacity:await drag('opacity',(next,prior)=>assert.notEqual(next.opacity,prior.opacity)),
      blur:await drag('blur',(next,prior)=>assert.notEqual(next.blur,prior.blur)),
      width:await drag('width',(next,prior)=>{
        assert.ok(next.sampleWidth>prior.sampleWidth);
        assert.ok(next.sidebarWidth>prior.sidebarWidth);
      })
    };
    await page.keyboard.press('Escape');
    assert.equal(await page.evaluate(()=>document.activeElement.id),'look');
    await page.reload();
    assert.equal(await setting('theme'),'light');
    assert.equal(await setting('density'),'compact');
    assert.equal(await setting('accent'),'teal');
    assert.deepEqual(await page.evaluate(keys=>Object.fromEntries(keys.map(key=>[key,JSON.parse(localStorage.getItem('zonepick.shell'))[key]])),Object.keys(applied)),applied);
    await page.click('#rail-toggle');
    assert.equal(await setting('rail'),'closed');
    await page.keyboard.press('Control+k');
    await page.fill('#command-input','数据集管理');
    await page.keyboard.press('Enter');
    await page.waitForSelector('main .panel');
    assert.equal(new URL(page.url()).pathname,'/datasets');
    await page.click('#look');await page.click('#reset-look');
    assert.equal(await setting('theme'),'dark');
    assert.equal(await page.locator('[name=opacity]').inputValue(),'82');
    assert.equal(await page.locator('[name=blur]').inputValue(),'22');
    assert.equal(await page.locator('[name=width]').inputValue(),'232');
    await page.keyboard.press('Escape');
    await page.context().setOffline(true);
    await page.waitForSelector('#network');
    await page.context().setOffline(false);
    await page.waitForSelector('#network',{state:'hidden'});
    const datasets=/\/api\/v2\/datasets(?:\?.*)?$/;
    await page.route(datasets,route=>route.fulfill({status:503,json:{error:'暂时无法连接'}}));
    await page.reload();
    await page.waitForSelector('#page-retry');
    await page.unroute(datasets);
    await page.click('#page-retry');
    await page.waitForSelector('main .panel');

    await page.setViewportSize({width:390,height:844});
    await page.evaluate(()=>localStorage.setItem('zonepick.presentations.v1', JSON.stringify([{
      id:'mobile-check',name:'场景导航测试',slides:[
        {dataset:'small_v2',split:'val',scene:'val-000000',mic:8,models:[],metrics:[]},
        {dataset:'small_v2',split:'val',scene:'val-000001',mic:6,models:[],metrics:[]}
      ]
    }])));
    await page.goto(base+'/presentation?deck=mobile-check');
    const sceneTitle=page.locator('.presentation-title p');
    await sceneTitle.waitFor();
    assert.match(await sceneTitle.innerText(),/val-000000 · 8 MIC/);
    const [before,picker,after]=await page.locator('.presentation-nav :is(button,select)')
      .evaluateAll(nodes=>nodes.map(node=>node.getBoundingClientRect().toJSON()));
    assert.equal(before.y,picker.y);
    assert.equal(picker.y,after.y);
    assert.ok(before.width>=44&&after.width>=44&&picker.height>=44);
    assert.ok(after.right<=390);
    await page.getByRole('button',{name:'下一场景'}).click();
    await page.waitForFunction(()=>document.querySelector('.presentation-title p')?.textContent.includes('val-000001 · 6 MIC'));
    await page.locator('.presentation h1').click();
    await page.keyboard.press('ArrowLeft');
    await page.waitForFunction(()=>document.querySelector('.presentation-title p')?.textContent.includes('val-000000 · 8 MIC'));
    assert.deepEqual(errors,[]);
    console.log('Shell smoke passed');
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
