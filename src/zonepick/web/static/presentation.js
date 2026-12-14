import {attachCabin, counts, splits} from './scene.js';
import {mountStudio, trackControl, transport} from './studio.js';
import {modelLabel} from './models.js';
import {zoneNames} from './zones.js';
import {$, api, esc, note, num, options, preferredDataset, table, uri} from './ui.js';

const metrics = [
  ['si_sdr_db','SI-SDR（dB）'],['si_sdri_db','SI-SDRi（dB）'],['signed_gain','有符号投影'],
  ['rms_ratio','RMS 比'],['residual_power','空区残余功率'],
];
const defaults = metrics.slice(0,2).map(([key])=>key);
const classical = [
  {id:'identity',algorithm:'identity',label:'Identity',checkpoint:''},
  {id:'das',algorithm:'das',label:'DAS',checkpoint:''},
  {id:'mvdr',algorithm:'mvdr',label:'MVDR',checkpoint:''},
];

function decks() {
  try {
    const stored = JSON.parse(localStorage.getItem('zonepick.presentations.v1'));
    return Array.isArray(stored) ? stored : [];
  } catch { return []; }
}

export function displayMetrics(model, names) {
  return metrics.filter(([key])=>names.includes(key)).map(([key,label])=>({
    key,label,format:value=>key==='residual_power' && value!=null ? value.toExponential(3) : num(value),
    value:zone=>model?.zones.find(row=>row.id===zone)?.[key] ?? model?.zones.find(row=>row.id===zone)?.amplitude?.[key],
  }));
}

export async function presentation(view, query) {
  const [{versions},library] = await Promise.all([api('datasets'),api('models')]);
  if (!view.isConnected) return;
  if (!versions.length) { view.innerHTML=note('没有可用于演示的场景。'); return; }
  const saved = decks();
  const current = saved.find(deck=>deck.id===query.get('deck'));

  const available = (dataset,mic) => [...classical,...library.filter(row=>row.dataset===dataset && row.mic_count===mic && row.exists && !row.integrity_error && !row.invalidation)
    .flatMap(row=>[{id:row.id,algorithm:row.model,label:modelLabel(row),checkpoint:row.id,sha256:row.sha256},
      ...(row.inference_variants||[]).map(item=>({id:item.id,algorithm:row.model,label:`${modelLabel(row)} · ${item.name || item.operation}`,
        checkpoint:row.id,sha256:row.sha256,output_mode:item.id}))])];
  const seedDataset = versions.some(item=>item.id===query.get('dataset')) ? query.get('dataset') : preferredDataset(versions).id;
  const seedMic = counts.includes(Number(query.get('mic'))) ? Number(query.get('mic')) : 8;
  const seedModels = available(seedDataset,seedMic);
  const requested = [query.get('output_mode')==='deployment'?null:query.get('output_mode'),query.get('checkpoint'),query.get('algorithm'),
    query.get('baseline_output_mode'),query.get('baseline_checkpoint'),query.get('baseline_algorithm')];
  const chosen = [requested.slice(0,3),requested.slice(3)].map(ids=>
    ids.map(id=>seedModels.find(row=>row.id===id)).find(Boolean)).filter(Boolean);
  const defaultSlide = {dataset:seedDataset,split:splits.some(([id])=>id===query.get('split'))?query.get('split'):'val',
    scene:query.get('scene')||'val-000000',mic:seedMic,models:[...new Map(chosen.map(row=>[row.id,row])).values()],metrics:defaults};
  if (!defaultSlide.models.length) defaultSlide.models.push(classical[0]);
  let deck = current ? structuredClone(current) : {name:'',slides:[defaultSlide]}, index=0, generation=0, studio, dead=false;
  document.body.dataset.presenting='true';
  view.innerHTML = `<div class="presentation" aria-label="成果演示">
    <header class="presentation-header" data-lg-role="dock">
      <div><a data-nav href="/scene">返回场景试听</a><h1>成果演示</h1></div>
      <div class="presentation-nav" role="group" aria-label="场景导航">
        <button data-prev aria-label="上一场景" aria-controls="presentation-slide">←</button>
        <label>切换场景 <select data-order></select></label>
        <button data-next aria-label="下一场景" aria-controls="presentation-slide">→</button>
      </div>
      <div class="row"><label>已保存方案 <select data-deck>${options([['','当前方案'],...saved.map(item=>[item.id,item.name])],current?.id)}</select></label>
      <button data-edit>编排</button><button class="primary" data-fullscreen>进入全屏</button></div>
      <p data-fullscreen-status role="status"></p>
    </header>
    <div id="presentation-slide" data-slide></div>
    <dialog class="research-dialog presentation-edit" aria-labelledby="presentation-edit-title">
      <div class="row between"><h2 id="presentation-edit-title">编排演示方案</h2><button data-done>完成</button></div>
      <label>方案名称 <input data-name maxlength="80" required></label>
      <div data-sequence></div>
      <div class="row"><button data-add>添加场景</button><button class="primary" data-save>保存方案</button></div>
      <p data-edit-status role="status"></p>
    </dialog>
  </div>`;
  const el=selector=>$(selector,view);
  const wrap=el('.presentation'), dialog=el('dialog'), slide=el('[data-slide]');
  const move = i=>{ index=Math.min(deck.slides.length-1,Math.max(i,0)); render(); };
  el('[data-prev]').onclick=()=>move(index-1);
  el('[data-next]').onclick=()=>move(index+1);
  el('[data-order]').onchange=event=>move(Number(event.target.value));
  el('[data-deck]').onchange=event=>{
    const found=decks().find(item=>item.id===event.target.value);
    if (found) { deck=structuredClone(found); move(0); }
  };
  const fullscreenStatus=el('[data-fullscreen-status]');
  function fullscreenState() { el('[data-fullscreen]').textContent=document.fullscreenElement===wrap?'退出全屏':'进入全屏'; }
  document.addEventListener('fullscreenchange',fullscreenState);
  el('[data-fullscreen]').onclick=async()=>{
    fullscreenStatus.textContent='';
    try { await (document.fullscreenElement===wrap ? document.exitFullscreen() : wrap.requestFullscreen()); }
    catch { fullscreenStatus.textContent='当前无法切换全屏，可继续使用演示页。'; }
  };
  function arrow(event) {
    if (event.altKey || event.ctrlKey || event.metaKey || event.defaultPrevented || dialog.open ||
        event.target.closest('button,a,input,select,textarea,[role="button"]')) return;
    if (event.key==='ArrowLeft' || event.key==='ArrowRight') {
      const next=index+(event.key==='ArrowLeft'?-1:1);
      if(next>=0 && next<deck.slides.length){event.preventDefault();move(next);}
    }
  }
  document.addEventListener('keydown',arrow);

  function modelOptions(item) {
    const models=available(item.dataset,item.mic);
    return [...models,...item.models.filter(model=>!models.some(available=>available.id===model.id))
      .map(model=>({...model,label:model.label,unavailable:true}))];
  }
  function editor() {
    const sequence=el('[data-sequence]');
    sequence.innerHTML=deck.slides.map((item,i)=>`<fieldset data-edit-slide="${i}">
      <legend>场景 ${i+1}</legend>
      <div class="row end"><label>数据集 <select name="dataset">${options(versions.map(row=>row.id),item.dataset)}</select></label>
      <label>划分 <select name="split">${options(splits,item.split)}</select></label>
      <label>场景编号 <input name="scene" value="${esc(item.scene)}" maxlength="24" required></label>
      <label>阵列 <select name="mic">${options(counts.map(count=>[count,`${count} MIC`]),item.mic)}</select></label></div>
      <label class="presentation-label">模型组合
        <select name="models" multiple size="5" aria-label="场景 ${i+1} 模型组合">${modelOptions(item).map(model=>
          `<option value="${esc(model.id)}" ${item.models.some(active=>active.id===model.id)?'selected':''}>${esc(model.unavailable?`${model.label} · 当前不可用`:model.label)}</option>`).join('')}</select></label>
      <div class="row presentation-checks">${metrics.map(([key,label])=>
        `<label><input name="metric" type="checkbox" value="${key}" ${item.metrics.includes(key)?'checked':''}> ${label}</label>`).join('')}</div>
      <div class="row"><button data-shift="-1" ${i===0?'disabled':''}>上移</button><button data-shift="1" ${i===deck.slides.length-1?'disabled':''}>下移</button>
      <button data-remove ${deck.slides.length<=1?'disabled':''}>移除</button></div>
    </fieldset>`).join('');
    for (const fields of sequence.querySelectorAll('fieldset')) {
      const i=Number(fields.dataset.editSlide), item=deck.slides[i];
      fields.onchange=event=>{
        const oldDataset=item.dataset, oldMic=item.mic, oldSplit=item.split;
        item.dataset=$('[name=dataset]',fields).value; item.split=$('[name=split]',fields).value;
        item.scene=$('[name=scene]',fields).value.trim(); item.mic=Number($('[name=mic]',fields).value);
        const modelIds = new Set(Array.from($('[name=models]',fields).selectedOptions,option=>option.value));
        if(event.target.name==='models') {
          item.models=modelOptions(item).filter(model=>modelIds.has(model.id)).slice(0,4);
          if (modelIds.size>4) el('[data-edit-status]').textContent='此场景保留前四个已选模型。';
        }
        if(item.dataset!==oldDataset || item.mic!==oldMic) item.models=available(item.dataset,item.mic).filter(model=>modelIds.has(model.id)).slice(0,4);
        item.metrics=Array.from(fields.querySelectorAll('[name=metric]:checked'),option=>option.value);
        if (item.split!==oldSplit) item.scene=`${item.split}-000000`;
        if (item.dataset!==oldDataset || item.mic!==oldMic || item.split!==oldSplit || event.target.name==='models') editor();
      };
      for (const button of fields.querySelectorAll('[data-shift]')) button.onclick=()=>{
        const next=i+Number(button.dataset.shift);
        [deck.slides[i],deck.slides[next]]=[deck.slides[next],deck.slides[i]]; editor();
      };
      $('[data-remove]',fields).onclick=()=>{ deck.slides.splice(i,1); editor(); };
    }
    el('[data-add]').disabled=deck.slides.length>=24;
  }
  function valid() {
    return deck.slides.every(item=>new RegExp(`^${item.split}-\\d{6}$`).test(item.scene) &&
      Number(item.scene.split('-')[1]) < Number(versions.find(row=>row.id===item.dataset)?.config.counts[item.split]));
  }
  function finish() {
    if (!valid()) { el('[data-edit-status]').textContent='请核对场景编号、数据版本与划分。'; return; }
    dialog.close(); move(index);
  }
  el('[data-edit]').onclick=()=>{
    el('[data-name]').value=deck.name;
    el('[data-edit-status]').textContent='每个场景可选至多四个模型。';
    editor(); dialog.showModal();
  };
  el('[data-add]').onclick=()=>{ deck.slides.push(structuredClone(defaultSlide)); editor(); };
  el('[data-done]').onclick=finish;
  dialog.oncancel=event=>{event.preventDefault(); finish();};
  el('[data-save]').onclick=()=>{
    const name=el('[data-name]').value.trim();
    if (!name || !valid()) { el('[data-edit-status]').textContent='请填写名称并核对场景编号。'; return; }
    try {
      deck.name=name; deck.id ||= crypto.randomUUID();
      const items=decks().filter(item=>item.id!==deck.id);
      items.push(deck);
      localStorage.setItem('zonepick.presentations.v1',JSON.stringify(items));
      el('[data-deck]').innerHTML=options([['','当前方案'],...items.map(item=>[item.id,item.name])],deck.id);
      history.replaceState({},'',uri('/presentation',{deck:deck.id}));
      finish();
    } catch (error) { el('[data-edit-status]').textContent=error.message; }
  };

  async function render() {
    studio?.close(); studio=undefined;
    const request=++generation;
    const item=deck.slides[index];
    el('[data-prev]').disabled=index===0;
    el('[data-next]').disabled=index===deck.slides.length-1;
    el('[data-order]').innerHTML=options(deck.slides.map((row,i)=>[i,`${i+1}. ${row.scene} · ${row.mic} MIC`]),index);
    slide.innerHTML='<p class="notice" role="status">正在读取场景…</p>';
    const selection = {dataset:item.dataset,split:item.split,scene:item.scene,mic:item.mic};
    const modelParams = model=>({algorithm:model.algorithm,checkpoint:model.checkpoint||'',output_mode:model.output_mode||'deployment'});
    let detail, results;
    try {
      const sceneData=api('scene',{...selection,algorithm:'identity'});
      [detail,results]=await Promise.all([sceneData,Promise.allSettled(item.models.map(model=>
        model.algorithm==='identity' && !model.checkpoint && !model.output_mode
          ? sceneData : api('scene',{...selection,...modelParams(model)})))]);
    } catch (error) {
      if (request===generation && !dead) { slide.innerHTML=note(error.message,true)+'<button data-retry>重试</button>'; $('[data-retry]',slide).onclick=render; }
      return;
    }
    if(request!==generation || dead) return;
    const verified = results.map((result,i)=>{
      const model=item.models[i];
      if (result.status!=='fulfilled') return {error:result.reason.message};
      const data=result.value;
      if (model.sha256 && !data.checkpoints.some(row=>row.id===model.checkpoint && row.sha256===model.sha256))
        return {error:'检查点摘要已变化'};
      return {data};
    });
    const selected = verified.findIndex(result=>result.data?.estimate_available);
    const duration=detail.config.samples/detail.config.sample_rate;
    const zoneKeys=Object.keys(zoneNames);
    slide.innerHTML=`<section class="presentation-title"><div><h2>${esc(deck.name||'场景演示')}</h2>
       <p>${esc(item.dataset)} · ${esc(detail.scene_id)} · ${detail.channels.length} MIC · ${num(duration,1)} s</p></div>
       <small>单场景结果 · ${esc(detail.config.evaluation_protocol)}</small></section>
     <div class="presentation-grid">
       <section class="panel presentation-cabin"><h3>车厢与阵列</h3><div id="cabin-picture"></div><p id="mic-info"></p>
         <small>${detail.channels.join(' · ')}</small></section>
       <section class="panel presentation-play">
         <div class="row between"><h3>四区试听</h3><label>分离模型 <select data-output>
           ${options([['reference','区域参考'],...item.models.flatMap((model,i)=>verified[i].data?.estimate_available?[[i,model.label]]:[])],selected===-1?'reference':selected)}
         </select></label></div>
         ${transport(duration,{})}${trackControl('mixture','原始混合')}
         <div class="studio-cards">
           ${zoneKeys.map(zone=>`<article class="studio-zone-card" style="--seat:var(--${zone.toLowerCase()})"><h3>${zone} · ${zoneNames[zone]}</h3>${trackControl(zone,'区域参考')}</article>`).join('')}
         </div>
       </section>
     </div>
     <section class="panel presentation-metrics"><h3>模型对比</h3>${item.models.length?item.models.map((model,i)=>{
       const result=verified[i];
       if(!result.data?.estimate_available) return `<p>${esc(model.label)} · ${esc(result.error||'暂无缓存输出')}</p>`;
       const columns=displayMetrics(result.data,item.metrics);
       return `<div><h4>${esc(model.label)}</h4>${columns.length?table(zoneKeys.map(zone=>({zone,
         ...Object.fromEntries(columns.map(column=>[column.key,column.value(zone)]))})),[['zone','输出区'],...columns.map(column=>[column.key,column.label,column.format])]):''}</div>`;
     }).join(''):note('尚未选择分离模型。')}</section>`;
    const audio=(kind,channel,model=classical[0])=>uri('/api/v2/audio',{...selection,...modelParams(model),kind,channel,encoding:'float32'});
    const state={zone:'FL',channel:detail.reference_channel,zoom:1,points:[]};
    const cabin=attachCabin(slide,detail,state,id=>{state.channel=id;studio.setTrack('mixture',audio('mixture',id));},zone=>{state.zone=zone;cabin.draw();});
    studio=mountStudio(slide,{duration,commonGain:detail.audio_gain,onTime:cabin.onTime});
    studio.setTrack('mixture',audio('mixture',detail.reference_channel));
    const pick=el('[data-output]');
    function outputs() {
      const model=item.models[pick.value];
      for (const zone of zoneKeys) {
        $(`[data-track="${zone}"] strong`,slide).textContent=model?'分离结果':'区域参考';
        studio.setTrack(zone,audio(model?'estimate':'reference',zone,model));
      }
      studio.setGroup(zoneKeys);
    }
    pick.onchange=outputs;
    outputs();
  }
  render();
  return ()=>{
    dead=true;
    generation++;
    studio?.close();
    document.removeEventListener('keydown',arrow);
    document.removeEventListener('fullscreenchange',fullscreenState);
    if (document.fullscreenElement===wrap) document.exitFullscreen().catch(()=>{});
    delete document.body.dataset.presenting;
  };
}
