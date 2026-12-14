import {$, api, esc, hero, note, num, options, panel, post, preferredDataset, table, uri, waitAction} from './ui.js';
import {attachCabin, counts, splits} from './scene.js';
import {modelLabel} from './models.js';
import {mountAnalysis, mountStudio, trackControl, transport} from './studio.js';
import {zoneNames} from './zones.js';

const zones=Object.keys(zoneNames);
const classical=[['identity','Identity'],['das','DAS'],['mvdr','MVDR']];
const noiseNames={none:'无加噪',white:'合成白噪声',ambient:'环境噪声',driving:'实录驾驶噪声',ventilation:'实录通风噪声'};
const arrayChoices=counts.map(count=>[count,`${count} MIC`]);
const modelName=model=>[model.source,(model.algorithm==='spatialnet_small'?'SpatialNet-small':
  model.algorithm==='neural_baseline_v0'?'CNN':classical.find(([id])=>id===model.algorithm)?.[1]||model.algorithm),
  model.step!=null?`${model.step} 步`:'',`${model.mic} MIC`].filter(Boolean).join(' · ');

export async function sceneLab(view,query) {
  const [catalog,{versions},library,{experiments},initial]=await Promise.all([
    api('scene-lab-catalog'),api('datasets'),api('models'),api('research'),api('scene-lab-records'),
  ]);
  if (!view.isConnected) return;
  let records=initial, template, studio, clearAnalysis, activeRun, request=0, editRevision=0, destroyed=false;
  let speech=catalog.speech;
  const available=library.filter(model=>model.exists&&!model.integrity_error&&!model.invalidation);
  const knownZone=zone=>zone in catalog.geometry.zones;
  function newSource(zone='FL',existing=[]) {
    const candidates=catalog.geometry.zones[zone].source_candidates;
    const position=candidates.find(point=>!existing.some(row=>row.position.every((value,i)=>point[i]===value))) ||
      candidates[0].map((value,i)=>i===2 ? Math.max(.1,value-.06*(1+existing.length)) : value);
    return {zone,asset:speech[existing.length % (speech.length||1)]?.id||'',position,gain_db:0};
  }
  const firstVoice=newSource();
  let draft={name:'',experiment:query.get('experiment')||'',seed:42,batch:1,seconds:2,mic:8,noise:'none',snr_db:10,
    rir:{backend:'shoebox',absorption:.45,max_order:4},
    sources:[firstVoice,newSource('FR',[firstVoice])],models:[{algorithm:'identity',mic:8},{algorithm:'das',mic:8}]};
  view.innerHTML=hero('场景实验室','','配置车厢声学场景并保存探索记录。')+`
   <div class="scene-lab-layout"><div class="stack">
    ${panel('folder','已有数据集场景','',versions.length?`<div class="toolbar">
      <label>数据集 <select id="lab-dataset">${options(versions.map(row=>row.id),preferredDataset(versions).id)}</select></label>
      <label>划分 <select id="lab-split">${options(splits,'val')}</select></label>
      <label>场景编号 <input id="lab-existing-scene" value="val-000000" maxlength="24"></label>
      <label>阵列 <select id="lab-existing-mic">${options(arrayChoices,8)}</select></label>
      <a class="chip" data-nav id="lab-open-scene" href="/scene">打开试听</a></div>`:note('当前没有可读取的冻结场景。'))}
    ${panel('target','自定义探索场景','',`<form id="lab-form"></form>`)}
   </div><div class="stack">
    ${panel('folder','模板与记录','',`<div id="lab-records"></div>`)}
    ${panel('chart','探索结果','',`<div id="lab-outcome">${note('选择一份记录查看四区试听及模型结果。')}</div>`)}
   </div></div>`;
  const el=selector=>$(selector,view);
  const form=el('#lab-form'), recordList=el('#lab-records'), outcome=el('#lab-outcome');
  function openLink() {
    el('#lab-open-scene').href=uri('/scene',{dataset:el('#lab-dataset').value,split:el('#lab-split').value,
      scene:el('#lab-existing-scene').value.trim(),mic:el('#lab-existing-mic').value,algorithm:'identity',checkpoint:''});
  }
  if (versions.length) {
    for (const id of ['#lab-dataset','#lab-existing-scene','#lab-existing-mic']) el(id).onchange=openLink;
    el('#lab-split').onchange=()=>{el('#lab-existing-scene').value=`${el('#lab-split').value}-000000`;openLink();};
    el('#lab-existing-scene').oninput=openLink;
    openLink();
  }

  function choice(speaker) {
    const rows=speech.map(row=>[row.id,`${row.label} · ${row.seconds} s`]);
    if (speaker.asset && !rows.some(([key])=>key===speaker.asset)) rows.unshift([speaker.asset,speaker.label||'已选索引素材']);
    return options([['','选择单声道语音'],...rows],speaker.asset);
  }

  const modelOptions=mic=>[...classical,...available.filter(model=>model.mic_count===mic).map(model=>[model.id,modelLabel(model)])];
  function formMarkup() {
    form.innerHTML=`<div class="lab-fields">
      <label>探索记录名称 <input name="name" value="${esc(draft.name)}" maxlength="80" required></label>
      <label>关联项目实验 <select name="experiment">${options([['','不关联'],...experiments.map(row=>[row.experiment_id,`${row.number||row.experiment_id} · ${row.title||''}`])],draft.experiment)}</select></label>
      <label>车厢显示阵列 <select name="mic">${options(arrayChoices,draft.mic)}</select></label>
      <label>时长（秒） <input name="seconds" type="number" min=".5" max="4" step=".1" value="${draft.seconds}" required></label>
      <label>随机种子 <input name="seed" type="number" min="0" max="4294967292" value="${draft.seed}" required></label>
      <label>生成场景数 <input name="batch" type="number" min="1" max="4" value="${draft.batch}" required></label>
      <label>仿真后端 <select name="backend">${options([['shoebox','鞋盒反射模型'],['free_field','自由场']],draft.rir.backend)}</select></label>
      <label>吸收系数 <input name="absorption" type="number" min=".05" max="1" step=".01" value="${draft.rir.absorption}" ${draft.rir.backend==='free_field'?'disabled':''} required></label>
      <label>反射阶数 <input name="max_order" type="number" min="0" max="6" value="${draft.rir.max_order}" ${draft.rir.backend==='free_field'?'disabled':''} required></label>
      <label>噪声类型 <select name="noise">${options(catalog.noise.map(value=>[value,noiseNames[value]]),draft.noise)}</select></label>
      <label>物理 M0 SNR（dB） <input name="snr_db" type="number" min="-10" max="35" value="${draft.snr_db ?? 10}" ${draft.noise==='none'?'disabled':''} required></label>
    </div><div class="lab-sources"><h3>说话人</h3>
      <div class="row"><label>查找本地语音 <input type="search" id="lab-speech-query" maxlength="100" placeholder="素材编号"></label>
        <button type="button" data-search>查找</button><small data-search-status aria-live="polite">${speech.length?'':'本地索引中没有可选语音。'}</small></div>
      ${draft.sources.map((row,i)=>`<fieldset data-source="${i}"><legend>说话人 ${i+1}</legend><div class="lab-fields">
        <label>区域 <select name="zone">${options(zones.map(zone=>[zone,`${zone} · ${zoneNames[zone]}`]),row.zone)}</select></label>
        <label class="lab-asset">语音素材 <select name="asset" required>${choice(row)}</select></label>
        <label>相对增益（dB） <input name="gain_db" type="number" min="-24" max="12" step=".5" value="${row.gain_db}" required></label>
        ${['x','y','z'].map((axis,j)=>`<label>${axis}（m） <input name="${axis}" type="number" min=".001" max="${catalog.geometry.dimensions[j]-.001}" step="any" value="${row.position[j]}" required></label>`).join('')}
      </div><button type="button" data-remove-source ${i===0&&draft.sources.length===1?'disabled':''}>移除说话人</button></fieldset>`).join('')}
      <button type="button" data-add-source ${draft.sources.length>=5?'disabled':''}>添加说话人</button></div>
    <div class="lab-models"><h3>CPU 测试模型</h3><small>检查点使用完整模型输出。每个模型可以选择独立阵列。</small>
      ${draft.models.map((row,i)=>`<fieldset data-model="${i}"><legend>模型 ${i+1}</legend><div class="lab-fields">
        <label>模型阵列 <select name="model_mic">${options(arrayChoices,row.mic)}</select></label>
        <label class="lab-asset">算法 / 检查点 <select name="model_key">${options(modelOptions(row.mic),row.checkpoint||row.algorithm)}</select></label>
        </div><button type="button" data-remove-model ${draft.models.length===1?'disabled':''}>移除模型</button></fieldset>`).join('')}
      <button type="button" data-add-model ${draft.models.length>=4?'disabled':''}>添加模型</button>
    </div><div class="row lab-actions">
      <button type="button" data-lab-preview>核对参数</button><button type="button" data-lab-save>保存模板</button>
      <button class="primary" type="submit">生成并运行 CPU 测试</button>
      <button type="button" data-lab-replay ${template?'':'hidden'}>按已保存模板复现</button>
    </div><p data-lab-status role="status"></p><div data-lab-preview-text></div>`;
  }

  function syncDraft() {
    const value=name=>form.elements[name].value;
    Object.assign(draft,{name:value('name'),experiment:value('experiment'),seconds:Number(value('seconds')),
      batch:Number(value('batch')),seed:Number(value('seed')),mic:Number(value('mic')),noise:value('noise'),snr_db:Number(value('snr_db')),
      rir:{backend:value('backend'),absorption:Number(value('absorption')),max_order:Number(value('max_order'))}});
    draft.sources=Array.from(form.querySelectorAll('[data-source]'),(node,index)=>{
      const field=name=>$(`[name="${name}"]`,node).value, asset=field('asset');
      return {zone:field('zone'),asset,label:speech.find(row=>row.id===asset)?.label||draft.sources[index]?.label,
        position:['x','y','z'].map(axis=>Number(field(axis))),gain_db:Number(field('gain_db'))};
    });
    draft.models=Array.from(form.querySelectorAll('[data-model]'),node=>{
      const mic=Number($('[name=model_mic]',node).value), id=$('[name=model_key]',node).value;
      const model=available.find(row=>row.id===id && row.mic_count===mic);
      return model ? {mic,algorithm:model.model,checkpoint:model.id,sha256:model.sha256} :
        {mic,algorithm:classical.some(([key])=>key===id)?id:'identity'};
    });
  }
  function reviewStatus(message,error=false) {
    const status=$('[data-lab-status]',form);
    status.textContent=message;
    status.classList.toggle('error',error);
  }
  function bindForm() {
    formMarkup();
    form.oninput=event=>{
      if (event.target.id==='lab-speech-query') return;
      editRevision++;
      template=undefined;
      $('[data-lab-replay]',form).hidden=true;
      $('[data-lab-preview-text]',form).replaceChildren();
    };
    form.onchange=event=>{
      const input=event.target;
      const section=input.closest('[data-source]');
      if(input.id==='lab-speech-query') return;
      syncDraft();
      if(input.name==='zone' && section && knownZone(input.value)) {
        const index=Number(section.dataset.source);
        draft.sources[index].position=newSource(input.value,draft.sources.filter((_,i)=>i!==index)).position;
      }
      if(['backend','zone','noise','model_mic'].includes(input.name)) {
        const selector=section?`[data-source="${section.dataset.source}"] [name="${input.name}"]`:
          input.closest('[data-model]')?`[data-model="${input.closest('[data-model]').dataset.model}"] [name="${input.name}"]`:
          `[name="${input.name}"]`;
        bindForm(); $(selector,form)?.focus();
      }
    };
    const edit=(selector,fn)=>$(selector,form).onclick=()=>{syncDraft();editRevision++;template=undefined;fn();bindForm();};
    edit('[data-add-source]',()=>draft.sources.push(newSource(zones[draft.sources.length%4],draft.sources)));
    edit('[data-add-model]',()=>draft.models.push({mic:draft.mic,algorithm:'mvdr'}));
    for(const button of form.querySelectorAll('[data-remove-source],[data-remove-model]')) button.onclick=()=>{
      syncDraft(); editRevision++; template=undefined;
      const item=button.closest('fieldset');
      if (item.hasAttribute('data-source')) draft.sources.splice(Number(item.dataset.source),1);
      else draft.models.splice(Number(item.dataset.model),1);
      bindForm();
    };
    $('[data-search]',form).onclick=async()=>{
      const query=$('#lab-speech-query',form).value.trim(), status=$('[data-search-status]',form);
      try {
        const result=await api('scene-lab-catalog',{q:query});
        if (!status.isConnected) return;
        syncDraft();speech=result.speech;
        for (const node of form.querySelectorAll('[data-source]')) $('select[name=asset]',node).innerHTML=choice(draft.sources[Number(node.dataset.source)]);
        status.textContent=`${speech.length} 个匹配素材`;
      } catch (error) { status.textContent=error.message; }
    };
    $('[data-lab-preview]',form).onclick=async()=>{
      if(!form.reportValidity())return;
      syncDraft();
      const revision=editRevision;
      try {
        const plan=await post('scene-lab-preview',draft);
        if (destroyed || revision!==editRevision) return;
        const spec=plan.spec;
        $('[data-lab-preview-text]',form).innerHTML=`<div class="notice"><p>${spec.batch} 个场景 · 每个 ${spec.seconds} s · ${spec.sources.length} 位说话人 · 物理 M0 参考</p>
          <p>${spec.models.map(model=>esc(modelName(model))).join(' / ')}</p>
          <p>${spec.sources.map(source=>esc(`${source.zone} (${source.position.join(', ')}) m · ${source.label}`)).join(' / ')}</p></div>`;
        reviewStatus('探索参数核对通过。');
      } catch(error) { reviewStatus(error.message,true); }
    };
    $('[data-lab-save]',form).onclick=async()=>{
      if(!form.reportValidity())return;
      syncDraft();
      const revision=editRevision;
      try {
        const saved=await post('scene-lab-save',draft);
        if (destroyed) return;
        if (revision!==editRevision) { await refreshRecords(); return; }
        template=saved.id;
        $('[data-lab-replay]',form).hidden=false;
        reviewStatus('模板已保存在本机。');
        await refreshRecords();
      } catch(error) { reviewStatus(error.message,true); }
    };
    $('[data-lab-replay]',form).onclick=()=>run({template});
    form.onsubmit=event=>{event.preventDefault();syncDraft();run(draft);};
  }
  let busy=false;
  async function run(data) {
    if (busy) return;
    busy=true;
    const buttons=[...form.querySelectorAll('[type=submit],[data-lab-replay]')];
    buttons.forEach(button=>button.disabled=true);
    reviewStatus('正在提交探索性 CPU 任务…');
    try {
      const {task}=await post('scene-lab-run',data);
      const summary=await waitAction(task,()=>destroyed,progress=>reviewStatus(`正在生成与测试 · ${progress.done||0} / ${progress.total||'—'}`));
      if (destroyed || !summary) return;
      reviewStatus(summary.failed_outputs?`探索已结束，${summary.failed_outputs} 项模型输出失败。`:'探索性运行已完成。');
      await refreshRecords();
      await openResult(summary.id);
    } catch(error) {
      if (!destroyed) { reviewStatus(error.message,true); await refreshRecords().catch(()=>{}); }
    } finally {
      busy=false;
      form.querySelectorAll('[type=submit],[data-lab-replay]').forEach(button=>button.disabled=false);
    }
  }

  async function refreshRecords() {
    records=await api('scene-lab-records');
    if (!destroyed) drawRecords();
  }
  function drawRecords() {
    recordList.innerHTML=`<label>已保存模板 <select data-template>${options([['','选择模板'],...records.templates.map(row=>[row.id,row.name])],template)}</select></label>
    <div class="lab-histories">${records.runs.map(row=>`<div class="row"><button data-result="${row.id}" ${row.status!=='completed'?'disabled':''}>${esc(row.name)}</button>
       <small>${row.batch} 场景 · ${({completed:'已完成',running:'CPU 运行中',failed:'失败'})[row.status]||row.status}</small>${row.error?note(row.error,true):''}</div>`).join('')||'<small>暂无探索记录。</small>'}</div>`;
    $('[data-template]',recordList).onchange=event=>{
      const saved=records.templates.find(row=>row.id===event.target.value);
      if (!saved) return;
      editRevision++;
      template=saved.id;
      draft=structuredClone(saved.plan.spec);
      bindForm();
      reviewStatus('已载入模板，可按原配置复现。');
    };
    for (const button of recordList.querySelectorAll('[data-result]')) button.onclick=()=>openResult(button.dataset.result);
  }

  function clearResult() {
    studio?.close();studio=undefined;
    clearAnalysis?.();clearAnalysis=undefined;
  }
  async function openResult(id) {
    clearResult();
    const generation=++request;
    outcome.innerHTML=note('正在读取探索记录…');
    try {
      activeRun=await api('scene-lab-result',{id});
      if (destroyed||generation!==request) return;
      history.replaceState({},'',uri('/scene-lab',{run:id,...(query.get('experiment')?{experiment:query.get('experiment')}:{})}));
      const spec=activeRun.plan.spec;
      const associated=experiments.find(row=>row.experiment_id===spec.experiment);
      outcome.innerHTML=`<div class="row between"><strong>${esc(spec.name)}</strong><span class="badge">探索性场景</span></div>
        ${associated?`<a data-nav href="${esc(uri('/experiments',{id:spec.experiment}))}">${esc(associated.number||associated.title)} · 关联研究</a>`:''}
        <label>切换生成场景 <select id="lab-event">${options(activeRun.events.map(event=>[event.index,`场景 ${event.index+1} · 种子 ${event.seed}`]))}</select></label>
        <div id="lab-event-data"></div>`;
      el('#lab-event').onchange=event=>showEvent(Number(event.target.value));
      showEvent(0);
    } catch(error) { if(!destroyed&&generation===request)outcome.innerHTML=note(error.message,true); }
  }

  function showEvent(index) {
    clearResult();
    const target=el('#lab-event-data'), {plan,geometry,events,id}=activeRun;
    const event=events.find(row=>row.index===index);
    const layout=geometry.layouts[plan.spec.mic];
    const duration=event.samples/event.sample_rate;
    const complete=event.models.map((model,i)=>model.zones?[i,modelName(model.model)]:null).filter(Boolean);
    const detail={geometry,speakers:event.speakers,channels:layout.channel_ids,
      reference_channel:layout.channel_ids[layout.reference_channel],config:{evaluation_protocol:plan.reference,sample_rate:event.sample_rate},
      zones:zones.map(id=>({id}))};
    target.innerHTML=`<p class="muted">${esc(plan.reference)} · ${num(duration,1)} s · ${event.noise?`M0 实测 SNR ${num(event.noise.measured_snr_db,2)} dB`:'无加噪'}</p>
      <div class="lab-result-cabin"><div id="cabin-picture"></div><p id="mic-info"></p></div>
      ${transport(duration,{})}
      ${trackControl('mixture','原始混合')}
      <label>试听分离输出 <select data-lab-model>${options([['','区域参考'],...complete])}</select></label>
      <div class="studio-cards">${zones.map(zone=>`<article class="studio-zone-card" style="--seat:var(--${zone.toLowerCase()})">
       <h3>${zone} · ${zoneNames[zone]}</h3>${trackControl(zone,'区域参考')}</article>`).join('')}</div>
      <details class="lab-result-detail"><summary>模型分区结果</summary>${event.models.map(result=>`<p><strong>${esc(modelName(result.model))}</strong><br>
        <small>${esc(result.model.channel_ids.join(', '))} · SI-SDRi 基线 ${result.model.baseline_native_channel==='M0'?'物理 M0':`${esc(result.model.baseline_native_channel)} 混合按公开代表点时延对齐至物理 M0`}</small></p>${
        result.failure?note(result.failure,true):table(result.zones,[['zone','区域'],['active','发声',value=>value?'有参考':'空区'],
          ['si_sdr_db','SI-SDR（dB）',num],['si_sdri_db','SI-SDRi（dB）',num],['residual_power','空区残余功率',value=>value==null?'—':value.toExponential(3)]])}`).join('')}</details>
      <details class="lab-result-detail"><summary>信号分析</summary><div data-lab-analysis></div></details>`;
    const audio=(kind,channel,model)=>uri('/api/v2/scene-lab-audio',{id,event:index,kind,channel,...(model!=null?{model}:{})});
    const state={zone:'FL',zoom:1,channel:detail.reference_channel,points:[]};
    const analysis=$('[data-lab-analysis]',target), select=$('[data-lab-model]',target);
    const cabin=attachCabin(target,detail,state,channel=>{
      state.channel=channel;studio.setTrack('mixture',audio('mixture',channel));changed();
    },zone=>{state.zone=zone;cabin.draw();changed();});
    studio=mountStudio(target,{duration,commonGain:.25,onTime:time=>{
      cabin.onTime(time); $('[data-analysis-cursor]',analysis)?.move(time);
    }});
    function changed(){analysis.dispatchEvent(new Event('studio-signal-change'));}
    function outputs() {
      for (const zone of zones) {
        $(`[data-track="${zone}"] strong`,target).textContent=select.value?'分离输出':'区域参考';
        studio.setTrack(zone,select.value?audio('estimate',zone,select.value):audio('reference',zone));
      }
      studio.setGroup(zones);
      changed();
    }
    studio.setTrack('mixture',audio('mixture',state.channel));
    select.onchange=outputs; outputs();
    analysis.parentElement.ontoggle=()=>{
      if (!analysis.parentElement.open || analysis.children.length) return;
      clearAnalysis=mountAnalysis(analysis,{duration,referenceName:plan.reference,studio,getSignals:()=>({
        mixture:audio('mixture',state.channel),reference:audio('reference',state.zone),
        a:select.value?audio('estimate',state.zone,select.value):null,b:null,
      })});
    };
  }
  bindForm();
  drawRecords();
  if(query.get('run')) openResult(query.get('run'));
  return ()=>{destroyed=true;request++;clearResult();};
}
