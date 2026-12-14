import {zoneNames as names} from './zones.js';
import {inferenceFlow, variantName} from './inference.js';
import {mountModelPicker} from './models.js';
import {mountStudio, trackControl, transport, mountAnalysis} from './studio.js';
import {post, waitAction, $, api, esc, hero, note, num, options, panel, preferredDataset, table, uri} from './ui.js';

export const algorithms = [['identity','Identity'], ['das','DAS'], ['mvdr','MVDR'], ['neural_baseline_v0','CNN · neural_baseline_v0'], ['spatialnet_small','SpatialNet-small']];
export const counts = [2,3,4,6,8];
const isNeural = id => ['neural_baseline_v0','spatialnet_small'].includes(id);
export const splits = [['train','训练集'],['val','验证集'],['test','测试集']];
const zones = Object.keys(names);
const fields = ['dataset','split','scene','mic','algorithm','checkpoint','output_mode'];
const read = (store, key, fallback) => { try { return JSON.parse(store.getItem(key)) ?? fallback; } catch { return fallback; } };
const coordinates = position => Array.isArray(position) && position.length === 3 && position.every(Number.isFinite) ? position : null;
const printPosition = position => coordinates(position) ? `(${position.map(value=>num(value,3)).join(', ')}) m` : '坐标缺失';
const color = zone => zones.includes(zone) ? `var(--${zone.toLowerCase()})` : 'var(--muted)';

function evaluationMic(detail) {
  return /^physical-(M\d+)-reverberant-v\d+$/.exec(detail.config.evaluation_protocol)?.[1];
}

function activityName(row) {
  if (!row) return '未知';
  if (!row.active) return row.occupied ? '在座静音' : '空区';
  return row.activity?.length ? `发声 ${num(row.activity.filter(Boolean).length/row.activity.length*100,0)}%` : '有参考信号';
}

function geometryItems(detail) {
  const microphones = Object.entries(detail.geometry.microphones).map(([name, position])=>({
    type:'mic', id:name, name, position, active:detail.channels.includes(name),
    description:`${detail.channels.includes(name)?'已启用':'未启用'}${evaluationMic(detail)===name?' · 评价参考':''}${detail.reference_channel===name?' · 阵列参考':''}`
  }));
  const speakers = detail.speakers.map((speaker,index)=>({
    ...speaker, position:coordinates(speaker.position), type:'speaker', id:`source-${index}`, name:`说话人 ${index+1}`,
    description:zones.includes(speaker.zone)?`${speaker.zone} · ${names[speaker.zone]}`:'区域归属未知'
  }));
  return [...microphones,...speakers];
}

function cabinMarkup(detail, items, {showAll, zoom, zone, points, selected, channel}) {
  const [width,length] = detail.geometry.dimensions;
  const factor = Math.min(210/width, 316/length);
  const left = (360 - width * factor)/2, top = (428 - length * factor)/2;
  const px = x => left + x*factor, py = y => top + y*factor;
  const [viewWidth,viewHeight] = [360/zoom,428/zoom];
  const sections = Object.entries(detail.geometry.zones).map(([id, value])=>{
    const [min,max] = value.bounds;
    const [seatX,seatY] = value.seat;
    const x = px(min[0]), y = py(min[1]);
    const w = (max[0]-min[0])*factor, h = (max[1]-min[1])*factor;
    return `<g class="studio-zone-map" data-zone="${id}" role="button" tabindex="0" aria-label="${id} ${names[id]}，设为目标区域" aria-pressed="${id===zone}" style="--seat:${color(id)}">
      <rect class="studio-boundary" x="${x}" y="${y}" width="${w}" height="${h}"></rect>
      <rect class="studio-seat" x="${px(seatX)-25}" y="${py(seatY)-21}" width="50" height="42" rx="11"></rect>
      <text x="${id.endsWith('L')?x+13:x+w-13}" y="${y+h-13}" text-anchor="${id.endsWith('L')?'start':'end'}">${id}</text>
    </g>`;
  }).join('');
  const visible = items.filter(item=>coordinates(item.position) && (item.type!=='mic' || showAll || item.active || item.id===evaluationMic(detail)));
  const mics = visible.filter(item=>item.type==='mic');
  const rows = [true,false].map(front=>mics.filter(item=>(item.position[1]<length/2)===front).sort((a,b)=>a.position[0]-b.position[0]));
  const labels = new Map();
  for (const [index,row] of rows.entries()) {
    if (!row.length) continue;
    const y = index ? Math.max(...row.map(item=>py(item.position[1])))+31 : Math.min(...row.map(item=>py(item.position[1])))-31;
    row.forEach((item,n)=>labels.set(item.id,[180+(n-(row.length-1)/2)*42,y]));
  }
  const markers = visible.map(item=>{
    const [x,y] = [px(item.position[0]),py(item.position[1])];
    const label = labels.get(item.id);
    return `<g class="studio-marker ${item.type} ${item.active?'active':''}" ${item.type==='mic'?`data-microphone="${esc(item.id)}"`:''}
      data-geometry-item="${esc(item.id)}" data-position="${esc(item.position.join(','))}" role="button" tabindex="0"
      aria-pressed="${item.id===selected || item.id===channel || points.includes(item.id)}"
      aria-label="${esc(`${item.name}，${printPosition(item.position)}，${item.description}`)}" style="--marker-color:${item.type==='speaker'?color(item.zone):'var(--blue)'}">
      <title>${esc(`${item.name} · ${printPosition(item.position)} · ${item.description}`)}</title>
      ${label?`<path d="M${x},${y} L${label.join(',')}"></path><rect x="${label[0]-18}" y="${label[1]-11}" width="36" height="22" rx="6"></rect><text x="${label[0]}" y="${label[1]+4}" text-anchor="middle">${esc(item.id)}</text>`:''}
      <circle class="studio-marker-hit" cx="${x}" cy="${y}" r="10"></circle>
      <circle class="studio-position" cx="${x}" cy="${y}" r="${item.type==='speaker'?7:4.5}"></circle>
      ${item.type==='speaker'?`<text x="${x+10}" y="${y-8}">S${esc(item.id.slice(7)*1+1)}</text>`:''}
    </g>`;
  }).join('');
  const measured = points.map(id=>items.find(item=>item.id===id)).filter(item=>coordinates(item?.position));
  const ruler = measured.length===2 ? `<path class="studio-ruler" d="M${px(measured[0].position[0])},${py(measured[0].position[1])} L${px(measured[1].position[0])},${py(measured[1].position[1])}"></path>` : '';
  return `<svg class="studio-cabin" viewBox="${(360-viewWidth)/2} ${(428-viewHeight)/2} ${viewWidth} ${viewHeight}" role="group" aria-label="车厢俯视图">
    <text class="studio-map-text" x="180" y="35" text-anchor="middle">↑ 车头</text>
    <rect class="studio-cabin-outline" x="${left-6}" y="${top-6}" width="${width*factor+12}" height="${length*factor+12}" rx="20"></rect>
    ${sections}${ruler}${markers}
    <text class="studio-map-text" x="180" y="410" text-anchor="middle">↓ 车尾 · ${num(width,2)} × ${num(length,2)} m</text>
  </svg>`;
}

export function attachCabin(root, detail, state, selectChannel, selectZone) {
  const items = geometryItems(detail);
  const picture = $('#cabin-picture',root), inspector = $('#mic-info',root);
  const list = $('#cabin-object',root), measure = $('#cabin-measure-result',root);
  const visible = () => items.filter(item=>item.type!=='mic'||state.showAll||item.active||item.id===evaluationMic(detail));
  function describe(time) {
    for (const source of items.filter(row=>row.type==='speaker' && Array.isArray(row.active_intervals))) {
      const marker=picture.querySelector(`[data-geometry-item="${source.id}"]`);
      const sample=time*detail.config.sample_rate;
      if (!marker) continue;
      const speaking=String(source.active_intervals.some(([start,end])=>sample>=start && sample<end));
      if (marker.dataset.speaking!==speaking) marker.dataset.speaking=speaking;
    }
    const item = items.find(row=>row.id===state.selected);
    const knownZones = detail.zones.map(row=>row.id);
    const atTime = Array.isArray(item?.active_intervals)
      ? item.active_intervals.some(([start,end])=>time*detail.config.sample_rate>=start && time*detail.config.sample_rate<end)
      : null;
    const next = item ? `${item.name} · ${printPosition(item.position)} · ${item.description}${item.type==='speaker'?
      ` · ${atTime!==null?(atTime?'正在发声':'当前静音'):knownZones.includes(item.zone)?'仅有分区发声记录':'发声状态未知'}`:''}` : '选择麦克风或说话人查看坐标';
    if (inspector.textContent !== next) inspector.textContent = next;
  }
  function draw() {
    const focused = document.activeElement?.dataset;
    picture.innerHTML = cabinMarkup(detail, items, state);
    if (list) list.innerHTML = options([['','选取对象'],...visible().map(item=>[item.id,`${item.name} · ${printPosition(item.position)}`])],state.selected);
    const [a,b] = state.points.map(id=>items.find(item=>item.id===id));
    if (measure) measure.textContent = a && b ? `${a.name} → ${b.name} · 平面 ${num(Math.hypot(a.position[0]-b.position[0],a.position[1]-b.position[1]),3)} m · 三维 ${num(Math.hypot(...a.position.map((p,i)=>p-b.position[i])),3)} m` :
      a ? `起点 ${a.name} · 请选择终点` : state.measure ? '请选择两个有坐标的对象' : '';
    describe(state.time || 0);
    if (focused?.geometryItem || focused?.zone) picture.querySelector(focused.geometryItem? `[data-geometry-item="${CSS.escape(focused.geometryItem)}"]`:`[data-zone="${CSS.escape(focused.zone)}"]`)?.focus();
  }
  function pickItem(id) {
    state.selected = id;
    const item = items.find(row=>row.id===id);
    if (item && state.measure && coordinates(item.position)) {
      if (state.points.length===2) state.points=[];
      if (!state.points.includes(id)) state.points.push(id);
    }
    if (!state.measure && item?.type==='mic' && item.active) selectChannel(id);
    draw();
  }
  function onActivation(event) {
    const marker = event.target.closest('[data-geometry-item]');
    if (marker) pickItem(marker.dataset.geometryItem);
    else {
      const zone = event.target.closest('[data-zone]')?.dataset.zone;
      if (zone) selectZone(zone);
    }
  }
  picture.onclick = onActivation;
  picture.onkeydown = event=>{ if (['Enter',' '].includes(event.key) && event.target.matches('[role="button"]')) {
    event.preventDefault(); onActivation(event);
  } };
  if (list) list.onchange = () => pickItem(list.value);
  const all = $('#all-mics',root), zoom = $('#cabin-zoom',root), ruler = $('#cabin-measure',root);
  if (all) all.onchange = event=>{ state.showAll=event.target.checked; draw(); };
  if (zoom) zoom.onchange = event=>{ state.zoom=Number(event.target.value); draw(); };
  if (ruler) ruler.onclick = event=>{
    state.measure=!state.measure; state.points=[];
    event.currentTarget.setAttribute('aria-pressed',String(state.measure)); draw();
  };
  draw();
  return {draw, onTime:time=>{state.time=time;describe(time);}};
}

export async function scene(view, query) {
  const [{versions:available},library] = await Promise.all([api('datasets'),api('models')]);
  if (!view.isConnected) return;
  view.innerHTML = hero('场景试听','Scene Explorer','在同一场景查看真实几何、四区波形与成对输出。');
  if (!available.length) { view.innerHTML += note('当前没有可读取的场景数据集。'); return; }
  const stored = read(sessionStorage,'zonepick.scene',{});
  if (query.has('split') && !query.has('scene')) delete stored.scene;
  const state = {dataset:preferredDataset(available).id,split:'val',mic:8,algorithm:'identity',checkpoint:'',...stored,
    ...Object.fromEntries(fields.filter(key=>query.has(key)).map(key=>[key,query.get(key)]))};
  const secondary = {...read(sessionStorage,'zonepick.scene.b',{}),
    ...Object.fromEntries(fields.filter(key=>query.has(`baseline_${key}`)).map(key=>[key,query.get(`baseline_${key}`)]))};
  const sourceExperiment = query.get('experiment');
  if (!available.some(row=>row.id===state.dataset)) state.dataset=available[0].id;
  if (!splits.some(([id])=>id===state.split)) state.split='val';
  state.mic = counts.includes(Number(state.mic)) ? Number(state.mic) : 8;
  if (!algorithms.some(([id])=>id===state.algorithm)) state.algorithm='identity';
  state.scene ||= `${state.split}-000000`;
  delete state.calibration_id;
  const variantsFor = checkpoint=>[...new Map(library.filter(row=>row.id===checkpoint)
    .flatMap(row=>row.inference_variants||[]).map(variant=>[variant.id,variant])).values()];
  const outputChoices = checkpoint=>[['deployment','完整模型'],...variantsFor(checkpoint).map(row=>[row.id,variantName(row,library)])];
  if (query.has('checkpoint') && !query.has('output_mode')) state.output_mode='deployment';
  if (!outputChoices(state.checkpoint).some(([key])=>key===state.output_mode)) state.output_mode='deployment';
  const position = {zone:zones.includes(query.get('zone'))?query.get('zone'):'FL',zoom:1,showAll:false,channel:'',points:[],measure:false,time:0};
  const settings = {};
  let detail, token=0, studio, cleanupAnalysis, comparison, abSide='a', listeningKind='estimate', bKind='', cardLayout='cards';
  let pendingSide = false;
  view.innerHTML += `<div class="panel toolbar studio-scene-picker">
    <label>数据集 <select id="dataset">${options(available.map(v=>v.id),state.dataset)}</select></label>
    <label>数据划分 <select id="split">${options(splits,state.split)}</select></label>
    <label>场景编号 <input id="scene-id" list="scene-list" value="${esc(state.scene)}" size="15"><datalist id="scene-list"></datalist></label>
    <button id="scene-find">查找</button><button id="scene-random">随机场景</button>
    <div class="field">MIC 布局 <span class="segments" id="mic-buttons"></span></div>
    <label>算法 / 模型 <select id="algorithm">${options(algorithms,state.algorithm)}</select></label>
    <label id="checkpoint-label" hidden>检查点 <select id="checkpoint"></select></label>
    <label id="output-label" hidden>试听对象 <select id="output-mode">${options(outputChoices(state.checkpoint),state.output_mode)}</select></label>
  <a class="chip" data-nav href="/scene-lab">场景实验室</a>
  <a class="chip" data-nav id="scene-present" href="/presentation">成果演示</a>
  </div><div id="scene-content"></div>`;
  const el = selector=>$(selector,view);
  const results = el('#scene-content');
  const audio = (kind, channel, selection = state, raw = true) => uri('/api/v2/audio',{
    ...Object.fromEntries(fields.filter(key=>selection[key]!=null).map(key=>[key,selection[key]])),kind,channel,
    ...(raw?{encoding:'float32'}:{})
  });
  function listScenes() {
    const size = available.find(row=>row.id===state.dataset).config.counts[state.split];
    el('#scene-list').innerHTML = options(Array.from({length:size},(_,i)=>`${state.split}-${String(i).padStart(6,'0')}`));
    return size;
  }
  function route() {
    const baseline = Object.fromEntries(['mic','algorithm','checkpoint','output_mode'].filter(key=>secondary[key]).map(key=>[`baseline_${key}`,secondary[key]]));
    const selection = {...state,...baseline,zone:position.zone,...(sourceExperiment?{experiment:sourceExperiment}:{})};
    history.replaceState({},'',uri('/scene',selection));
    el('#scene-present').href=uri('/presentation',selection);
  }
  function disposeStudio(remember) {
    cleanupAnalysis?.(); cleanupAnalysis = undefined;
    if (studio) { settings.time = remember ? studio.time() : 0; studio.close(); studio=undefined; }
  }

  function display() {
    position.channel = detail.channels.includes(position.channel) ? position.channel : detail.reference_channel;
    const choose = isNeural(state.algorithm);
    el('#checkpoint-label').hidden = !choose;
    el('#output-label').hidden = !choose;
    const candidates=detail.checkpoints.filter(c=>c.exists).map(c=>library.find(row=>row.id===c.id)||c);
    mountModelPicker(el('#checkpoint'),candidates.filter(row=>!row.integrity_error),{value:state.checkpoint});
    const items = [
      ['语种',detail.language],['说话人数',detail.speakers.length],['SNR',detail.snr_db==null?'无加噪':`${num(detail.snr_db)} dB`],
      ['重叠率',detail.overlap==null?'—':`${num(detail.overlap*100,1)}%`],['RIR',detail.rir?`${detail.rir.backend} · α ${detail.rir.absorption}`:'—'],
      ['噪声来源',detail.noise || '无'],['仿真域',detail.config.domain],['评价参考',detail.config.evaluation_protocol]
    ].map(([name,value])=>({name,value}));
    const variant = variantsFor(state.checkpoint).find(item=>item.id===state.output_mode);
    const outputName = variant?variantName(variant,library):'完整模型';
    const source = candidates.find(row=>row.id===state.checkpoint);
    const flow=choose&&source?inferenceFlow(source.model,variant?.operation==='ablate'?null:
      variant?outputName:source.training_calibration?'内置固定增益':null):'';
    const duration = detail.config.samples/detail.config.sample_rate;
    const crosstalk = detail.coupling ? table(detail.coupling.map((values,index)=>({
      zone:zones[index], ...Object.fromEntries(zones.map((zone,i)=>[zone,num(values[i],4)]))
    })),[['zone','输出区 / 参考区'],...zones.map(zone=>[zone,zone])]) : note('当前场景暂无输出串扰记录。');
    const list = detail.zones.map(row=>`<article class="studio-zone-card" data-card="${row.id}" style="--seat:${color(row.id)}">
      <div class="studio-card-heading"><div><h3>${row.id} · ${names[row.id]}</h3><small>${activityName(row)}</small></div>
      <button data-focus-zone="${row.id}" aria-pressed="${row.id===position.zone}">设为目标</button></div>
      <div class="studio-zone-stats"><span>SI-SDR <b>${num(row.si_sdr_db)}</b> dB</span><span>SI-SDRi <b>${num(row.si_sdri_db)}</b> dB</span></div>
      ${trackControl(`reference-${row.id}`,'区域参考')}
      ${detail.estimate_available ? trackControl(`estimate-${row.id}`,`A · ${choose?outputName:state.algorithm}`) : '<small>暂无 A 模型输出</small>'}
      <details><summary>幅度与文件</summary>
      ${row.amplitude?`<small>有符号投影 ${num(row.amplitude.signed_gain)} · RMS 比 ${num(row.amplitude.rms_ratio)}
      · 极性 ${row.amplitude.polarity_reversed==null?'不适用':row.amplitude.polarity_reversed?'反向':'未反向'}
      · 输出峰值 ${num(row.amplitude.peak)} · 削波比例 ${num(100*row.amplitude.clip_fraction,3)}%</small>`:''}
      ${detail.estimate_available?`<a href="${esc(audio('estimate',row.id))}" download="${esc(state.scene)}-${row.id}.wav">下载浮点 WAV</a>`:''}</details></article>`).join('');
    results.innerHTML = `<div class="studio-layout"><div class="studio-spatial stack">
      ${panel('car','车厢布局','',`<div class="row between"><span class="chip">${detail.channels.length} MIC</span><div class="row">
      <label class="studio-inline">缩放 <select id="cabin-zoom" aria-label="车厢缩放">${options([[1,'100%'],[1.2,'120%'],[1.55,'155%']],position.zoom)}</select></label>
      <button id="cabin-measure" aria-pressed="${position.measure}">测距</button></div></div>
      <div id="cabin-picture"></div>
      <div class="studio-cabin-inspect"><label class="studio-inline"><input type="checkbox" id="all-mics" ${position.showAll?'checked':''}> 显示其他麦克风</label>
      <label>坐标详情 <select id="cabin-object"></select></label>
      <p id="mic-info"></p><p id="cabin-measure-result" role="status"></p>
      <small>蓝点为启用的麦克风，S 为说话人。坐标按 x 左 → 右、y 前 → 后、z 地板 → 车顶。</small></div>`)}
      <details class="panel"><summary>场景诊断</summary>${table(items,[['name','条件'],['value','记录']])}<a href="/legacy">旧版单区调试工具</a></details>
      </div><div class="studio-listen stack">
      ${panel('wave','四区试听','',`<div class="studio-head">
        <div><strong>${esc(detail.scene_id)}</strong><small>${esc(state.dataset)} · ${detail.config.sample_rate} Hz · ${num(duration,1)} s · 评价参考 ${esc(evaluationMic(detail) || detail.config.evaluation_protocol)}</small></div>
        <div class="row"><button id="studio-compact" aria-pressed="${cardLayout==='compact'}">紧凑列表</button><button id="studio-expand" aria-pressed="${cardLayout==='expanded'}">展开</button><button id="studio-fullscreen">全屏</button></div>
      </div>
      ${transport(duration,settings)}
      <div class="studio-mix"><label>混合声通道 <select id="mixture-channel">${options(detail.channels,position.channel)}</select></label>${trackControl('mixture','原始混合')}</div>
      <div class="row between"><button class="${detail.estimate_available?'':'primary'}" id="run-inference" ${choose&&!state.checkpoint?'disabled':''}>${detail.estimate_available?'复用已生成输出':'运行 A 单场景推理（CPU）'}</button><p id="inference-message" role="status">${choose&&!candidates.length?'没有可用于当前数据集和阵列的检查点':''}</p></div>
      ${flow}<div class="studio-cards" id="studio-cards" data-layout="${cardLayout}">${list}</div>`)}
      ${panel('wave','配对试听','',`<div class="toolbar">
      <label>目标区域 <select id="ab-zone">${options(zones.map(id=>[id,`${id} · ${names[id]}`]),position.zone)}</select></label>
      <label>A 信号 <select id="ab-kind">${options([['estimate','模型输出'],['reference','区域参考'],['mixture','原始混合']],listeningKind)}</select></label>
      <label>B 信号 <select id="ab-b-kind">${options([['','跟随 A'],['estimate','模型输出'],['reference','区域参考'],['mixture','原始混合']],bKind)}</select></label>
      <label>B 阵列 <select id="ab-mic">${options([['','跟随 A'],...counts.map(count=>[count,`${count} MIC`])],secondary.mic||'')}</select></label>
      <label>B 算法 <select id="ab-algorithm">${options(algorithms,secondary.algorithm || 'das')}</select></label>
      <label id="ab-checkpoint-label">B 检查点 <select id="ab-checkpoint"></select></label>
      <label id="ab-output-label">B 输出 <select id="ab-output-mode"></select></label>
      <button id="ab-compare">读取 B 输出</button><button id="ab-render" hidden>运行 B 单场景推理（CPU）</button></div>
      <div class="studio-compare-controls" role="group" aria-label="A/B 播放对象"><button data-side="a" aria-pressed="true">A</button><button data-side="b" aria-pressed="false" disabled>B</button></div>
      <div class="studio-compare-tracks">${trackControl('a','A · 当前对象',false)}${trackControl('b','B · 对照对象',false)}</div>
      <p id="comparison-message" role="status"></p>`)}
      ${panel('chart','信号分析','',`<div id="studio-analysis"></div><details><summary>四区数据表</summary>${table(detail.zones,[
        ['id','区域'],['active','有参考信号',value=>value?'是':'否'],['si_sdr_db','SI-SDR（dB）',num],['si_sdri_db','SI-SDRi（dB）',num],
        ['residual_power','空区残余功率',value=>value==null?'—':Number(value).toExponential(3)]
      ])}</details><details id="studio-coupling"><summary>串扰矩阵</summary><small>单场景多参考投影系数平方（无量纲） · 行为输出区，列为参考区。</small>${crosstalk}</details>`)}
      </div></div>`;
    const selector = el('#mixture-channel'), abZone = el('#ab-zone'), abKind = el('#ab-kind');
    const abMic = el('#ab-mic'), abAlgorithm = el('#ab-algorithm'), abCheckpoint = el('#ab-checkpoint'), abOutput = el('#ab-output-mode');
    const getB = el('#ab-compare'), runB = el('#ab-render'), message = el('#comparison-message');
    const cabin = attachCabin(results,detail,position,selectChannel,selectZone);
    studio = mountStudio(results, {duration,commonGain:detail.audio_gain,onTime:time=>{
      cabin.onTime(time);
      const marker = el('[data-analysis-cursor]');
      if (marker) marker.move?.(time);
    },settings});
    studio.setTrack('mixture',audio('mixture',position.channel));
    for (const zone of zones) {
      studio.setTrack(`reference-${zone}`,audio('reference',zone));
      if (detail.estimate_available) studio.setTrack(`estimate-${zone}`,audio('estimate',zone));
    }
    studio.setGroup(zones.map(zone=>`${detail.estimate_available?'estimate':'reference'}-${zone}`));
    cleanupAnalysis = mountAnalysis(el('#studio-analysis'),{
      duration, referenceName:detail.config.evaluation_protocol, studio,
      getSignals:()=>({
        mixture:audio('mixture',position.channel),reference:audio('reference',position.zone),
        a:detail.estimate_available ? audio('estimate',position.zone):null,
        b:comparison?.result.estimate_available ? audio('estimate',position.zone,comparison.selection):null,
      })
    });
    function setLayout(layout) {
      cardLayout = cardLayout===layout ? 'cards' : layout;
      el('#studio-cards').dataset.layout=cardLayout;
      el('#studio-compact').setAttribute('aria-pressed',String(cardLayout==='compact'));
      el('#studio-expand').setAttribute('aria-pressed',String(cardLayout==='expanded'));
    }
    el('#studio-compact').onclick=()=>setLayout('compact');
    el('#studio-expand').onclick=()=>setLayout('expanded');
    const listeningPanel=el('#studio-cards').closest('.panel');
    el('#studio-fullscreen').onclick=()=>{
      const full = document.fullscreenElement===listeningPanel ? document.exitFullscreen() : listeningPanel.requestFullscreen();
      full.catch(error=>{el('#inference-message').textContent=error.message;});
    };
    el('#run-inference').onclick=()=>load(true);
    for(const button of results.querySelectorAll('[data-focus-zone]')) button.onclick=()=>selectZone(button.dataset.focusZone);
    selector.onchange = () => { selectChannel(selector.value); cabin.draw(); };
    abZone.onchange = () => selectZone(abZone.value);
    abKind.onchange = () => { listeningKind=abKind.value; refreshPair(); };
    el('#ab-b-kind').onchange = event => { bKind=event.target.value; refreshPair(); };
    function selectChannel(id) {
      position.channel=id; selector.value=id;
      studio.setTrack('mixture',audio('mixture',id));
      refreshPair();
    }
    function selectZone(id) {
      position.zone=id; abZone.value=id; route(); cabin.draw();
      for (const button of results.querySelectorAll('[data-focus-zone]')) button.setAttribute('aria-pressed',String(button.dataset.focusZone===id));
      refreshPair();
    }
    function refreshPair() {
      const aKind = listeningKind, alternative = bKind || aKind;
      const compare = comparison?.selection, bDetails=comparison?.result;
      const useSameInputs = Boolean(bKind && alternative!=='estimate' && !comparison);
      const aChannel = aKind==='mixture' ? position.channel : position.zone;
      const bChannel = alternative==='mixture' ? position.channel : position.zone;
      const bLayout = bDetails?.channels || (useSameInputs ? detail.channels : []);
      const aligned = !bDetails || (bDetails.scene_id===detail.scene_id &&
        bDetails.config.dataset_version===detail.config.dataset_version &&
        bDetails.config.sample_rate===detail.config.sample_rate && bDetails.config.samples===detail.config.samples &&
        bDetails.config.evaluation_protocol===detail.config.evaluation_protocol);
      const hasA = aKind!=='estimate' || detail.estimate_available;
      const hasB = aligned && (compare || useSameInputs) && (alternative==='estimate' ? bDetails?.estimate_available :
        alternative!=='mixture' || bLayout.includes(bChannel));
      const ids = [...(hasA?['a']:[]), ...(hasB?['b']:[])];
      const wasPlaying = studio.comparePlaying();
      const changedA=studio.setTrack('a',hasA?audio(aKind,aChannel):null,{restart:false});
      const changedB=studio.setTrack('b',hasB?audio(alternative,bChannel,compare||state):null,{restart:false});
      if (!ids.includes(abSide)) abSide=ids[0] || 'a';
      studio.setComparison(ids,abSide);
      if (wasPlaying && (changedA || changedB)) {
        if (ids.length) studio.play(ids); else studio.pause();
      }
      const labels = {estimate:'模型输出',reference:'区域参考',mixture:'原始混合'};
      el('[data-track="a"] strong').textContent=`A · ${labels[aKind]}`;
      el('[data-track="b"] strong').textContent=`B · ${labels[alternative]}`;
      for (const button of results.querySelectorAll('[data-side]')) {
        button.disabled=!ids.includes(button.dataset.side);
        button.setAttribute('aria-pressed',String(button.dataset.side===abSide));
        button.onclick=()=>{
          abSide=button.dataset.side; studio.selectSide(abSide);
          for (const side of results.querySelectorAll('[data-side]')) side.setAttribute('aria-pressed',String(side.dataset.side===abSide));
        };
      }
      const compareName = library.find(row=>row.id===compare?.checkpoint);
      message.textContent = !aligned ? '场景、采样时钟或参考定义不一致，无法直接配对。' :
        useSameInputs ? `B 使用 A 场景的${labels[alternative]} · ${detail.scene_id}` :
        !compare ? '读取 B 对象可核查缓存，需单独启动 CPU 推理才能生成缺失输出。' :
        `B · ${compare.mic} MIC · ${compareName?.experiment_number?`${compareName.experiment_number} · `:''}${compare.algorithm} ${compareName?.training_steps!=null?`· ${compareName.training_steps} 步`:''}${hasB?' · 已载入':alternative==='mixture'?' · B 没有相同物理通道':' · 暂无输出'}`;
      runB.hidden = !compare || comparison.result.estimate_available || alternative!=='estimate';
      el('#studio-analysis').dispatchEvent(new Event('studio-signal-change'));
    }
    function syncSecondary() {
      const neural = isNeural(abAlgorithm.value);
      el('#ab-checkpoint-label').hidden=!neural;
      el('#ab-output-label').hidden=!neural;
      const models = library.filter(c=>c.exists&&c.model===abAlgorithm.value&&c.dataset===state.dataset&&c.mic_count===Number(abMic.value||state.mic));
      mountModelPicker(abCheckpoint,models.filter(row=>!row.integrity_error),{value:secondary.checkpoint});
      abOutput.innerHTML=options(outputChoices(abCheckpoint.value),secondary.output_mode);
      getB.disabled=neural&&!abCheckpoint.value;
    }
    function saveSecondary() {
      Object.assign(secondary,{mic:abMic.value,algorithm:abAlgorithm.value,checkpoint:abCheckpoint.value,output_mode:abOutput.value});
      sessionStorage.setItem('zonepick.scene.b',JSON.stringify(secondary));
      route();
    }
    for (const input of [abAlgorithm,abMic,abCheckpoint,abOutput]) input.onchange=()=>{
      if (input===abAlgorithm || input===abMic) secondary.checkpoint='';
      else if (input===abCheckpoint) secondary.checkpoint=abCheckpoint.value;
      if (input!==abOutput) { secondary.output_mode='deployment'; syncSecondary(); }
      comparison=undefined; saveSecondary(); refreshPair();
    };
    async function loadB(render=false) {
      const algorithm=abAlgorithm.value, checkpoint=abCheckpoint.value;
      if (isNeural(algorithm)&&!checkpoint) return;
      const selection = {...state,algorithm,checkpoint,mic:Number(abMic.value||state.mic),output_mode:abOutput.value};
      const target = library.find(row=>row.id===checkpoint);
      const current=token;
      for (const control of [getB,runB,abAlgorithm,abCheckpoint,abMic,abOutput]) control.disabled=true;
      message.textContent=render?'正在执行 B 单场景 CPU 推理…':'正在读取 B 对象及缓存状态…';
      try {
        saveSecondary();
        const result = render ?
          await waitAction((await post('scene',{...selection,sha256:target?.sha256,background:true})).task,()=>current!==token||!view.isConnected) :
          await api('scene',selection);
        if (!result || current!==token || !view.isConnected) return;
        comparison={selection,result};
        refreshPair();
      } catch (error) { if (current===token) message.textContent=error.message; }
      finally {
        if (current===token) for (const control of [getB,runB,abAlgorithm,abCheckpoint,abMic,abOutput]) control.disabled=false;
      }
    }
    syncSecondary();
    refreshPair();
    getB.onclick=()=>loadB();
    runB.onclick=()=>loadB(true);
    if (pendingSide) {pendingSide=false;loadB();}
  }
  async function load(render=false, preservePlayback=false) {
    if (!state.checkpoint) state.output_mode='deployment';
    el('#output-mode').innerHTML=options(outputChoices(state.checkpoint),state.output_mode);
    const current=++token;
    if (!render) comparison=undefined;
    sessionStorage.setItem('zonepick.scene',JSON.stringify(state));
    route();
    el('#mic-buttons').innerHTML=counts.map(count=>`<button aria-pressed="${count===Number(state.mic)}" data-mic="${count}">${count} 通道</button>`).join('');
    el('#mic-buttons').querySelectorAll('button').forEach(button=>button.onclick=()=>{state.mic=Number(button.dataset.mic);state.checkpoint='';load(false,true);});
    const message=el('#inference-message');
    if (render && message) { message.textContent='正在执行 A 单场景 CPU 推理…'; el('#run-inference').disabled=true; }
    else { disposeStudio(preservePlayback); results.innerHTML=note('正在读取场景…'); }
    try {
      const next=render
        ? await waitAction((await post('scene',{...state,sha256:detail?.checkpoints.find(c=>c.id===state.checkpoint)?.sha256,background:true})).task,()=>current!==token||!view.isConnected)
        : await api('scene',state);
      if (!next || current!==token || !view.isConnected) return;
      if (render) disposeStudio(true);
      detail=next; display();
    } catch(error) {
      if (current!==token || !view.isConnected) return;
      if (render&&message) { message.textContent=error.message; el('#run-inference').disabled=false; }
      else { results.innerHTML=note(error.message,true)+'<button id="scene-retry">重试</button>'; el('#scene-retry').onclick=()=>load(); }
    }
  }
  function selectScene(id) {
    state.scene=id; position.channel=''; position.selected=''; position.points=[]; el('#scene-id').value=id; load();
  }
  el('#dataset').onchange=event=>{state.dataset=event.target.value;state.checkpoint='';listScenes();selectScene(`${state.split}-000000`);};
  el('#split').onchange=event=>{state.split=event.target.value;listScenes();selectScene(`${state.split}-000000`);};
  el('#algorithm').onchange=event=>{state.algorithm=event.target.value;state.checkpoint='';load(false,true);};
  el('#checkpoint').onchange=event=>{state.checkpoint=event.target.value;state.output_mode='deployment';load(false,true);};
  el('#output-mode').onchange=event=>{state.output_mode=event.target.value;load(false,true);};
  el('#scene-find').onclick=()=>selectScene(el('#scene-id').value.trim());
  el('#scene-id').onkeydown=event=>{if(event.key==='Enter')el('#scene-find').click();};
  el('#scene-random').onclick=()=>selectScene(`${state.split}-${String(Math.floor(Math.random()*listScenes())).padStart(6,'0')}`);
  pendingSide = query.has('baseline_algorithm');
  listScenes();
  await load();
  return ()=>{token++;disposeStudio(false);};
}
