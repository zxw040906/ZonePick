import {zoneNames as names} from './zones.js';
import {inferenceFlow, variantName} from './inference.js';
import { mountModelPicker } from './models.js';
import { post, waitAction, $, api, esc, hero, note, num, options, panel, preferredDataset, table, uri } from './ui.js';

const algorithms = [['identity','Identity'], ['das','DAS'], ['mvdr','MVDR'], ['neural_baseline_v0','CNN · neural_baseline_v0'], ['spatialnet_small','SpatialNet-small（需训练检查点）']];
const counts = [2,3,4,6,8];
const isNeural = id => ['neural_baseline_v0','spatialnet_small'].includes(id);
const splits = ['train','val','test'];

function evaluationMic(detail) {
  return /^physical-(M\d+)-reverberant-v\d+$/.exec(detail.config.evaluation_protocol)?.[1];
}

function microphoneMarkers(detail, project, showAll, channel) {
  const reference = evaluationMic(detail);
  const native = detail.reference_channel;
  const microphones = Object.entries(detail.geometry.microphones).map(([id, position])=>{
    const [x,y] = project(position);
    return {id, position, x, y, active:detail.channels.includes(id)};
  });
  const labels = new Map();
  const midCabin = detail.geometry.dimensions[1]/2;
  for (const front of [true,false]) {
    // 同排编号沿投影横向展开，引线仍从真实麦克风位置起画。
    const row = microphones.filter(m=>(m.position[1]<midCabin)===front &&
      (showAll || m.active || m.id===reference)).sort((a,b)=>a.x-b.x);
    if (!row.length) continue;
    const spacing = 53;
    const halfSpan = (row.length-1)*spacing/2;
    const center = row.reduce((sum,m)=>sum+m.x,0)/row.length;
    const start = Math.max(27,Math.min(center-halfSpan,298-2*halfSpan));
    const labelY = front ? Math.max(33,Math.min(...row.map(m=>m.y))-30)
      : Math.min(344,Math.max(...row.map(m=>m.y))+30);
    row.forEach((m,i)=>labels.set(m.id,[start+i*spacing,labelY]));
  }
  return microphones.map(({id,position,x,y,active})=>{
    const ref = id===reference;
    const label = labels.get(id);
    const info = `${id} · (${position.join(', ')}) m · ${active?'已启用':'未启用'} · 评价参考 ${ref?'是':'否'} · 阵列原生参考 ${id===native?'是':'否'}`;
    const pressed = channel===id;
    return `<g class="cabin-mic ${active?'active':''}" data-microphone="${esc(id)}" data-position="${esc(position.join(','))}"
      ${active?`role="button" tabindex="0" aria-label="${esc(info)}" aria-pressed="${pressed}"`:''}>
      <title>${esc(info)}</title>
      ${label?`<line class="mic-leader" x1="${x}" y1="${y}" x2="${label[0]}" y2="${label[1]}"/>
        <rect class="mic-label-bg" x="${label[0]-(ref?24:15)}" y="${label[1]-9}" width="${ref?48:30}" height="18" rx="4"/>
        <text class="mic-label" x="${label[0]}" y="${label[1]}" text-anchor="middle" dominant-baseline="central">${esc(id)}${ref?' <tspan class="mic-ref">Ref</tspan>':''}</text>`:''}
      <circle class="mic-ring" cx="${x}" cy="${y}" r="8"/>
      <circle class="mic-dot" cx="${x}" cy="${y}" r="${active?4.5:3}"/>
    </g>`;
  }).join('');
}

function cabin(detail, perspective, showAll, channel) {
  const {geometry, speakers} = detail;
  const [width,length] = geometry.dimensions;
  const project = ([x,y,z=0]) => perspective ? [78+x*81+y*20, 100+y*79-x*11-z*30] : [56+x/width*212, 31+y/length*295];
  const polygon = coords => coords.map(x=>project(x).join(',')).join(' ');
  const ground = polygon([[0,0],[width,0],[width,length],[0,length]]);
  return `<svg class="cabin" viewBox="0 0 325 357" role="group" aria-label="车厢与实际麦克风坐标">
  <defs><linearGradient id="cab"><stop stop-color="#edf5ff"/><stop offset="1" stop-color="#c3d3ed"/></linearGradient></defs>
  ${perspective ? `<polygon points="${ground}" fill="url(#cab)" stroke="#95aacf" stroke-width="3"/>` : '<rect x="42" y="20" width="241" height="319" rx="61" fill="url(#cab)" stroke="#a7bad9" stroke-width="3"/><path d="M71 94Q159 49 253 94M64 278Q160 319 260 278M161 62v235" fill="none" stroke="#a2b6d4" stroke-width="5" opacity=".55"/>'}
  <text x="159" y="17" text-anchor="middle" fill="#50698c" font-size="12">↑ 车辆前方</text>
  ${Object.entries(geometry.zones).map(([zone, info])=>{
    const [x,y]=project(info.seat), color=`var(--${zone.toLowerCase()})`;
    return `<g><rect x="${x-34}" y="${y-32}" width="68" height="65" rx="13" fill="${color}" opacity=".21"/><rect x="${x-26}" y="${y-39}" width="52" height="25" rx="8" fill="${color}" opacity=".23"/><text x="${x}" y="${y+10}" text-anchor="middle" fill="${color}" font-size="17" font-weight="700">${zone}</text></g>`;
  }).join('')}
  ${speakers.filter(item=>item.position).map(({position,zone})=>{
    const [x,y]=project(position);
    return `<circle cx="${x}" cy="${y-14}" r="8" fill="var(--${zone.toLowerCase()})" stroke="white" stroke-width="2"><title>${zone} 声源 · ${position.join(', ')} m</title></circle>`;
  }).join('')}
  ${microphoneMarkers(detail,project,showAll,channel)}</svg>
  <small>蓝点启用 · 灰点未启用 · 橙环试听 · Ref 评价参考 · 彩点声源</small>`;
}

let context;
const audioData = new Map();
async function decode(url) {
  if (!audioData.has(url)) {
    if (audioData.size >= 14) audioData.delete(audioData.keys().next().value);
    audioData.set(url, (async ()=>{
      const response=await fetch(url);
      if (!response.ok) throw Error(`音频读取失败 HTTP ${response.status}`);
      context ||= new AudioContext();
      return context.decodeAudioData(await response.arrayBuffer());
    })());
  }
  try { return await audioData.get(url); }
  catch (error) { audioData.delete(url); throw error; }
}
const waveRequests = new WeakMap();
async function waveform(canvas, url) {
  const request = Symbol();
  waveRequests.set(canvas,request);
  delete canvas.dataset.ready;
  const draw=canvas.getContext('2d'), {width,height}=canvas;
  draw.clearRect(0,0,width,height);
  const warning=canvas.parentElement.querySelector('.audio-error');
  warning.textContent='';
  try {
    const signal=(await decode(url)).getChannelData(0);
    if (waveRequests.get(canvas)!==request) return;
    draw.strokeStyle='#326bef';
    draw.beginPath();
    for (let x=0;x<width;x++) {
      let lo=0, hi=0;
      for (let k=Math.floor(x*signal.length/width);k<Math.floor((x+1)*signal.length/width);k++) {
        lo=Math.min(lo,signal[k]);hi=Math.max(hi,signal[k]);
      }
      draw.moveTo(x,height/2*(1-hi*3));draw.lineTo(x,height/2*(1-lo*3));
    }
    draw.stroke();
    canvas.dataset.ready='true';
  } catch (error) {
    if (waveRequests.get(canvas)===request) warning.textContent=error.message;
  }
}
function spectrum(canvas, buffer) {
  const samples=buffer.getChannelData(0), {width,height}=canvas, draw=canvas.getContext('2d');
  const n=256;
  const image=draw.createImageData(width,height), window=Array.from({length:n},(_,i)=>.5-.5*Math.cos(2*Math.PI*i/(n-1)));
  const bins=Array.from({length:height},(_,y)=>{
    const k=Math.round((height-y-1)/(height-1)*Math.min(n/2,8000*n/buffer.sampleRate));
    return window.map((w,i)=>[Math.cos(2*Math.PI*k*i/n)*w,Math.sin(2*Math.PI*k*i/n)*w]);
  });
  for(let x=0;x<width;x++){
    const offset=Math.floor(x*(samples.length-n)/Math.max(width-1,1));
    for(let y=0;y<height;y++){
      let real=0,imag=0;
      for(let i=0;i<n;i++){const sample=samples[offset+i] || 0;real+=sample*bins[y][i][0];imag+=sample*bins[y][i][1];}
      const db=20*Math.log10(Math.max(1e-9,Math.hypot(real,imag)/(n/4)/.25));
      const intensity=Math.max(0,Math.min(1,(db+85)/65));
      const pixel=(y*width+x)*4;
      image.data.set([18+235*intensity**2,24+204*intensity,67+144*intensity*(1-intensity),255],pixel);
    }
  }
  draw.putImageData(image,0,0);
  canvas.dataset.ready='true';
}
function player(id, url, wave=true) {
  return `<audio id="${id}" controls preload="metadata" src="${esc(url)}"></audio>${wave?`<canvas class="wave" width="560" height="58" data-wave="${id}" aria-label="真实波形"></canvas>`:''}<small class="audio-error" aria-live="polite"></small>`;
}
const pendingAudio = new WeakMap();
function replaceAudio(audio, url) {
  const next = new URL(url,document.baseURI).href;
  if (audio.src===next) return;
  const pending = pendingAudio.get(audio);
  if (pending) audio.removeEventListener('loadedmetadata',pending.restore);
  const time = pending?.time ?? audio.currentTime;
  const playing = pending?.playing ?? !audio.paused;
  const restore = ()=>{
    pendingAudio.delete(audio);
    audio.currentTime=Math.min(time,Math.max(0,audio.duration-.01));
    if (playing) audio.play().catch(()=>{});
  };
  pendingAudio.set(audio,{time,playing,restore});
  audio.addEventListener('loadedmetadata',restore,{once:true});
  audio.src=url;
}

export async function scene(view, query) {
  const data = await api('datasets');
  const available = data.versions;
  view.innerHTML = hero('场景试听','Scene Explorer','按同一声学事件探索阵列、四区信号及算法输出。');
  if (!available.length) { view.innerHTML += note('当前没有可读取的场景数据集。'); return; }
  const stored = JSON.parse(sessionStorage.getItem('zonepick.scene') || '{}');
  if (query.has("split") && !query.has("scene")) delete stored.scene;
  const state = {dataset:preferredDataset(available).id,split:'val',mic:8,algorithm:'identity',checkpoint:'',...stored,...Object.fromEntries([...query].filter(([key])=>['dataset','split','scene','mic','algorithm','checkpoint','output_mode'].includes(key)))};
  if (!available.some(v=>v.id===state.dataset)) state.dataset=available[0].id;
  if (!splits.includes(state.split)) state.split='val';
  if (!counts.includes(Number(state.mic))) state.mic=8;
  if (!algorithms.some(([id])=>state.algorithm===id)) state.algorithm='identity';
  state.scene ||= `${state.split}-000000`;
  const library = await api('models');
  const variantsFor=checkpoint=>[...new Map(library.filter(row=>row.id===checkpoint)
    .flatMap(row=>row.inference_variants||[]).map(variant=>[variant.id,variant])).values()];
  const outputChoices=checkpoint=>[['deployment','完整模型'],...variantsFor(checkpoint).map(row=>[row.id,variantName(row,library)])];
  if(query.has('checkpoint')&&!query.has('output_mode'))state.output_mode='deployment';
  if(!outputChoices(state.checkpoint).some(([key])=>key===state.output_mode))state.output_mode='deployment';
  delete state.calibration_id;
  const secondary = JSON.parse(sessionStorage.getItem('zonepick.scene.b') || '{}');
  let detail, token=0, perspective=false, showAll=false, channel, abKind='mixture', abZone='FL', comparison, abSide='B', playbackVolume=1;
  view.innerHTML += `<div class="panel toolbar">
  <label>数据集 <select id="dataset">${options(available.map(v=>v.id),state.dataset)}</select></label>
  <label>数据划分 <select id="split">${options(splits.map(value=>[value,({train:'训练集',val:'验证集',test:'测试集'})[value]||value]),state.split)}</select></label>
  <label>Scene ID <input id="scene-id" list="scene-list" value="${esc(state.scene)}" size="15"><datalist id="scene-list"></datalist></label>
  <button id="scene-find">查找</button><button id="scene-random">随机场景</button>
  <div class="field">MIC 布局 <span class="segments" id="mic-buttons"></span></div>
  <label>算法 / 模型 <select id="algorithm">${options(algorithms,state.algorithm)}</select></label>
  <label id="checkpoint-label" hidden>检查点 <select id="checkpoint"></select></label>
  <label id="output-label" hidden>试听对象 <select id="output-mode">${options(outputChoices(state.checkpoint),state.output_mode)}</select></label>
  </div><div id="scene-content"></div>`;
  const el=selector=>$(selector,view);
  const results=el('#scene-content');
  const url=(kind,id,extra={})=>uri('/api/v2/audio',Object.fromEntries(
    Object.entries({...state,...extra,kind,channel:id}).filter(([,value])=>value!=null)));
  function listScenes() {
    const size=available.find(v=>v.id===state.dataset).config.counts[state.split];
    el('#scene-list').innerHTML=options(Array.from({length:size},(_,i)=>`${state.split}-${String(i).padStart(6,'0')}`));
    return size;
  }
  function audioEvents(root=results) {
    const players=[...root.querySelectorAll('audio')];
    const volume=$('#playback-volume',root);
    const setVolume=value=>{
      playbackVolume=value;
      volume.value=String(value);
      players.forEach(audio=>{if(audio.volume!==value)audio.volume=value;});
    };
    volume.oninput=()=>setVolume(Number(volume.value));
    setVolume(playbackVolume);
    players.forEach(audio=>{
      audio.addEventListener('volumechange',()=>{if(audio.volume!==playbackVolume)setVolume(audio.volume);});
      audio.addEventListener('play',()=>players.forEach(other=>{if(other!==audio)other.pause();}));
      audio.addEventListener('error',()=>{audio.parentElement.querySelector('.audio-error').textContent='音频无法解码或读取，请重试。';});
      const canvas=root.querySelector(`[data-wave="${audio.id}"]`);
      if(canvas){
        waveform(canvas,audio.src);
        canvas.onclick=event=>{
          if(!Number.isFinite(audio.duration))return;
          const box=canvas.getBoundingClientRect();
          audio.currentTime=audio.duration*Math.min(1,Math.max(0,(event.clientX-box.left)/box.width));
        };
      }
    });
  }
  function display() {
    const ref=detail.reference_channel;
    channel=detail.channels.includes(channel) ? channel : ref;
    const rows=detail.zones;
    const selectedOutput=detail.estimate_available;
    const choose=isNeural(state.algorithm);
    el('#checkpoint-label').hidden=!choose;
    el('#output-label').hidden=!choose;
    const candidates=detail.checkpoints.filter(c=>c.exists).map(c=>library.find(row=>row.id===c.id)||c);
    mountModelPicker(el('#checkpoint'),candidates.filter(row=>!row.integrity_error),{value:state.checkpoint});
    const items=[
      ['语种',detail.language],['说话人数',detail.speakers.length],['SNR',detail.snr_db==null?'无加噪':`${num(detail.snr_db)} dB`],
      ['重叠率',detail.overlap==null?'—':`${num(detail.overlap*100,1)}%`],['RIR',detail.rir?`${detail.rir.backend} · α ${detail.rir.absorption}`:'—'],['噪声来源',detail.noise || '无'],['仿真域',detail.config.domain],['评价参考',detail.config.evaluation_protocol]
    ].map(([name,value])=>({name,value}));
    const variant=variantsFor(state.checkpoint).find(item=>item.id===state.output_mode);
    const outputName=variant?variantName(variant,library):'完整模型';
    const source=candidates.find(row=>row.id===state.checkpoint);
    const flow=choose&&source?inferenceFlow(source.model,variant?.operation==='ablate'?null:
      variant?outputName:source.training_calibration?'内置固定增益':null):'';
    const list=rows.map(r=>`<article class="zone" style="--zone:var(--${r.id.toLowerCase()})"><div class="row between"><h3>${r.id} · ${names[r.id]}</h3><span class="badge ${r.active?'good':''}">${r.active?(r.activity ? `活动 ${num(r.activity.filter(Boolean).length/r.activity.length*100,0)}%` : '有信号'):(r.occupied?'在座静音':'空区')}</span></div>
      <div class="metrics"><small>SI-SDR <b>${num(r.si_sdr_db)}</b> dB</small><small>SI-SDRi <b>${num(r.si_sdri_db)}</b> dB</small></div>
      ${r.amplitude?`<details><summary>幅度与极性</summary><small>有符号投影 ${num(r.amplitude.signed_gain)} · RMS 比 ${num(r.amplitude.rms_ratio)}
      · 极性 ${r.amplitude.polarity_reversed==null?'不适用':r.amplitude.polarity_reversed?'反向':'未反向'}
      · 当前输出峰值 ${num(r.amplitude.peak)} · 试听削波 ${num(100*r.amplitude.clip_fraction,3)}%</small></details>`:''}
      <div><strong>区域参考</strong>${player(`reference-${r.id}`,url('reference',r.id))}</div>
      ${selectedOutput ? `<div><strong>算法输出 · ${esc(choose?outputName:state.algorithm)}${detail.output_processing?.algorithm?' · '+esc(detail.output_processing.algorithm):''}</strong>${player(`estimate-${r.id}`,url('estimate',r.id))}<a href="${esc(url('estimate',r.id))}" download="${esc(state.scene)}-${r.id}.wav">保存 WAV</a></div>` : '<p class="notice">Estimate 未运行</p>'}
    </article>`).join('');
    results.innerHTML = `<div class="grid scene-grid"><div class="stack">
      ${panel('car','车厢布局','Cabin Layout',`<div class="row"><button id="geometry-mode">${perspective?'俯视':'三维视角'}</button><span class="chip">${detail.channels.length} MIC</span><label><input type="checkbox" id="all-mics" ${showAll?'checked':''}> 显示全部麦克风</label></div><div id="cabin-picture">${cabin(detail,perspective,showAll,channel)}</div><small id="mic-info" aria-live="polite"></small>`)}
      ${panel('target','场景诊断','Diagnostics',table(items,[['name','条件'],['value','记录']]))}
      ${panel('cpu','高级调试','Legacy Debug','<a href="/legacy">打开原有单区调试工具 →</a>')}
      </div><div class="stack">
      ${panel('wave','原始混合与四区输出','Listening',`<div class="row between"><strong>原始混合 · ${esc(detail.config.domain)}</strong><label>试听通道 <select id="mixture-channel">${options(detail.channels,channel)}</select></label><small>${detail.config.sample_rate} Hz · ${num(detail.config.samples/detail.config.sample_rate,1)} s · PCM 统一增益 ×${detail.audio_gain}</small></div>
      <label>统一播放音量 <input id="playback-volume" type="range" min="0" max="1" step="0.05" value="${playbackVolume}"></label>
      <div>${player('mixture',url('mixture',channel))}</div>
      <div class="row between"><small>${esc(detail.scene_id)} · 评价参考 ${esc(evaluationMic(detail) || detail.config.evaluation_protocol)} · 阵列原生参考 ${esc(ref)}</small><button class="primary" id="run-inference" ${choose&&!state.checkpoint?'disabled':''}>${selectedOutput?'复用已生成输出':'运行单场景推理（CPU）'}</button></div>
      ${flow}<p id="inference-message">${state.algorithm==='spatialnet_small'&&!detail.checkpoints.some(c=>c.exists)?'SpatialNet-small 尚无可用训练检查点。':''}</p><div class="grid zones">${list}</div>`)}
      ${panel('wave','同步试听','A/B Listening',`<div class="toolbar"><label>目标区域 <select id="ab-zone">${options(Object.keys(names),abZone)}</select></label>
      <label>信号 <select id="ab-kind">${options([['mixture','Mixture'],['reference','Reference'],...(selectedOutput?[['estimate','Estimate']]:[])],abKind)}</select></label>
      <label>对照算法 <select id="ab-algorithm">${options(algorithms,secondary.algorithm || 'das')}</select></label><label id="ab-checkpoint-label">对照检查点 <select id="ab-checkpoint"></select></label><label>对照输出 <select id="ab-output-mode">${options(outputChoices(secondary.checkpoint),secondary.output_mode)}</select></label>
      <button id="ab-compare">加载 B 输出</button>
      <label id="ab-side-label" ${comparison&&selectedOutput?'':'hidden'}>播放输出 <select id="ab-side">${options([['A','A · 当前对象'],['B','B · 对照对象']],abSide)}</select></label></div>
      <div>${player('ab-player',url(abKind==='estimate'&&!selectedOutput?'mixture':abKind,abKind==='mixture'||!selectedOutput&&abKind==='estimate'?channel:abZone),false)}</div><p id="comparison-message"></p>
      <details id="spectral"><summary>查看当前信号频谱</summary><canvas class="spectrum" width="360" height="96" aria-label="频谱 0 至 8 千赫"></canvas><small>纵轴 8 kHz（上）→ 0 kHz（下） · 横轴 0 → ${num(detail.config.samples/detail.config.sample_rate,1)} s · 蓝 → 黄 −85 至 −20 dBFS</small></details>`)}
      </div></div>`;
    audioEvents();
    const picture=el('#cabin-picture'), selector=el('#mixture-channel'), micInfo=el('#mic-info');
    const drawCabin=()=>{picture.innerHTML=cabin(detail,perspective,showAll,channel);};
    const describeMic=marker=>{micInfo.textContent=marker.querySelector('title').textContent;};
    function selectChannel(id) {
      if (!detail.channels.includes(id) || channel===id) return;
      channel=id;
      selector.value=id;
      picture.querySelectorAll('[aria-pressed]').forEach(marker=>{
        marker.setAttribute('aria-pressed',String(marker.dataset.microphone===id));
      });
      const mixture=url('mixture',id);
      replaceAudio(el('#mixture'),mixture);
      waveform(el('[data-wave="mixture"]'),mixture);
      if (new URL(el('#ab-player').src).searchParams.get('kind')==='mixture') changeAB();
    }
    el('#geometry-mode').onclick=event=>{
      perspective=!perspective;
      drawCabin();
      event.currentTarget.textContent=perspective?'俯视':'三维视角';
    };
    el('#all-mics').onchange=event=>{showAll=event.target.checked;drawCabin();};
    picture.onclick=event=>{
      const marker=event.target.closest('[data-microphone]');
      if (!marker) return;
      describeMic(marker);
      selectChannel(marker.dataset.microphone);
    };
    picture.onkeydown=event=>{
      if (!['Enter',' '].includes(event.key) || !event.target.matches('[role="button"]')) return;
      event.preventDefault();
      describeMic(event.target);
      selectChannel(event.target.dataset.microphone);
    };
    selector.onchange=event=>{
      selectChannel(event.target.value);
      describeMic(picture.querySelector('[aria-pressed="true"]'));
    };
    el('#run-inference').onclick=()=>load(true);
    function showSpectrum() {
      const details=el('#spectral');
      if (!details.open) return;
      const source=el('#ab-player').src;
      decode(source).then(buffer=>{if(el('#ab-player')?.src===source) spectrum($('canvas',details),buffer);}).catch(error=>{details.querySelector('small').textContent=error.message;});
    }
    const changeAB=()=>{
      abKind=el('#ab-kind').value;abZone=el('#ab-zone').value;
      const source=abKind==='estimate'&&comparison&&abSide==='B'?comparison:{};
      replaceAudio(el('#ab-player'),url(abKind,abKind==='mixture'?channel:abZone,source));
      showSpectrum();
    };
    el('#ab-side').onchange=event=>{abSide=event.target.value;changeAB();};
    el('#ab-zone').onchange=changeAB;
    el('#ab-kind').onchange=changeAB;
    el('#spectral').ontoggle=showSpectrum;
    const abAlgorithm=el('#ab-algorithm'), abCheckpoint=el('#ab-checkpoint');
    const button=el('#ab-compare'), message=el('#comparison-message');
    function syncSecondary() {
      el('#ab-checkpoint-label').hidden=!isNeural(abAlgorithm.value);
      const rows=library.filter(c=>c.exists&&c.model===abAlgorithm.value&&c.dataset===state.dataset&&c.mic_count===Number(state.mic));
      mountModelPicker(abCheckpoint,rows.filter(row=>!row.integrity_error),{value:secondary.checkpoint});
      el('#ab-output-mode').innerHTML=options(outputChoices(abCheckpoint.value),secondary.output_mode);
      button.disabled=isNeural(abAlgorithm.value)&&!abCheckpoint.value;
    }
    abAlgorithm.onchange=()=>{
      secondary.algorithm=abAlgorithm.value;secondary.checkpoint='';
      sessionStorage.setItem('zonepick.scene.b',JSON.stringify(secondary));
      syncSecondary();
    };
    abCheckpoint.onchange=()=>{
      secondary.algorithm=abAlgorithm.value;secondary.checkpoint=abCheckpoint.value;
      sessionStorage.setItem('zonepick.scene.b',JSON.stringify(secondary));
      syncSecondary();
    };
    syncSecondary();
    button.onclick=async()=>{
      const algorithm=abAlgorithm.value, checkpoint=abCheckpoint.value;
      if(isNeural(algorithm)&&!checkpoint)return;
      const target=library.find(row=>row.id===checkpoint);
      const compare={...state,algorithm,checkpoint,output_mode:el('#ab-output-mode').value};
      const request=target?{...compare,sha256:target.sha256}:compare;
      const current=token;
      button.disabled=true;
      abAlgorithm.disabled=abCheckpoint.disabled=true;
      message.textContent='正在生成对照输出…';
      try {
        const result=await waitAction((await post('scene',{...request,background:true})).task,()=>current!==token||!view.isConnected);
        if(!result||current!==token||!view.isConnected)return;
        comparison=compare;abKind='estimate';abSide='B';
        el('#ab-side').value='B';
        el('#ab-side-label').hidden=!detail.estimate_available;
        const kind=el('#ab-kind');
        if(!Array.from(kind.options).some(item=>item.value==='estimate'))kind.add(new Option('模型输出','estimate'));
        kind.value='estimate';
        changeAB();
        message.textContent=`B 输出已载入 · ${algorithm} · ${abZone}`;
      } catch(error) { message.textContent=error.message; }
      finally { button.disabled=false;abAlgorithm.disabled=abCheckpoint.disabled=false; }
    };
  }
  async function load(render=false) {
    if(!state.checkpoint)state.output_mode='deployment';
    el('#output-mode').innerHTML=options(outputChoices(state.checkpoint),state.output_mode);
    const current=++token;
    if(!render)comparison=undefined;
    sessionStorage.setItem('zonepick.scene',JSON.stringify(state));
    history.replaceState({},'',uri('/scene',state));
    el('#mic-buttons').innerHTML=counts.map(count=>`<button aria-pressed="${count===Number(state.mic)}" data-mic="${count}">${count} 通道</button>`).join('');
    el('#mic-buttons').querySelectorAll('button').forEach(button=>button.onclick=()=>{state.mic=Number(button.dataset.mic);state.checkpoint='';load();});
    const message=el('#inference-message');
    if(render && message){message.textContent='正在执行 CPU 推理…';el('#run-inference').disabled=true;}
    else results.innerHTML=note('正在读取场景…');
    try {
      const next=render
        ? await waitAction((await post('scene',{...state,sha256:detail?.checkpoints.find(c=>c.id===state.checkpoint)?.sha256,background:true})).task,()=>current!==token||!view.isConnected)
        : await api('scene',state);
      if(current!==token||!view.isConnected)return;
      detail=next;
      if (!detail.estimate_available && abKind==='estimate') abKind='mixture';
      display();
    } catch(error) {
      if(current!==token||!view.isConnected)return;
      if(render&&message){message.textContent=error.message;el('#run-inference').disabled=false;}
      else {results.innerHTML=note(error.message,true)+'<button id="scene-retry">重试</button>';el('#scene-retry').onclick=()=>load();}
    }
  }
  function selectScene(id){state.scene=id;channel=undefined;el('#scene-id').value=id;load();}
  el('#dataset').onchange=e=>{state.dataset=e.target.value;state.checkpoint='';listScenes();selectScene(`${state.split}-000000`);};
  el('#split').onchange=e=>{state.split=e.target.value;listScenes();selectScene(`${state.split}-000000`);};
  el('#algorithm').onchange=e=>{state.algorithm=e.target.value;state.checkpoint='';load();};
  el('#checkpoint').onchange=e=>{
    state.checkpoint=e.target.value;state.output_mode='deployment';
    el('#output-mode').innerHTML=options(outputChoices(state.checkpoint));load();
  };
  el('#output-mode').onchange=e=>{state.output_mode=e.target.value;load();};
  el('#scene-find').onclick=()=>selectScene(el('#scene-id').value.trim());
  el('#scene-id').onkeydown=e=>{if(e.key==='Enter')el('#scene-find').click();};
  el('#scene-random').onclick=()=>selectScene(`${state.split}-${String(Math.floor(Math.random()*listScenes())).padStart(6,'0')}`);
  listScenes();
  await load();
  return ()=>{token++;};
}
