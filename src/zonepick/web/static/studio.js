import {esc, num, options} from './ui.js';

const clamp = (value, min, max) => Math.min(max, Math.max(min, value));
const db = value => value > 0 ? 20 * Math.log10(value) : -Infinity;
const durationOf = signal => signal.samples.length / signal.rate;
const loaded = new Map();
let activeStudio;

export function bindPlayback() {
  document.addEventListener('play', event => {
    if (!(event.target instanceof HTMLAudioElement)) return;
    activeStudio?.pause();
    for (const player of document.querySelectorAll('audio')) if (player !== event.target) player.pause();
  }, true);
}

export function readWave(buffer) {
  const view = new DataView(buffer);
  const tag = offset => String.fromCharCode(...new Uint8Array(buffer, offset, 4));
  if (view.byteLength < 12 || tag(0) !== 'RIFF' || tag(8) !== 'WAVE') throw Error('无法读取 WAV 格式');
  let format, data;
  for (let start = 12; start + 8 <= view.byteLength;) {
    const id = tag(start);
    const size = view.getUint32(start + 4, true);
    const body = start + 8;
    if (size > view.byteLength - body) throw Error('WAV 数据不完整');
    if (id === 'fmt ' && size >= 16) {
      format = {code: view.getUint16(body, true), channels: view.getUint16(body + 2, true),
        rate: view.getUint32(body + 4, true), bits: view.getUint16(body + 14, true)};
    }
    if (id === 'data') data = {body, size};
    start = body + size + size % 2;
  }
  if (!format || !data || format.channels !== 1 || !format.rate) throw Error('试听需要单声道 WAV');
  const {code, bits, rate} = format;
  if (!((code === 3 && bits === 32) || (code === 1 && bits === 16))) throw Error('不支持的 WAV 编码');
  const stride = bits / 8;
  const samples = new Float32Array(Math.floor(data.size / stride));
  if (!samples.length) throw Error('音频没有采样点');
  let peak = 0, energy = 0;
  for (let i = 0; i < samples.length; i++) {
    const offset = data.body + i * stride;
    const value = code === 3 ? view.getFloat32(offset, true) : view.getInt16(offset, true) / 32768;
    if (!Number.isFinite(value)) throw Error('WAV 包含无效采样点');
    samples[i] = value;
    peak = Math.max(peak, Math.abs(value));
    energy += value * value;
  }
  return {samples, rate, peak, rms: Math.sqrt(energy / samples.length), raw: code === 3};
}

export async function loadSignal(url) {
  if (!loaded.has(url)) {
    if (loaded.size >= 36) loaded.delete(loaded.keys().next().value);
    loaded.set(url, (async () => {
      const response = await fetch(url);
      if (!response.ok) throw Error(`读取音频失败（HTTP ${response.status}）`);
      return readWave(await response.arrayBuffer());
    })());
  }
  const pending = loaded.get(url);
  try { return await pending; }
  catch (error) { if (loaded.get(url) === pending) loaded.delete(url); throw error; }
}

export function playbackGains(signals, mode, volume, commonGain, manualDb, {combine = false} = {}) {
  const target = 10 ** (-24 / 20);
  const requested = signals.map(signal => volume * ({
    original: 1, common: commonGain, manual: 10 ** (clamp(manualDb,-30,18) / 20),
    matched: signal.rms > 1e-8 ? Math.min(10, target / signal.rms) : 1,
  })[mode]);
  const peaks = signals.map((signal, index) => signal.peak * requested[index]);
  const peak = combine ? peaks.reduce((sum, value) => sum + value, 0) : Math.max(0, ...peaks);
  const protection = peak > .92 ? .92 / peak : 1;
  return {values: requested.map(value => value * protection), protection};
}

export function trackControl(id, label, enabled = true) {
  return `<div class="studio-track" data-track="${esc(id)}">
    <div class="studio-track-row"><strong>${esc(label)}</strong>
      <button data-track-action="play" ${enabled?'':'disabled'}>播放</button>
      <button data-track-action="solo" aria-pressed="false" ${enabled?'':'disabled'}>Solo</button>
      <button data-track-action="mute" aria-pressed="false" ${enabled?'':'disabled'}>静音</button>
    </div>
    <div class="studio-wave" data-track-action="seek"><canvas width="460" height="56" aria-label="${esc(label)}波形" data-wave></canvas><span data-cursor hidden></span></div>
    <div class="studio-track-row"><meter min="0" max="1" value="0" aria-label="${esc(label)}实时电平"></meter><small data-level>— dBFS</small><small data-gain></small></div>
  </div>`;
}

function waveLine(ctx, samples, start, end, height, color, factor, width = ctx.canvas.width) {
  ctx.strokeStyle = color;
  ctx.beginPath();
  for (let x = 0; x < width; x++) {
    const first = Math.floor(start + x * (end - start) / width);
    const last = Math.max(first + 1, Math.floor(start + (x + 1) * (end - start) / width));
    let low = 0, high = 0;
    for (let i = first; i < last && i < samples.length; i++) {
      low = Math.min(low, samples[i]);
      high = Math.max(high, samples[i]);
    }
    ctx.moveTo(x, height * (.5 - high * factor));
    ctx.lineTo(x, height * (.5 - low * factor));
  }
  ctx.stroke();
}

function drawWave(canvas, signals, start = 0, end = durationOf(signals[0]), amplitude = 1) {
  const ctx = canvas.getContext('2d');
  const {width, height} = canvas;
  const style = getComputedStyle(canvas);
  const colors = [style.getPropertyValue('--blue').trim() || '#315cbf', '#dc6740'];
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = style.getPropertyValue('--line').trim() || '#bdc8dc';
  ctx.fillRect(0, height / 2, width, 1);
  const factor = .46 / amplitude;
  for (const [index, signal] of signals.entries()) {
    waveLine(ctx, signal.samples, start * signal.rate, end * signal.rate, height, colors[index], factor);
  }
  canvas.dataset.ready = 'true';
}

export function mountStudio(root, {duration, commonGain, onTime = () => {}, settings = {}}) {
  const pick = selector => root.querySelector(selector);
  const tracks = new Map(), buttons = new Map();
  const clock = pick('[data-studio-position]');
  const from = pick('[data-studio-in]');
  const to = pick('[data-studio-out]');
  const status = pick('[data-studio-status]');
  const toggle = pick('[data-studio-toggle]');
  const gainMode = pick('[data-studio-mode]');
  const manual = pick('[data-studio-manual]');
  const volume = pick('#playback-volume');
  const speed = pick('[data-studio-speed]');
  const loopButton = pick('[data-studio-loop]');
  const gainMessage = pick('[data-studio-gain]');
  let context, offset = clamp(settings.time || 0, 0, duration), started = 0, running = false;
  let playing = [], group = [], sources = [], comparison = [], side = 'a';
  let playbackRange = [0,duration], looping = false, playbackRate = 1;
  let frame, request = 0, closed = false, solo = '', seeking = false, pending = false;
  const muted = new Set();
  for (const element of root.querySelectorAll('[data-track]')) buttons.set(element.dataset.track, element);

  function range() {
    const min = clamp(Number(from.value), 0, duration);
    return [min, clamp(Number(to.value), min, duration)];
  }
  function time() {
    if (!running) return offset;
    const elapsed = offset + Math.max(0,context.currentTime-started)*playbackRate;
    const [min,max] = playbackRange;
    return looping ? min+(elapsed-min)%(max-min) : clamp(elapsed,min,max);
  }
  function isAudible(id) { return !muted.has(id) && (!solo || solo === id) && (!comparison.includes(id) || id === side); }
  function retrieve(id) {
    const track = tracks.get(id);
    if (!track) return Promise.reject(Error('信号尚未准备'));
    if (!track.pending) track.pending = loadSignal(track.url).then(signal => {
      if (tracks.get(id) !== track || closed) return signal;
      track.signal = signal;
      const canvas = buttons.get(id)?.querySelector('canvas');
      if (canvas) drawWave(canvas, [signal]);
      return signal;
    }).catch(error => {
      delete track.pending;
      throw error;
    });
    return track.pending;
  }
  function stopSources() {
    for (const item of sources) {
      item.source.stop(); item.source.disconnect(); item.node.disconnect(); item.meter.disconnect();
    }
    sources = [];
  }
  function applyGains() {
    const candidates = sources.filter(item => !muted.has(item.id) && (!solo || solo === item.id));
    const result = playbackGains(candidates, gainMode.value, Number(volume.value), commonGain, Number(manual.value),
      {combine: candidates.length > 1 && !candidates.every(item => comparison.includes(item.id))});
    for (const item of sources) {
      const index = candidates.indexOf(item);
      item.gain = index >= 0 && isAudible(item.id) ? result.values[index] : 0;
      const now = context.currentTime;
      item.node.gain.cancelScheduledValues(now);
      item.node.gain.setTargetAtTime(item.gain, now, .004);
    }
    const protectedAudio = result.protection < .99999;
    gainMessage.textContent = protectedAudio ? `峰值保护额外衰减 ${num(db(result.protection),1)} dB` :
      (sources.some(item => !item.raw) ? '正在使用服务端已缩放的 PCM 音频' : '试听增益仅作用于播放');
    gainMessage.classList.toggle('studio-protected', protectedAudio);
    paint();
  }
  function paint() {
    const position = time();
    if (!seeking) clock.value = position;
    pick('[data-studio-clock]').textContent = `${num(position,2)} / ${num(duration,2)} s`;
    toggle.textContent = running || pending ? '暂停' : '播放';
    root.dataset.studioRunning = String(running);
    root.dataset.studioTracks = sources.map(item=>item.id).join(',');
    for (const [id, element] of buttons.entries()) {
      const item = sources.find(source => source.id === id);
      const current = running && Boolean(item);
      const play = element.querySelector('[data-track-action="play"]');
      play.textContent = current ? '暂停' : '播放';
      play.setAttribute('aria-label', `${play.textContent} ${element.querySelector('strong').textContent}`);
      element.querySelector('[data-track-action="solo"]').setAttribute('aria-pressed', String(solo === id));
      element.querySelector('[data-track-action="mute"]').setAttribute('aria-pressed', String(muted.has(id)));
      const cursor = element.querySelector('[data-cursor]');
      cursor.hidden = !element.querySelector('[data-wave]').dataset.ready;
      cursor.style.left = `${(position / duration) * 100}%`;
      let peak = 0;
      if (current && item.gain) {
        item.meter.getFloatTimeDomainData(item.levels);
        for (const sample of item.levels) peak = Math.max(peak,Math.abs(sample));
      }
      element.querySelector('meter').value = clamp((db(peak) + 60) / 60, 0, 1);
      element.querySelector('[data-level]').textContent = peak ? `${num(db(peak),1)} dBFS` : current ? '−∞ dBFS' : '— dBFS';
      element.querySelector('[data-gain]').textContent = item ? `×${num(item.gain,3)}` : '';
    }
    onTime(position, running);
  }
  function pause() {
    request++;
    if (pending) { pending=false; status.textContent=''; }
    offset = time();
    running = false;
    stopSources();
    if (gainMessage.classList.contains('studio-protected')) {
      gainMessage.textContent = '试听增益仅作用于播放';
      gainMessage.classList.remove('studio-protected');
    }
    cancelAnimationFrame(frame);
    paint();
  }
  async function play(ids = group) {
    const next = [...new Set(ids)].filter(id => tracks.has(id));
    if (closed || !next.length) return;
    const key = ++request;
    pending = true;
    if (!running) { status.textContent = '正在准备播放…'; paint(); }
    try {
      if (activeStudio && activeStudio !== controller) activeStudio.pause();
      activeStudio = controller;
      for (const audio of document.querySelectorAll('audio')) audio.pause();
      context ||= new AudioContext();
      const resume = context.resume();
      const signals = await Promise.all([resume, ...next.map(retrieve)]).then(items => items.slice(1));
      if (key !== request || closed) return;
      pending = false;
      stopSources();
      offset = time();
      const [min, max] = range();
      if (max <= min) throw Error('结束时间须晚于起始时间');
      if (offset < min || offset >= max - .006) offset = min;
      started = context.currentTime + .025;
      playbackRange = [min,max];
      playbackRate = Number(speed.value);
      looping = loopButton.checked;
      playing = next;
      running = true;
      for (const [index, id] of next.entries()) {
        const signal = signals[index];
        const node = context.createGain();
        const source = context.createBufferSource();
        const meter = context.createAnalyser();
        meter.fftSize = 512;
        const buffer = context.createBuffer(1, signal.samples.length, signal.rate);
        buffer.copyToChannel(signal.samples, 0);
        source.buffer = buffer;
        source.playbackRate.value = playbackRate;
        source.connect(node).connect(meter).connect(context.destination);
        node.gain.value = 0;
        const remaining = Math.min(max, durationOf(signal)) - offset;
        if (remaining > 0) {
          if (looping) {
            source.loop = true;
            source.loopStart = min;
            source.loopEnd = Math.min(max,durationOf(signal));
            source.start(started,offset);
          } else source.start(started,offset,remaining);
          sources.push({...signal, id, node, source, meter, levels:new Float32Array(meter.fftSize), gain:0});
        } else { source.disconnect(); node.disconnect(); meter.disconnect(); }
      }
      status.textContent = '';
      applyGains();
      cancelAnimationFrame(frame);
      const tick = () => {
        if (!running) return;
        if (!looping && time() >= max) {
          pause();
          return;
        }
        paint();
        frame = requestAnimationFrame(tick);
      };
      frame = requestAnimationFrame(tick);
    } catch (error) {
      if (key !== request || closed) return;
      pause();
      status.textContent = error.message;
    }
  }
  function seek(position) {
    const wasRunning = running;
    pause();
    offset = clamp(position, 0, duration);
    paint();
    if (wasRunning) play(playing);
  }
  function setTrack(id, url, {restart=true} = {}) {
    if ((!url && !tracks.has(id)) || tracks.get(id)?.url === url) return false;
    const canvas = buttons.get(id)?.querySelector('canvas');
    if (canvas) {
      delete canvas.dataset.ready;
      if (url) canvas.dataset.source=url; else delete canvas.dataset.source;
      canvas.getContext('2d').clearRect(0,0,canvas.width,canvas.height);
    }
    if (url) tracks.set(id, {url}); else tracks.delete(id);
    buttons.get(id)?.querySelectorAll('button').forEach(button => { button.disabled = !url; });
    if (url && canvas) retrieve(id).then(()=>{ if (!closed) paint(); }).catch(error => { if (!closed && tracks.get(id)?.url === url) status.textContent = error.message; });
    if (restart && running && playing.includes(id)) play(playing);
    paint();
    return true;
  }
  const controller = {setTrack, retrieve, play, pause, seek, time,
    setGroup: ids => { group = ids; },
    setComparison: (ids, selection) => { comparison = ids; side = selection; applyGains(); },
    selectSide: id => { side = id; if (running) applyGains(); },
    comparePlaying: () => running && playing.some(id => comparison.includes(id)),
    hasTrack: id => tracks.has(id),
    close: () => {
      closed = true; pause();
      if (activeStudio === controller) activeStudio = undefined;
      context?.close().catch(()=>{});
    }
  };
  root.addEventListener('click', event => {
    const trigger = event.target.closest('[data-track-action]');
    if (!trigger) return;
    const id = trigger.closest('[data-track]').dataset.track;
    const action = trigger.dataset.trackAction;
    if (action === 'seek') {
      const bounds = trigger.getBoundingClientRect();
      seek(duration * clamp((event.clientX - bounds.left) / bounds.width, 0, 1));
    } else if (action === 'play') {
      if (comparison.includes(id) && id!==side) {
        root.querySelector(`[data-side="${id}"]`)?.click();
        if (!running || !playing.includes(id)) play(comparison);
      } else if (running && playing.includes(id)) pause();
      else play(comparison.includes(id) ? comparison : [id]);
    } else if (action === 'solo') {
      solo = solo === id ? '' : id;
      if (solo && comparison.includes(solo) && solo!==side) root.querySelector(`[data-side="${id}"]`)?.click();
      if (solo && !playing.includes(solo)) play(comparison.includes(solo) ? comparison : [solo]);
      else applyGains();
    } else {
      if (muted.has(id)) muted.delete(id); else muted.add(id);
      applyGains();
    }
  });
  toggle.onclick = () => running || pending ? pause() : play(playing.some(id=>tracks.has(id)) ? playing : group);
  pick('[data-studio-sync]').onclick = () => { solo = ''; play(group); };
  clock.oninput = () => { seeking = true; seek(Number(clock.value)); seeking = false; };
  for (const input of [from, to]) input.onchange = () => {
    if (Number(to.value) <= Number(from.value)) {
      status.textContent = '结束时间须晚于起始时间';
      if (running) pause();
    } else { status.textContent = ''; if (running) seek(time()); }
  };
  speed.onchange = () => {
    settings.speed = speed.value;
    if (running) seek(time());
  };
  loopButton.onchange = () => { if (running) seek(time()); };
  for (const input of [gainMode, volume, manual]) input.oninput = () => {
    settings.mode = gainMode.value; settings.volume = volume.value; settings.manual = manual.value;
    manual.disabled = gainMode.value !== 'manual';
    if (running) applyGains();
  };
  paint();
  return controller;
}

export function transport(duration, settings) {
  return `<section class="studio-transport" aria-label="全局播放">
    <div class="studio-transport-top"><button class="primary" data-studio-toggle>播放</button><button data-studio-sync>同步四区</button><output data-studio-clock aria-live="off"></output>
      <input data-studio-position type="range" min="0" max="${duration}" step=".001" aria-label="全局播放位置"></div>
    <div class="studio-transport-options">
      <label>起点（秒）<input data-studio-in type="number" min="0" max="${duration}" step=".01" value="0"></label>
      <label>终点（秒）<input data-studio-out type="number" min="0" max="${duration}" step=".01" value="${duration}"></label>
      <label class="studio-check"><input data-studio-loop type="checkbox">循环</label>
      <label>播放速度<select data-studio-speed>${options(['0.5','0.75','1','1.25','1.5','2'].map(value=>[value,`${value}×`]),settings.speed || '1')}</select></label>
      <label>试听增益<select data-studio-mode>${options([['original','原始增益'],['common','共同增益'],['matched','响度匹配（RMS）'],['manual','手动增益']],settings.mode || 'original')}</select></label>
      <label>手动增益（dB）<input data-studio-manual type="number" min="-30" max="18" step="1" value="${esc(settings.manual || 0)}" ${settings.mode==='manual'?'':'disabled'}></label>
      <label class="studio-volume">总音量<input id="playback-volume" type="range" min="0" max="1" step=".01" value="${esc(settings.volume ?? 1)}"></label>
    </div>
    <small data-studio-gain>试听增益仅作用于播放</small><small class="studio-message" role="status" data-studio-status></small>
  </section>`;
}

export function spectrumFrame(samples, start, size) {
  const real = new Float64Array(size), imag = new Float64Array(size);
  let windowSum = 0;
  for (let i = 0, j = 0; i < size; i++) {
    const weight = .5 - .5 * Math.cos(2 * Math.PI * i / (size - 1));
    windowSum += weight;
    real[j] = (samples[start + i] || 0) * weight;
    let bit = size >> 1;
    while (j & bit) { j ^= bit; bit >>= 1; }
    j |= bit;
  }
  for (let width = 2; width <= size; width *= 2) {
    const half = width / 2, angle = -2 * Math.PI / width;
    for (let i = 0; i < half; i++) {
      const cos = Math.cos(i * angle), sin = Math.sin(i * angle);
      for (let even = i; even < size; even += width) {
        const odd = even + half;
        const r = cos * real[odd] - sin * imag[odd], n = sin * real[odd] + cos * imag[odd];
        real[odd] = real[even] - r; imag[odd] = imag[even] - n;
        real[even] += r; imag[even] += n;
      }
    }
  }
  return Float64Array.from({length:size/2+1}, (_,index)=>{
    const scale = (index===0 || index===size/2 ? 1 : 2) / windowSum;
    return (real[index] ** 2 + imag[index] ** 2) * scale ** 2;
  });
}

export function sameSamples(first, second) {
  return first.raw && second.raw && first.rate === second.rate && first.samples.length === second.samples.length;
}

export function residualSignal(estimate, reference) {
  if (!sameSamples(estimate, reference)) throw Error('需要相同采样率、长度和未经试听增益处理的信号');
  return {...estimate, samples:estimate.samples.map((sample,index)=>sample-reference.samples[index])};
}

const mel = hz => 2595 * Math.log10(1 + hz/700);
const hzFromMel = value => 700 * (10 ** (value/2595) - 1);
const dbPower = power => 10 * Math.log10(Math.max(power,1e-15));
const dimensions = { size:512, hop:128, top:0, bottom:-90, bands:48 };

function frames(signal, first, last) {
  const {size,hop} = dimensions;
  const n = Math.max(1, Math.ceil((last-first-size)/hop)+1);
  const samples = signal.samples.subarray(first,last);
  return Array.from({length:n},(_,index)=>spectrumFrame(samples, index*hop, size));
}

function melFrame(power, rate) {
  const {size,bands} = dimensions;
  return Float64Array.from({length:bands},(_,row)=>{
    const boundary = index=>hzFromMel(index * mel(rate/2)/(bands+1)) * size / rate;
    const [left, middle, right] = [boundary(row),boundary(row+1),boundary(row+2)];
    let sum = 0, weights = 0;
    for (let k = Math.ceil(left); k <= right && k < power.length; k++) {
      const weight = k<=middle ? (k-left)/(middle-left) : (right-k)/(right-middle);
      sum += power[k]*weight; weights += weight;
    }
    return weights ? sum/weights : 0;
  });
}

function drawSpectrum(canvas, columns, signal, kind) {
  const {top,bottom} = dimensions;
  const ctx = canvas.getContext('2d'), {width,height} = canvas;
  const vertical = power => clamp((dbPower(power)-bottom)/(top-bottom),0,1);
  if (kind === 'power') {
    const power = Array.from({length:columns[0].length},(_,bin)=>columns.reduce((sum,column)=>sum+column[bin],0)/columns.length);
    ctx.clearRect(0,0,width,height);
    ctx.strokeStyle = getComputedStyle(canvas).getPropertyValue('--blue').trim() || '#315cbf';
    ctx.lineWidth = 2;
    ctx.beginPath();
    power.forEach((value,index)=>{
      const x = index*width/(power.length-1), y = height*(1-vertical(value));
      if (index===0) ctx.moveTo(x,y); else ctx.lineTo(x,y);
    });
    ctx.stroke();
  } else {
    const planes = kind==='mel' ? columns.map(column=>melFrame(column,signal.rate)) : columns;
    const image = ctx.createImageData(width,height);
    for (let x=0; x<width; x++) {
      const plane = planes[Math.min(planes.length-1,Math.floor(x*planes.length/width))];
      for (let y=0; y<height; y++) {
        const bin = Math.round((height-1-y)*(plane.length-1)/(height-1));
        const i = vertical(plane[bin]);
        image.data.set([14+235*i*i,22+205*i,52+236*i*(1-i),255],4*(y*width+x));
      }
    }
    ctx.putImageData(image,0,0);
  }
  canvas.dataset.ready = 'true';
}

export function mountAnalysis(root, {duration, referenceName, studio, getSignals}) {
  root.innerHTML = `<div class="toolbar studio-analysis-toolbar">
    <label>信号<select data-analysis-source>${options([['reference','区域参考'],['mixture','原始混合'],['a','A · 模型输出'],['b','B · 模型输出']])}</select></label>
    <label>分析<select data-analysis-kind>${options([['wave','时域波形'],['stft','STFT 时频谱'],['mel','Mel 频谱'],['power','平均频谱功率'],['residual','残差（输出 − 参考）'],['overlay','参考与输出叠加']])}</select></label>
    <label>波形振幅范围<select data-analysis-amplitude>${options([[.1,'±0.1 FS'],[1,'±1 FS'],[4,'±4 FS'],[16,'±16 FS'],[64,'±64 FS']],1)}</select></label>
    <label>时间起点（秒）<input data-analysis-in type="number" min="0" max="${duration}" step=".01" value="0"></label>
    <label>时间终点（秒）<input data-analysis-out type="number" min="0" max="${duration}" step=".01" value="${duration}"></label>
    <button data-analysis-zoom>放大播放位置</button><button data-analysis-reset>显示全段</button>
  </div><div class="studio-analysis-plot"><canvas width="700" height="210" aria-label="原始采样信号分析图"></canvas><span data-analysis-cursor hidden></span></div>
  <div class="row between"><small data-analysis-axis></small><small data-analysis-note></small></div><p class="studio-message" data-analysis-status role="status"></p>`;
  const find = selector=>root.querySelector(selector);
  const canvas = find('canvas'), cursor = find('[data-analysis-cursor]');
  const source = find('[data-analysis-source]'), kind = find('[data-analysis-kind]');
  const amplitude = find('[data-analysis-amplitude]');
  const from = find('[data-analysis-in]'), to = find('[data-analysis-out]');
  const status = find('[data-analysis-status]'), axis = find('[data-analysis-axis]'), description = find('[data-analysis-note]');
  let generation = 0;
  const timeRange = ()=>[clamp(Number(from.value),0,duration),clamp(Number(to.value),0,duration)];
  cursor.move = value=>{
    const [first,last] = timeRange();
    cursor.hidden = kind.value==='power'||value<first||value>last||last<=first||!canvas.dataset.ready;
    if (!cursor.hidden) cursor.style.left = `${(value-first)/(last-first)*100}%`;
  };
  async function render() {
    const key = ++generation;
    const [first,last] = timeRange(), view = kind.value;
    const aligned = view==='residual'||view==='overlay';
    amplitude.disabled = ['stft','power','mel'].includes(view);
    const signals = getSignals();
    for (const option of source.options) option.disabled = !signals[option.value] || aligned && ['reference','mixture'].includes(option.value);
    if (source.selectedOptions[0]?.disabled) source.value = [...source.options].find(option=>!option.disabled)?.value || '';
    delete canvas.dataset.ready;
    canvas.getContext('2d').clearRect(0,0,canvas.width,canvas.height);
    axis.textContent = description.textContent = '';
    cursor.hidden = true;
    if (last<=first) { status.textContent='结束时间须晚于起始时间。'; return; }
    if (!signals[source.value]) { status.textContent='当前区域没有可用的模型输出。'; return; }
    status.textContent='正在读取原始采样…';
    try {
      const [signal,reference] = await Promise.all([loadSignal(signals[source.value]),aligned&&loadSignal(signals.reference)]);
      if (key!==generation) return;
      if (!signal.raw) throw Error('服务未提供浮点原始采样，分析不可用。');
      const timing = `${num(first,2)} 至 ${num(last,2)} s`;
      if (aligned && !sameSamples(signal,reference)) throw Error('无法核对同一场景的参考时间轴。');
      if (view==='stft'||view==='power'||view==='mel') {
        drawSpectrum(canvas,frames(signal,Math.floor(first*signal.rate),Math.ceil(last*signal.rate)),signal,view);
        axis.textContent = view==='power' ? `横轴 0 至 ${num(signal.rate/2000,1)} kHz · 纵轴 −90 至 0 dBFS` :
          `横轴 ${timing} · 纵轴 0 至 ${num(signal.rate/2000,1)} kHz${view==='mel'?'（Mel 刻度）':''}`;
        description.textContent = 'Hann 512 点 · 跳长 128 点 · 固定 −90 至 0 dBFS';
      } else {
        const drawing = view==='overlay' ? [reference,signal] : view==='residual' ? [residualSignal(signal,reference)] : [signal];
        const scale = Number(amplitude.value);
        drawWave(canvas,drawing,first,last,scale);
        const outside = drawing.some(item=>item.samples.subarray(
          Math.floor(first*item.rate),Math.ceil(last*item.rate)).some(sample=>Math.abs(sample)>scale));
        axis.textContent = `横轴 ${timing} · 振幅 ±${scale} FS${outside?' · 有采样超出显示范围':''}`;
        description.textContent = view==='overlay' ? `蓝线 参考 · 橙线 输出 · 同采样时钟 · ${referenceName}` : view==='residual' ?
          `逐采样相减 · ${referenceName} · 原始幅度` : '原始幅度';
      }
      status.textContent='';
      cursor.move(studio.time());
    } catch (error) { if (key===generation) status.textContent=error.message; }
  }
  for (const input of [source,kind,amplitude,from,to]) input.onchange = render;
  find('[data-analysis-reset]').onclick = ()=>{ from.value=0; to.value=duration; render(); };
  find('[data-analysis-zoom]').onclick = ()=>{
    const position=studio.time(), [first,last]=timeRange(), extent=Math.min((last-first)/4,duration/2);
    from.value=Math.max(0,position-extent).toFixed(3);
    to.value=Math.min(duration,position+extent).toFixed(3);
    render();
  };
  canvas.onclick = event=>{
    if (!canvas.dataset.ready || kind.value==='power') return;
    const bounds=canvas.getBoundingClientRect(), [first,last]=timeRange();
    studio.seek(first+(last-first)*clamp((event.clientX-bounds.left)/bounds.width,0,1));
  };
  root.addEventListener('studio-signal-change',render);
  render();
  return ()=>{ generation++; root.removeEventListener('studio-signal-change',render); };
}
