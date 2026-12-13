const assert = require('node:assert/strict');
const {test} = require('node:test');

const studio = import('../src/zonepick/web/static/studio.js');

function floatWave(samples, rate = 16000) {
  const data = Buffer.alloc(44 + samples.length * 4);
  data.write('RIFF');
  data.writeUInt32LE(data.length-8,4);
  data.write('WAVEfmt ',8);
  data.writeUInt32LE(16,16);
  data.writeUInt16LE(3,20);
  data.writeUInt16LE(1,22);
  data.writeUInt32LE(rate,24);
  data.writeUInt32LE(rate*4,28);
  data.writeUInt16LE(4,32);
  data.writeUInt16LE(32,34);
  data.write('data',36);
  data.writeUInt32LE(samples.length*4,40);
  samples.forEach((sample,index)=>data.writeFloatLE(sample,44+index*4));
  return Uint8Array.from(data).buffer;
}

test('float WAV preserves signed out-of-range samples and original rate',async()=>{
  const {readWave}=await studio;
  const signal=readWave(floatWave([0,-1.25,2,.25]));
  assert.deepEqual([...signal.samples],[0,-1.25,2,.25]);
  assert.equal(signal.rate,16000);
  assert.equal(signal.raw,true);
  assert.equal(signal.peak,2);
  assert.equal(signal.rms,Math.sqrt((1.25**2 + 2**2 + .25**2)/4));
  assert.throws(()=>readWave(floatWave([NaN])),/无效采样/);
  assert.throws(()=>readWave(floatWave([2]).slice(0,-2)),/数据不完整/);
});

test('common attenuation preserves ratio while synchronized sum and A/B stay under the peak ceiling',async()=>{
  const {playbackGains}=await studio;
  const signals=[{peak:2,rms:.5},{peak:.25,rms:.05}];
  const choose=(mode,volume=1,gain=.25,manual=0,combine=false)=>playbackGains(signals,mode,volume,gain,manual,{combine});
  assert.deepEqual(choose('common').values,[.25,.25]);
  assert.deepEqual(choose('original').values,[.46,.46]);
  assert.deepEqual(choose('manual',.5,.25,-20).values,[.05,.05]);
  assert.ok(Math.abs(choose('original',1,.25,0,true).values.reduce(
    (sum,gain,index)=>sum+gain*signals[index].peak,0)-.92)<1e-12);
  const matched=choose('matched');
  assert.ok(Math.abs(matched.values[0]*signals[0].rms-matched.values[1]*signals[1].rms)<1e-12);
});

test('FFT and subtraction use original samples with a consistent amplitude scale',async()=>{
  const {readWave,spectrumFrame,residualSignal}=await studio;
  const rate=16000, n=512, bin=32;
  const first=Float32Array.from({length:n},(_,i)=>.5*Math.sin(2*Math.PI*bin*i/n));
  const reference=readWave(floatWave(first,rate));
  const estimate=readWave(floatWave(first.map(value=>value*2),rate));
  const residual=residualSignal(estimate,reference);
  assert.deepEqual(residual.samples,reference.samples);
  const spectrum=spectrumFrame(residual.samples,0,n);
  assert.equal(spectrum.findIndex(value=>value===Math.max(...spectrum)),bin);
  assert.ok(Math.abs(spectrum[bin]-.25)<1e-5);
  assert.throws(()=>residualSignal(estimate,readWave(floatWave(first,8000))),/相同采样率/);
  assert.throws(()=>residualSignal(estimate,{...reference,raw:false}),/未经试听增益/);
});
