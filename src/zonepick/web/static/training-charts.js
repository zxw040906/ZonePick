import { $, api, chart, esc, note, options } from './ui.js';

const validation = [
  ['loss','验证 Loss'],['si_sdr_db','验证 SI-SDR (dB)'],['si_sdri_db','验证 SI-SDRi (dB)'],
  ['empty_power','空区功率']
];
const diagnostics = [
  ['gradient_norm','梯度范数'],...['FL','FR','RL','RR'].map(zone=>['gain_'+zone,zone+' 有符号投影系数'])
];

function exportChart(svg, format, name) {
  const copy=svg.cloneNode(true);
  copy.setAttribute('xmlns','http://www.w3.org/2000/svg');
  copy.setAttribute('width','1180');copy.setAttribute('height','434');
  copy.querySelectorAll('text').forEach(item=>item.setAttribute('style','font:11px sans-serif;fill:#243048'));
  copy.querySelectorAll('line').forEach(item=>item.setAttribute('stroke','#dbe3ef'));
  const url=URL.createObjectURL(new Blob([new XMLSerializer().serializeToString(copy)],{type:'image/svg+xml'}));
  const download=src=>{const link=document.createElement('a');link.href=src;link.download=name+'.'+format;link.click();};
  if(format==='svg'){download(url);setTimeout(()=>URL.revokeObjectURL(url),1000);return;}
  const picture=new Image();
  picture.onload=()=>{
    const canvas=document.createElement('canvas');canvas.width=1180;canvas.height=434;
    const ctx=canvas.getContext('2d');ctx.fillStyle='#fff';ctx.fillRect(0,0,1180,434);ctx.drawImage(picture,0,0);
    URL.revokeObjectURL(url);download(canvas.toDataURL());
  };
  picture.src=url;
}

export function trainingCharts(container, series) {
  const stages=new Map(series.stages.map(stage=>[stage.run_id,stage]));
  const step=Math.min(...series.stages.map(stage=>stage.start_step));
  container.innerHTML=`<div class="panel toolbar"><label>阶段 <select data-chart-stage>${options([['','全部阶段'],...series.stages.map(stage=>[stage.run_id,`阶段 ${stage.number} · ${stage.start_step}–${stage.end_step} 步`])])}</select></label>
    <label>横轴 <select data-axis>${options([['step','累计步数'],['epoch','Epoch']])}</select></label>
    <label>起始步 <input data-min type="number" min="${step}" max="${series.step}" value="${step}"></label>
    <label>结束步 <input data-max type="number" min="${step}" max="${series.step}" value="${series.step}"></label>
    <label>阶段日期起 <input data-date-start type="date"></label><label>阶段日期止 <input data-date-end type="date"></label>
    <label><input data-overlay type="checkbox"> 叠加训练和验证 Loss</label>
    <label><input data-diagnostics type="checkbox"> 增益与梯度范数</label>
    <button data-raw>加载范围内最后 2,000 条原始观测</button></div>
    <div class="toolbar" aria-label="曲线图例">${['窗口均值','稀疏观测','真实验证','原始逐步观测'].map(label=>`<label><input data-legend type="checkbox" value="${label}" checked> ${label}</label>`).join('')}</div>
    <p data-chart-note role="status"></p><div class="grid two" data-chart-grid></div>`;
  const el=selector=>$(selector,container);
  let raw=[], generation=0;
  const selection=()=>({stage:el('[data-chart-stage]').value,start:Number(el('[data-min]').value),end:Number(el('[data-max]').value)});
  function render(){
    const {stage,start,end}=selection(), axis=el('[data-axis]').value;
    const from=el('[data-date-start]').value, to=el('[data-date-end]').value;
    const legend=new Set(Array.from(container.querySelectorAll('[data-legend]:checked'),el=>el.value));
    const filter=row=>{
      const date=stages.get(row.run_id)?.date?.slice(0,10);
      return (!stage||row.run_id===stage)&&row.step>=start&&row.step<=end&&(!from||date>=from)&&(!to||date<=to);
    };
    const dataset=series.history.filter(filter).concat(raw.filter(filter));
    const val=dataset.filter(row=>row.split==='val');
    const mean=dataset.filter(row=>row.split==='train_mean');
    const sparse=dataset.filter(row=>row.split==='train');
    const latest=raw.filter(filter);
    function label(rows, group){
      return rows.map(row=>({...row,metricGroup:group,
        epoch:stages.get(row.run_id)?.steps_per_epoch?row.step/stages.get(row.run_id).steps_per_epoch:null}));
    }
    const aggregatedRuns=new Set(mean.map(row=>row.run_id));
    const train=label(mean,'窗口均值').concat(label(sparse.filter(row=>!aggregatedRuns.has(row.run_id)),'稀疏观测'),label(latest,'原始逐步观测'));
    const domain=axis==='step'?[start,end]:null;
    const draw=(name,key,rows)=>`<section class="panel training-plot"><div class="row between"><h3>${esc(name)}</h3>
      <div class="row"><button data-expand>放大</button><button data-format="svg">SVG</button><button data-format="png">PNG</button></div></div>
      ${chart(rows.filter(row=>legend.has(row.metricGroup)),{x:axis,y:key,group:'metricGroup',label:axis==='epoch'?'累计 Epoch':'累计步数',unit:name,numeric:true,breakBy:'run_id',domain})}</section>`;
    const grid=el('[data-chart-grid]');
    grid.innerHTML=draw('训练 Loss','loss',train.concat(el('[data-overlay]').checked?label(val,'真实验证'):[]))+
      validation.map(([key,name])=>draw(name,key,label(val,'真实验证'))).join('')+
      draw('学习率','lr',label(sparse,'稀疏观测'))+
      (el('[data-diagnostics]').checked?diagnostics.map(([key,name])=>draw(name,key,key==='gradient_norm'?train:label(val,'真实验证'))).join(''):'');
    grid.querySelectorAll('[data-format]').forEach(button=>{const panel=button.closest('section'),svg=$('svg',panel);button.disabled=!svg;
      button.onclick=()=>exportChart(svg,button.dataset.format,$('h3',panel).textContent);});
    grid.querySelectorAll('[data-expand]').forEach(button=>button.onclick=()=>{
      const svg=$('svg',button.closest('section'));
      if(!svg)return;
      const dialog=document.createElement('dialog');
      dialog.className='chart-dialog';
      dialog.append(svg.cloneNode(true));
      const close=document.createElement('button');close.textContent='关闭';close.onclick=()=>dialog.close();
      dialog.append(close);container.append(dialog);dialog.onclose=()=>dialog.remove();dialog.showModal();
    });
  }
  container.addEventListener('change',event=>{
    if(event.target.matches('[data-chart-stage]')){
      const stage=stages.get(event.target.value);
      el('[data-min]').value=stage?.start_step??step;el('[data-max]').value=stage?.end_step??series.step;
    }
    render();
  });
  el('[data-raw]').onclick=async event=>{
    const button=event.currentTarget, status=el('[data-chart-note]');
    const {stage,start,end}=selection();
    const run=stage||series.stages.findLast(item=>item.start_step<=end)?.run_id;
    const current=++generation;
    button.disabled=true;
    try{
      const rows=await api('training-history',{id:run,start,end,limit:2000});
      if(current!==generation)return;
      raw=rows.filter(row=>row.split==='train').map(row=>({...row,step:Number(row.step),split:'raw',run_id:run}));
      status.textContent=`已加载 ${raw.length} 条逐步观测 · 阶段 ${stages.get(run).number}`;
      render();
    }catch(error){status.innerHTML=note(error.message,true);}finally{button.disabled=false;}
  };
  render();
}
