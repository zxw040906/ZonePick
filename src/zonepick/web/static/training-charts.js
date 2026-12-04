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
  copy.querySelector('.chart-crosshair')?.remove();
  const background=document.createElementNS('http://www.w3.org/2000/svg','rect');
  background.setAttribute('width','100%');
  background.setAttribute('height','100%');
  background.setAttribute('fill','#fff');
  copy.prepend(background);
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
    <button data-raw>读取原始观测</button><button data-reset>恢复全局范围</button>
    <button data-download>导出当前页原始 CSV</button><button data-next-raw disabled>原始观测下一页</button></div>
    <div class="toolbar" aria-label="曲线图例">${['窗口均值','稀疏观测','真实验证','原始逐步观测'].map(label=>`<label><input data-legend type="checkbox" value="${label}" checked> ${label}</label>`).join('')}</div>
    <p data-chart-note role="status"></p><div class="grid two" data-chart-grid></div>`;
  const el=selector=>$(selector,container);
  let raw=[], generation=0, offset=0, drag;
  const pageSize=500;
  const setRange=(start,end)=>{
    el('[data-min]').value=Math.max(step,Math.round(start));
    el('[data-max]').value=Math.min(series.step,Math.round(end));
    raw=[];offset=0;generation++;
    el('[data-next-raw]').disabled=true;
    el('[data-chart-note]').textContent='';
    render();
  };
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
    const width=Math.max(250,Math.min(1200,Math.floor(container.clientWidth/2)));
    const plots=[];
    const draw=(name,key,rows)=>{
      const visible=rows.filter(row=>legend.has(row.metricGroup) && row[key]!=null && row[key]!==''
        && row[axis]!=null && Number.isFinite(Number(row[key])) && Number.isFinite(Number(row[axis])));
      visible.sort((a,b)=>a[axis]-b[axis]);
      plots.push({visible,key});
      return `<section class="panel training-plot"><div class="row between"><h3>${esc(name)}</h3>
      <div class="row"><button data-expand>放大</button><button data-format="svg">SVG</button><button data-format="png">PNG</button></div></div>
      ${chart(visible,{x:axis,y:key,group:'metricGroup',label:axis==='epoch'?'累计 Epoch':'累计步数',unit:name,numeric:true,breakBy:'run_id',domain,width})}
      <small data-chart-hover aria-hidden="true"></small></section>`;
    };
    const grid=el('[data-chart-grid]');
    grid.innerHTML=draw('训练 Loss','loss',train.concat(el('[data-overlay]').checked?label(val,'真实验证'):[]))+
      validation.map(([key,name])=>draw(name,key,label(val,'真实验证'))).join('')+
      draw('学习率','lr',label(sparse,'稀疏观测'))+
      (el('[data-diagnostics]').checked?diagnostics.map(([key,name])=>draw(name,key,key==='gradient_norm'?train:label(val,'真实验证'))).join(''):'');
    grid.querySelectorAll('.training-plot').forEach((panel,index)=>{
      const svg=$('svg.chart',panel);
      if(!svg)return;
      const {visible,key}=plots[index];
      const status=$('[data-chart-hover]',panel);
      const cursor=document.createElementNS('http://www.w3.org/2000/svg','path');
      cursor.setAttribute('class','chart-crosshair');
      cursor.setAttribute('visibility','hidden');
      svg.append(cursor);
      svg.onpointermove=event=>{
        if(drag)return;
        const point=new DOMPoint(event.clientX,event.clientY).matrixTransform(svg.getScreenCTM().inverse());
        if(point.x<52||point.x>567||point.y<23||point.y>177){svg.onpointerleave();return;}
        const [left,right]=domain||[Number(visible[0][axis]),Number(visible.at(-1)[axis])];
        const value=left+(point.x-52)/515*(right-left);
        let a=0,b=visible.length-1;
        while(a<b){
          const middle=(a+b)>>1;
          if(Number(visible[middle][axis])<value)a=middle+1;
          else b=middle;
        }
        const row=a>0&&Math.abs(visible[a-1][axis]-value)<Math.abs(visible[a][axis]-value)?visible[a-1]:visible[a];
        cursor.setAttribute('visibility','visible');
        cursor.setAttribute('d',`M${point.x} 23V177M52 ${point.y}H567`);
        const window=row.window_start?`（步 ${row.window_start}–${row.step}，${row.window_count} 条）`:'';
        status.textContent=`${row.metricGroup}${window} · 步 ${row.step} · Epoch ${row.epoch?.toFixed(3)??'—'} · ${Number(row[key]).toPrecision(6)}`;
      };
      svg.onpointerleave=()=>{cursor.setAttribute('visibility','hidden');status.textContent='';};
      svg.addEventListener('wheel',event=>{
        if(!event.ctrlKey || axis!=='step' || start>=end)return;
        event.preventDefault();
        const fraction=event.offsetX/svg.clientWidth;
        const factor=event.deltaY>0?1.25:0.8;
        const anchor=start+(end-start)*fraction, span=Math.max(2,(end-start)*factor);
        setRange(anchor-span*fraction,anchor+span*(1-fraction));
      },{passive:false});
      svg.onpointerdown=event=>{if(axis==='step'&&event.button===0){
        drag={x:event.clientX,width:svg.clientWidth};svg.setPointerCapture(event.pointerId);
      }};
      svg.onpointerup=event=>{
        if(!drag)return;
        const shift=Math.round((drag.x-event.clientX)/drag.width*(end-start));
        drag=null;
        const left=Math.min(series.step-(end-start),Math.max(step,start+shift));
        if(shift)setRange(left,left+(end-start));
      };
      svg.onpointercancel=()=>{drag=null;};
    });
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
    const {start,end}=selection();
    if(start<=end)setRange(start,end);
  });
  async function loadRaw(next=false) {
    const button=el('[data-raw]'), more=el('[data-next-raw]'), status=el('[data-chart-note]');
    const {stage,start,end}=selection();
    const selected=series.stages.filter(item=>(!stage||item.run_id===stage)&&item.start_step<=end&&item.end_step>=start);
    const page=next?offset+pageSize:0;
    const current=++generation;
    button.disabled=more.disabled=true;
    try {
      const responses=await Promise.allSettled(selected.map(async item=>{
        const rows=await api('training-history',{id:item.run_id,start,end,limit:pageSize,offset:page});
        return rows.map(row=>({...row,step:Number(row.step),original_split:row.split,split:'raw',run_id:item.run_id}));
      }));
      if(current!==generation||!container.isConnected)return;
      const available=responses.filter(result=>result.status==='fulfilled').map(result=>result.value);
      raw=available.flat().filter(row=>row.original_split==='train');
      offset=page;
      more.disabled=!available.some(rows=>rows.length===pageSize);
      status.textContent=`第 ${page/pageSize+1} 页 · ${raw.length} 条训练观测 · ${selected.length-available.length} 个阶段无可读原始记录`;
      render();
    }catch(error){status.innerHTML=note(error.message,true);}finally{button.disabled=false;}
  }
  el('[data-raw]').onclick=()=>loadRaw();
  el('[data-next-raw]').onclick=()=>loadRaw(true);
  el('[data-reset]').onclick=()=>{el('[data-chart-stage]').value='';setRange(step,series.step);};
  el('[data-download]').onclick=()=>{
    if(!raw.length){el('[data-chart-note]').textContent='先读取原始逐步观测';return;}
    const keys=['run_id','step','loss','si_sdr_db','lr','gradient_norm'];
    const csv=[keys.join(','),...raw.map(row=>keys.map(key=>'"'+String(row[key]??'').replaceAll('"','""')+'"').join(','))].join('\n');
    const url=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));
    const link=document.createElement('a');link.href=url;link.download='training-observations.csv';link.click();
    setTimeout(()=>URL.revokeObjectURL(url),1000);
  };
  render();
}
