import { api, esc, note, options, post, uri } from './ui.js';

const types = {
  bars:'分组柱状图', line:'折线图', box:'箱线图', histogram:'直方图',
  scatter:'散点图', heat:'热力图', crosstalk:'四区串扰热力图', cdf:'累计分布图（CDF）', pareto:'Pareto 前沿',
  waveform:'波形', spectrogram:'时频谱',
};
const palettes = {
  academic:['#0072b2','#d55e00','#009e73','#9a5292','#845a00','#3a729a','#bd3b5a','#52641b'],
  accessible:['#1170aa','#c7522b','#66399b','#26785d','#995987','#aa771f','#316b67','#555555'],
  mono:['#141c27','#3e4c59','#607080','#7d8995','#9ba3aa'],
};
const shapes = ['circle','square','diamond','triangle'];
const initialChart = {
  type:'bars', x:'source', series:'', aggregate:'mean', palette:'academic',
  background:'white', font:'system-ui', fontSize:15, width:1000, height:540,
  legend:true, axes:true, annotations:false, title:'',
  seriesLine:'mixed', seriesMark:'mixed', crosstalkSource:'',
};
const conditionNames = {
  dataset:'数据版本', split_hash:'划分摘要', split:'划分', reference:'参考语音', alignment:'对齐方式',
  protocol:'评测协议', sample_rate:'采样率', metric_version:'指标实现／计时条件', scoring_version:'基础评分实现',
  mic_count:'MIC 数量', layout:'阵列布局', step:'训练步数', model:'模型', stage:'训练阶段',
  training_budget:'训练预算', initialization:'初始化', architecture:'模型定义', parameters:'参数量',
  output_mode:'输出策略', range:'评测范围', shards:'场景分片',
};
const statusNames = {valid:'有效',missing:'缺失',not_applicable:'不适用',failed:'失败'};
const caseScopes = {active:'当前案例',favorite:'收藏案例',archived:'已归档案例',all:'全部案例'};
const aggregates = {mean:'均值',median:'中位数',min:'最小值',max:'最大值'};
const number = value => value == null || !Number.isFinite(value) ? '—' :
  value && (Math.abs(value)<0.001 || Math.abs(value)>=100000) ? value.toExponential(3) :
  Number(value.toFixed(4)).toLocaleString('zh-CN',{maximumFractionDigits:4});
const pct = value => Number.isFinite(value)?`${number(value*100)}%`:'—';
const ci = value => value?`[${value.map(number).join(', ')}]`:'—';
const average = values => values.reduce((a,b)=>a+b,0)/values.length;
const quantile = (sorted,p) => {
  const exact=(sorted.length-1)*p, lo=Math.floor(exact), hi=Math.ceil(exact);
  return sorted[lo]+(sorted[hi]-sorted[lo])*(exact-lo);
};
const pickAggregate = (values, key) => {
  const sorted=[...values].sort((a,b)=>a-b);
  if(key==='median')return quantile(sorted,.5);
  if(key==='min')return sorted[0];
  if(key==='max')return sorted.at(-1);
  return average(sorted);
};
const compact = (value, limit=32) => {
  const chars=Array.from(value);
  return chars.length>limit?`${chars.slice(0,limit-1).join('')}…`:value;
};
const displaySource = source => [
  source.experiment_number || source.experiment_title, source.group || source.algorithm,
  source.step==null?null:`${source.step} 步`, `${source.mic_count} MIC`,
  source.output_mode?.startsWith('V-')?`方案 ${source.output_mode.slice(2,8)}`:source.output_mode,
  source.first_scene?`${source.first_scene}–${source.last_scene}`:source.split,
  source.revision?`r${source.revision}`:source.run,
].filter(Boolean).join(' · ');
const lookup = (map, key) => map.get(key)?.short || '—';
const metricLabel = (metrics, name) => {
  const [title,unit]=metrics[name]||[name,''];
  return unit?`${title} (${unit})`:title;
};
const fieldLabel = (dimensions, metrics, key) => key==='source'?'评测来源':
  key.startsWith('metric:')?metricLabel(metrics,key.slice(7)):dimensions[key]||key;
const byKey = (items, get) => {
  const grouped = new Map();
  for(const item of items){
    const key=get(item);
    if(!grouped.has(key))grouped.set(key,[]);
    grouped.get(key).push(item);
  }
  return grouped;
};

function downloads(data, mime, filename) {
  const blob=data instanceof Blob?data:new Blob([data],{type:mime});
  const link=document.createElement('a'), url=URL.createObjectURL(blob);
  link.download=filename;link.href=url;link.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
}

function csv(rows) {
  const columns=[...new Set(rows.flatMap(row=>Object.keys(row)))];
  const cell = value => {
    let string=Array.isArray(value)?JSON.stringify(value):String(value??'');
    // Research notes and labels are data, including in spreadsheet readers.
    if(typeof value==='string' && /^[=+\-@\t\r]/.test(string))string="'"+string;
    return '"' + string.replaceAll('"','""') + '"';
  };
  return [columns.map(cell).join(','),...rows.map(row=>columns.map(key=>cell(row[key])).join(','))].join('\r\n');
}

async function raster(svg, width, height, scale, format) {
  const url=URL.createObjectURL(new Blob([svg],{type:'image/svg+xml;charset=utf-8'}));
  try{
    const img=new Image();
    img.src=url;await img.decode();
    const canvas=document.createElement('canvas');
    canvas.width=width*scale;canvas.height=height*scale;
    const ctx=canvas.getContext('2d');
    if(format==='image/jpeg'){
      ctx.fillStyle='#ffffff';ctx.fillRect(0,0,canvas.width,canvas.height);
    }
    ctx.drawImage(img,0,0,canvas.width,canvas.height);
    const blob=await new Promise(resolve=>canvas.toBlob(resolve,format,.96));
    if(!blob)throw Error('无法编码图表');
    return {blob,width:canvas.width,height:canvas.height};
  }finally{URL.revokeObjectURL(url);}
}

async function pdf(svg, width, height) {
  const image=await raster(svg,width,height,3,'image/jpeg');
  const bytes=new Uint8Array(await image.blob.arrayBuffer());
  const encoder=new TextEncoder(), parts=[], offsets=[0];
  let offset=0;
  const append=value=>{
    const content=typeof value==='string'?encoder.encode(value):value;
    parts.push(content);offset+=content.length;
  };
  const pageWidth=width*.75,pageHeight=height*.75;
  const draw=`q ${pageWidth} 0 0 ${pageHeight} 0 0 cm /Im0 Do Q`;
  const objects=[
    ['<< /Type /Catalog /Pages 2 0 R >>'],
    ['<< /Type /Pages /Kids [3 0 R] /Count 1 >>'],
    [`<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${pageWidth} ${pageHeight}] /Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>`],
    [`<< /Type /XObject /Subtype /Image /Width ${image.width} /Height ${image.height} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length ${bytes.length} >>\nstream\n`,bytes,'\nendstream'],
    [`<< /Length ${draw.length} >>\nstream\n${draw}\nendstream`],
  ];
  append('%PDF-1.4\n%ZonePick\n');
  objects.forEach((object,i)=>{
    offsets.push(offset);append(`${i+1} 0 obj\n`);object.forEach(append);append('\nendobj\n');
  });
  const xref=offset;
  append(`xref\n0 6\n0000000000 65535 f \n${offsets.slice(1).map(n=>`${String(n).padStart(10,'0')} 00000 n \n`).join('')}trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n${xref}\n%%EOF\n`);
  return new Blob(parts,{type:'application/pdf'});
}

function extent(values, includeZero=false){
  let lo=Infinity,hi=-Infinity;
  for(const value of values){lo=Math.min(lo,value);hi=Math.max(hi,value);}
  if(includeZero){lo=Math.min(lo,0);hi=Math.max(hi,0);}
  if(lo===hi){const pad=Math.max(Math.abs(lo)*.1,1e-6);return [lo-pad,hi+pad];}
  const margin=(hi-lo)*.055;
  return [includeZero&&lo===0?0:lo-margin,includeZero&&hi===0?0:hi+margin];
}
function domainForZoom(domain, zoom) {
  const [lo,hi]=domain, mid=(lo+hi)/2, half=(hi-lo)/2/zoom;
  return [mid-half,mid+half];
}
const place = ([lo,hi],start,end) => value => start+(value-lo)/(hi-lo)*(end-start);
const ticks = ([lo,hi], count=5) => Array.from({length:count+1},(_,i)=>lo+(hi-lo)*i/count);
const anchor = (x,y,text,extra='') => `<text x="${x}" y="${y}" ${extra}>${esc(text)}</text>`;
const segment = (x1,y1,x2,y2,extra='') => `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" ${extra}/>`;
const path = (values, color, dash='') => `<polyline points="${values.map(([x,y])=>`${x},${y}`).join(' ')}" fill="none" stroke="${color}" stroke-width="2" ${dash}/>`;
const rect = (x,y,width,height,extra='') => `<rect x="${x}" y="${y}" width="${width}" height="${height}" ${extra}>`;
const legendShape = (x,y,index,color) => {
  const name=shapes[index%shapes.length];
  if(name==='square')return `<rect x="${x-3.5}" y="${y-3.5}" width="7" height="7" fill="${color}"/>`;
  if(name==='diamond')return `<path d="M${x} ${y-5} l5 5 -5 5 -5 -5 Z" fill="${color}"/>`;
  if(name==='triangle')return `<path d="M${x} ${y-5} l5 9 h-10 Z" fill="${color}"/>`;
  return `<circle cx="${x}" cy="${y}" r="4" fill="${color}"/>`;
};
const mark = (x,y,index,color,caption,point) => `<g${point?.scene_id?` data-analysis-scene="${esc(point.scene_id)}" data-analysis-source="${esc(point.source)}"`:''}><title>${esc(caption)}</title>${legendShape(x,y,index,color)}</g>`;

function chartSeries(plot,map){
  let count=0;
  return [...byKey(plot,row=>JSON.stringify([row.source,row.group])).values()].map(points=>{
    const {source,group}=points[0], label=[lookup(map,source),group].filter(value=>value!=null&&value!=='').join(' · ');
    return {label,points,index:count++};
  });
}

function renderCrosstalk(result, chart, map, zoom) {
  const {width,height,fontSize,title,axes,annotations,legend}=chart;
  const source=map.has(chart.crosstalkSource)?chart.crosstalkSource:result.sources[0]?.id;
  const rows=result.crosstalk.filter(row=>row.source===source);
  if(!rows.length)return {empty:'所选来源与筛选条件下没有四区串扰记录'};
  const zones=['FL','FR','RL','RR'];
  const square=Math.min(width-(axes?170:40),height-(axes?145:70));
  const left=(width-square)/2, top=48, cell=square/4;
  const values=rows.map(row=>row[chart.aggregate]), min=Math.min(...values), max=Math.max(...values);
  const alpha=value=>min===max ? .68 : .14+.86*(value-min)/(max-min);
  const color=palettes[chart.palette][0];
  const cols=zones.map((zone,index)=>anchor(left+cell*(index+.5),top+square+22,zone,'text-anchor="middle"')).join('');
  const lines=zones.map((zone,index)=>anchor(left-10,top+cell*(index+.5)+5,zone,'text-anchor="end"')).join('');
  const colors=legend?anchor(left+square/2,height-12,`颜色尺度 ${number(min)} 至 ${number(max)} · ${aggregates[chart.aggregate]} α²`,'text-anchor="middle"'):'';
  const cells=zones.flatMap((output,j)=>zones.map((reference,i)=>{
    const row=rows.find(item=>item.output===output&&item.reference===reference), value=row?.[chart.aggregate];
    const x=left+cell*i, y=top+cell*j;
    const background=row?color:'#c9d0da', saturation=row?alpha(value):.34;
    return `${rect(x+1,y+1,cell-2,cell-2,`fill="${background}" fill-opacity="${saturation}"`)}
      <title>${output} ← ${reference} · ${number(value)} · N=${row?.n||0}</title></rect>
      ${annotations?anchor(x+cell/2,y+cell/2+4,number(value),`text-anchor="middle" fill="${saturation>.61?'#fff':'#243449'}"`):''}`;
  })).join('');
  const desc=title||`四区串扰 · ${lookup(map,source)}`;
  const svg=`<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(desc)}">
    <title>${esc(desc)}</title>${chart.background==='white'?`<rect width="${width}" height="${height}" fill="#fff"/>`:''}
    <g font-family="${esc(chart.font)}" font-size="${fontSize}" fill="#243449">
      ${anchor(width/2,29,compact(desc,60),'text-anchor="middle" font-weight="650"')}
      ${axes?cols+lines+anchor(left+square/2,top+square+45,'参考区域','text-anchor="middle"')+
        anchor(left-55,top+square/2,'输出区域',`text-anchor="middle" transform="rotate(-90 ${left-55} ${top+square/2})"`):''}
      ${cells}${colors}
    </g></svg>`;
  return {svg,message:'横轴为参考区，纵轴为输出区。联合投影系数平方 α²，无量纲。每个单元格按有效场景聚合。'};
}

function renderChart(result, chart, map, metadata, zoom, signal) {
  if(chart.type==='crosstalk')return renderCrosstalk(result,chart,map,zoom);
  const {width,height,type,fontSize,legend,axes,annotations,title}=chart;
  const {metric,chart_x:xKey}=result.config;
  const metricTitle=metricLabel(metadata.metrics,metric);
  let yLabel=metricTitle, xLabel=fieldLabel(metadata.dimensions,metadata.metrics,xKey);
  const distribution=['cdf','histogram'].includes(type), signalType=['waveform','spectrogram'].includes(type);
  let points=result.plot;
  if(distribution){
    xLabel=metricTitle;
    yLabel=type==='cdf'?'累计比例':'场景数';
  }
  if(type==='pareto'){
    points=points.filter(row=>map.get(row.source)?.timing?.protocol==='algorithm-wall-v2');
    const timings=new Set(points.map(row=>JSON.stringify(Object.fromEntries(
      Object.entries(map.get(row.source).timing).filter(([key])=>key!=='run_id')))));
    if(timings.size>1)return {empty:'所选来源的计时条件不同，请选择同一设备与测量配置的结果。'};
  }
  const series=signalType?[]:chartSeries(points,map);
  if(!points.length&&!signalType)return {empty:'当前筛选条件下没有可绘制的有效场景'};
  if(signalType&&!signal)return {empty:'选取场景和信号，再读取波形或时频谱'};
  const legendCols=Math.max(1,Math.floor(width/215));
  const shownLegend=series.slice(0,legendCols*3);
  const legendHeight=legend&&shownLegend.length?Math.ceil(shownLegend.length/legendCols)*22:0;
  const left=axes?90:22, right=width-24, top=title?56:26, bottom=height-(axes?74:24)-legendHeight;
  const colors=palettes[chart.palette], color=index=>colors[index%colors.length];
  const dash=index=>chart.seriesLine==='dashed'||(chart.seriesLine==='mixed'&&index%2)?'stroke-dasharray="6 3"':'';
  const shapeIndex=index=>chart.seriesMark==='mixed'?index:shapes.indexOf(chart.seriesMark);
  let plot='', xDomain=[],yDomain=[], categoryAxis=null, xPos,yPos;
  const labels=value=>Number.isFinite(value)?number(value):String(value);
  const xText = value => xKey==='source'&&!distribution?lookup(map,value):labels(value);
  const titleText = (row, x, y) => [lookup(map,row.source),row.scene_id,xText(x),labels(y)].join(' · ');
  let graphMessage='';
  if(signalType){
    xLabel='时间 (s)';
    yLabel=type==='waveform'?'播放幅值':'频率 (Hz)';
    xDomain=domainForZoom([0,signal.duration],zoom);
    yDomain=type==='waveform'?[-1,1]:[0,signal.rate/2];
    xPos=place(xDomain,left,right);yPos=place(yDomain,bottom,top);
    if(type==='waveform'){
      let waveform='';
      signal.points.forEach(({x,low,high})=>{waveform+=`M${xPos(x)} ${yPos(low)}V${yPos(high)}`;});
      plot=`<path d="${waveform}" stroke="${color(0)}" fill="none"/>`;
    }else{
      plot=`<image x="${xPos(0)}" y="${top}" width="${xPos(signal.duration)-xPos(0)}" height="${bottom-top}" preserveAspectRatio="none" href="${signal.spectrum}"/>`;
      graphMessage='Hann 256 点 STFT · 线性频率 · −85 至 −20 dBFS';
    }
  }else if(distribution){
    xDomain=domainForZoom(extent(points.map(row=>row.y)),zoom);
    xPos=place(xDomain,left,right);
    if(type==='cdf'){
      yDomain=[0,1];
      yPos=place(yDomain,bottom,top);
      for(const set of series){
        const sorted=set.points.map(row=>row.y).sort((a,b)=>a-b);
        const transformed=[[xPos(xDomain[0]),yPos(0)]];
        sorted.forEach((value,i)=>transformed.push([xPos(value),yPos(i/sorted.length)],[xPos(value),yPos((i+1)/sorted.length)]));
        transformed.push([xPos(xDomain[1]),yPos(1)]);
        plot+=`<g><title>${esc(set.label)} · N=${sorted.length}</title>${path(transformed,color(set.index),dash(set.index))}</g>`;
      }
    }else{
      const count=Math.min(36,Math.max(5,Math.ceil(Math.sqrt(points.length))));
      const binWidth=(xDomain[1]-xDomain[0])/count;
      const perSeries=series.map(set=>{
        const bins=Array(count).fill(0);
        for(const {y} of set.points)if(y>=xDomain[0]&&y<=xDomain[1]){
          bins[Math.min(count-1,Math.floor((y-xDomain[0])/binWidth))]++;
        }
        return bins;
      });
      yDomain=[0,Math.max(1,...perSeries.flat())];yPos=place(yDomain,bottom,top);
      perSeries.forEach((bins,s)=>bins.forEach((count,i)=>{
        if(!count)return;
        const lo=xDomain[0]+binWidth*i, binPixel=(right-left)/bins.length;
        const width=binPixel/series.length;
        plot+=`${rect(xPos(lo)+s*width,yPos(count),width,bottom-yPos(count),`fill="${color(s)}"`)}<title>${esc(series[s].label)} · ${labels(lo)}–${labels(lo+binWidth)} · N=${count}</title></rect>`;
      }));
    }
  }else if(type==='pareto'){
    xLabel=metricLabel(metadata.metrics,'rtf');
    const direction=metadata.metrics[metric][2];
    if(!direction || metric==='rtf')return {empty:'Pareto 图需要具有优化方向的性能指标和完整实测 RTF'};
    const summary=series.map(set=>({set,x:pickAggregate(set.points.map(row=>row.x),chart.aggregate),
      y:pickAggregate(set.points.map(row=>row.y),chart.aggregate)})).sort((a,b)=>a.x-b.x||(direction==='max'?b.y-a.y:a.y-b.y));
    const frontier=[];
    for(const row of summary){
      const previous=frontier.at(-1);
      if(!previous || (direction==='max'?row.y>previous.y:row.y<previous.y))frontier.push(row);
    }
    xDomain=domainForZoom(extent(summary.map(row=>row.x)),zoom);
    yDomain=extent(summary.map(row=>row.y));
    xPos=place(xDomain,left,right);yPos=place(yDomain,bottom,top);
    plot=path(frontier.map(row=>[xPos(row.x),yPos(row.y)]),'#515e70','stroke-dasharray="5 4"');
    plot+=summary.map(({set,x,y})=>mark(xPos(x),yPos(y),shapeIndex(set.index),color(set.index),`${set.label} · RTF ${labels(x)} · ${labels(y)} · N=${set.points.length}`)).join('');
    graphMessage='完整实测 RTF 与同一场景性能聚合。前沿按成本最小及性能方向计算。';
  }else{
    const allX=[...new Set(points.map(row=>row.x))];
    const numeric=allX.every(Number.isFinite);
    const categorical=['bars','box','heat'].includes(type)||!numeric;
    if(categorical){
      const max=Math.max(1,Math.floor((type==='heat'?30:40)/zoom));
      const sorted=numeric?allX.sort((a,b)=>a-b):allX.sort((a,b)=>String(a).localeCompare(String(b),'zh-CN',{numeric:true}));
      const shown=sorted.slice(0,max), step=(right-left)/shown.length;
      categoryAxis=shown;
      const positions=new Map(shown.map((value,i)=>[value,left+step*(i+.5)]));
      xPos=value=>positions.get(value);
      if(shown.length<allX.length)graphMessage=`显示前 ${shown.length} 个横轴值，共 ${allX.length} 个。可切换横轴或筛选范围。`;
    }else{
      xDomain=domainForZoom(extent(allX),zoom);xPos=place(xDomain,left,right);
    }
    const cells=series.map(set=>[...byKey(set.points,row=>row.x)].map(([x, rows])=>({
      x,rows, value:pickAggregate(rows.map(row=>row.y),chart.aggregate),
    })));
    const showValue=row=>xPos(row.x)!==undefined;
    const summaryValues=cells.flat().filter(showValue).map(row=>row.value);
    const rawValues=points.filter(showValue).map(row=>row.y);
    yDomain=extent(['line','bars','heat'].includes(type)?summaryValues:rawValues,type==='bars');
    yPos=place(yDomain,bottom,top);
    const availableWidth=categoryAxis?(right-left)/categoryAxis.length:12;
    const band=Math.max(1,Math.min(42,availableWidth*.8/series.length));
    for(const set of series){
      const grouped=cells[set.index].filter(showValue).sort((a,b)=>xPos(a.x)-xPos(b.x));
      const paint=color(set.index);
      const bandX=x=>xPos(x)+(set.index-(series.length-1)/2)*band;
      if(type==='bars'){
        plot+=grouped.map(({x, value, rows})=>{
          const zero=yPos(0), y=yPos(value), center=bandX(x);
          return `${rect(center-band*.42,Math.min(y,zero),band*.84,Math.max(1,Math.abs(y-zero)),`fill="${paint}"`)}<title>${esc(titleText(rows[0],x,value))} · N=${rows.length}</title></rect>${annotations?anchor(center,y-5,labels(value),'text-anchor="middle"'):''}`;
        }).join('');
      }else if(type==='line'){
        plot+=path(grouped.map(({x,value})=>[xPos(x),yPos(value)]),paint,dash(set.index));
        plot+=grouped.map(({x,value,rows})=>mark(xPos(x),yPos(value),shapeIndex(set.index),paint,titleText(rows[0],x,value),rows.length===1?rows[0]:null)).join('');
      }else if(type==='scatter'){
        plot+=set.points.filter(showValue).map(row=>mark(xPos(row.x),yPos(row.y),shapeIndex(set.index),paint,titleText(row,row.x,row.y),row)).join('');
      }else if(type==='heat'){
        const cellHeight=(bottom-top)/series.length;
        const cellWidth=(right-left)/categoryAxis.length;
        const opacity=place(yDomain,.12,1);
        plot+=grouped.map(({x,value,rows})=>{
          const y=top+set.index*cellHeight;
          return `${rect(xPos(x)-cellWidth/2+1,y+1,cellWidth-2,cellHeight-2,`fill="#0072b2" fill-opacity="${opacity(value)}"`)}<title>${esc(titleText(rows[0],x,value))} · N=${rows.length}</title></rect>${annotations?anchor(xPos(x),y+cellHeight/2,labels(value),`text-anchor="middle" fill="${opacity(value)>.55?'white':'#152231'}"`):''}`;
        }).join('');
      }else if(type==='box'){
        plot+=grouped.map(({x,rows})=>{
          const sorted=rows.map(row=>row.y).sort((a,b)=>a-b), cx=bandX(x);
          const [q1,q2,q3]=[.25,.5,.75].map(p=>quantile(sorted,p)), spread=q3-q1;
          const lower=sorted.find(value=>value>=q1-1.5*spread), upper=sorted.findLast(value=>value<=q3+1.5*spread);
          const boxWidth=band*.8;
          return `<g><title>${esc(titleText(rows[0],x,q2))} · Q1 ${labels(q1)} · Q3 ${labels(q3)} · N=${rows.length}</title>
            ${segment(cx,yPos(lower),cx,yPos(upper),`stroke="${paint}"`)}
            ${rect(cx-boxWidth/2,yPos(q3),boxWidth,Math.max(1,yPos(q1)-yPos(q3)),`fill="#ffffff" stroke="${paint}"`)}</rect>
            ${segment(cx-boxWidth/2,yPos(q2),cx+boxWidth/2,yPos(q2),`stroke="${paint}" stroke-width="2"`)}
            ${rows.filter(row=>row.y<lower||row.y>upper).map(row=>mark(cx,yPos(row.y),set.index,paint,titleText(row,x,row.y),row)).join('')}</g>`;
        }).join('');
      }
    }
    if(type==='heat'){
      yLabel='图例系列'; graphMessage=[graphMessage,`颜色尺度 ${labels(Math.min(...summaryValues))} 至 ${labels(Math.max(...summaryValues))} · ${metricTitle}`].filter(Boolean).join(' ');
    }
  }
  let axesMarkup='';
  if(axes){
    const yTicks=type==='heat'?[]:ticks(yDomain);
    axesMarkup+=yTicks.map(y=>`${segment(left,yPos(y),right,yPos(y),'stroke="#dbe2ea" stroke-width="1"')}
      ${anchor(left-9,yPos(y)+4,type==='cdf'?pct(y):labels(y),'text-anchor="end"')}`).join('');
    if(type==='heat'){
      const h=(bottom-top)/series.length;
      axesMarkup+=series.map((set,index)=>anchor(left-8,top+h*(index+.5),`S${set.index+1}`,'text-anchor="end"')).join('');
    }
    const xTicks=categoryAxis||ticks(xDomain);
    const labelInterval=categoryAxis?Math.max(1,Math.ceil(xTicks.length/Math.max(1,Math.floor((right-left)/84)))):1;
    axesMarkup+=xTicks.filter((_,i)=>i%labelInterval===0).map(x=>`${segment(xPos(x),bottom,xPos(x),bottom+5,'stroke="#627083"')}
      ${anchor(xPos(x),bottom+22,compact(xText(x),14),'text-anchor="middle"')}`).join('');
    axesMarkup+=segment(left,top,left,bottom,'stroke="#627083"')+segment(left,bottom,right,bottom,'stroke="#627083"');
    axesMarkup+=anchor((left+right)/2,bottom+47,xLabel,'text-anchor="middle"');
    axesMarkup+=anchor(19,(top+bottom)/2,yLabel,`text-anchor="middle" transform="rotate(-90 19 ${(top+bottom)/2})"`);
  }
  const legendMarkup=legend?shownLegend.map(({index,label})=>{
    const x=left+(index%legendCols)*(right-left)/legendCols, y=height-legendHeight+Math.floor(index/legendCols)*22+4;
    return `<g><title>${esc(label)}</title>${legendShape(x,y-4,shapeIndex(index),color(index))}
      ${anchor(x+12,y,`${type==='heat'?`S${index+1} · `:''}${compact(label,20)}`)}</g>`;
  }).join(''):'';
  if(legend&&shownLegend.length<series.length)graphMessage=[graphMessage,`图例收起 ${series.length-shownLegend.length} 个系列，导出数据保留完整系列。`].join(' ');
  const desc=title||`${types[type]} · ${metricTitle}`;
  const svg=`<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(desc)}">
    <title>${esc(desc)}</title><defs><clipPath id="zp-lab-clip"><rect x="${left}" y="${top}" width="${right-left}" height="${bottom-top}"/></clipPath></defs>
    ${chart.background==='white'?`<rect width="${width}" height="${height}" fill="#ffffff"/>`:''}
    <g font-family="${esc(chart.font)}" font-size="${fontSize}" fill="#243449">
      ${title?anchor(width/2,32,compact(title,74),'text-anchor="middle" font-weight="650"'):''}
      ${axesMarkup}<g clip-path="url(#zp-lab-clip)">${plot}</g>${legendMarkup}
    </g></svg>`;
  return {svg, message:graphMessage};
}

function sceneContext(selected, candidate, baseline, experimentId) {
  const source=selected.get(candidate.source);
  const base=selected.get(baseline);
  const parts=(value, prefix='')=>value?{
    [prefix+'mic']:value.mic_count, [prefix+'algorithm']:value.algorithm,
    ...(value.checkpoint?{[prefix+'checkpoint']:value.checkpoint}:{}),
    ...(value.listen_output?{[prefix+'output_mode']:value.listen_output}:{}),
  }:{};
  return {
    dataset:source.dataset, split:source.split||candidate.scene_id.split('-')[0],
    scene:candidate.scene_id, zone:candidate.zone||'FL', experiment:experimentId||source.experiment,
    ...parts(source), ...parts(base,'baseline_'),
  };
}

function legacyListeningMode(source){
  return source.checkpoint&&!source.listen_output;
}

function analysisTable(rows, headings, rowTemplate) {
  if(!rows.length)return note('当前条件下没有记录');
  return `<div class="table-wrap lab-table" tabindex="0" aria-label="${esc(headings[0])}数据表"><table>
    <thead><tr>${headings.map(label=>`<th scope="col">${esc(label)}</th>`).join('')}</tr></thead>
    <tbody>${rows.map(rowTemplate).join('')}</tbody></table></div>`;
}
const td = value => `<td>${esc(value)}</td>`;
const tr = cells => `<tr>${cells.map(td).join('')}</tr>`;
const statHead = ['N','Mean','Median','Std','P5','P95','Mean 95% CI'];
const statCells = row => [row.n,number(row.mean),number(row.median),number(row.std),number(row.p5),
  number(row.p95),ci(row.ci95)];
const statNote = result => `${result.method.unit}。Bootstrap ${result.method.bootstrap.iterations.toLocaleString()} 次，固定种子 ${result.method.bootstrap.seed}。CI 在至少两个有效场景时计算，推断以独立场景和当前所选范围为前提。`;
function conditionText(value){
  if(value==null)return '未知';
  if(Array.isArray(value))return value.map(item=>item??'未知').join(' · ');
  if(typeof value==='object')return Object.entries(value).map(([key,item])=>`${key}=${item}`).join(' · ')||'未知';
  return String(value);
}

function intersectContext(result, id, map){
  if(!id)return null;
  const opposite=result.comparisons.find(item=>item.source===id);
  if(!opposite)return null;
  const source=map.get(id), baseline=map.get(result.config.baseline);
  const differentFields=Object.entries(opposite.checks).filter(([,item])=>!item.equal);
  return `<details class="lab-conditions"><summary>${esc(source.short)} 与 ${esc(baseline.short)} · ${opposite.formal?'正式对照':'探索性对照'} · ${differentFields.length} 项不同或未知</summary>
    ${opposite.collections.length?`<p>共同正式清单 ${esc(opposite.collections.join(' / '))}</p>`:''}
    <p>已核验可配对的场景 ${opposite.eligible_scenes}。实验组、训练预算及输出策略见来源。</p>
    ${analysisTable(Object.entries(opposite.checks),['条件','当前','基准','核验'],([key,item])=>tr([
      conditionNames[key]||key,conditionText(item.left),conditionText(item.right),item.equal?'一致':item.left==null||item.right==null?'未核实':'不同',
    ]))}</details>`;
}

function signalFromWav(buffer, kind) {
  const view=new DataView(buffer);
  const fourcc=offset=>String.fromCharCode(...new Uint8Array(buffer,offset,4));
  if(buffer.byteLength<44||fourcc(0)!=='RIFF'||fourcc(8)!=='WAVE')throw Error('录音格式无法读取');
  let offset=12, rate, channels, bits, format, pcm;
  while(offset+8<=buffer.byteLength){
    const size=view.getUint32(offset+4,true), data=offset+8;
    if(data+size>buffer.byteLength)break;
    if(fourcc(offset)==='fmt '&&size>=16){
      format=view.getUint16(data,true);channels=view.getUint16(data+2,true);rate=view.getUint32(data+4,true);bits=view.getUint16(data+14,true);
    }
    if(fourcc(offset)==='data')pcm=[data,size];
    offset=data+size+(size%2);
  }
  if(format!==1||bits!==16||channels!==1||!rate||!pcm)throw Error('所选信号不是单声道 16 位 PCM');
  const samples=new Float32Array(pcm[1]>>1);
  for(let i=0;i<samples.length;i++)samples[i]=view.getInt16(pcm[0]+2*i,true)/32768;
  if(!samples.length)throw Error('信号为空');
  const duration=samples.length/rate, limit=Math.min(1400,samples.length);
  const points=[];
  for(let i=0;i<limit;i++){
    const start=Math.floor(i*samples.length/limit), end=Math.floor((i+1)*samples.length/limit);
    let low=1, high=-1;
    for(let j=start;j<end;j++){low=Math.min(low,samples[j]);high=Math.max(high,samples[j]);}
    points.push({x:(start+end-1)/2/rate,low,high});
  }
  if(kind==='waveform')return {samples,rate,duration,points};
  const width=350,bins=129,n=256, stride=Math.max(1,Math.floor((samples.length-n)/(width-1)));
  const canvas=document.createElement('canvas');canvas.width=width;canvas.height=bins;
  const ctx=canvas.getContext('2d'), image=ctx.createImageData(width,bins);
  const basis=Array.from({length:bins},(_,k)=>{
    const real=new Float64Array(n), imag=new Float64Array(n);
    for(let j=0;j<n;j++){
      const window=.5-.5*Math.cos(2*Math.PI*j/(n-1)), phase=2*Math.PI*k*j/n;
      real[j]=window*Math.cos(phase);imag[j]=window*Math.sin(phase);
    }
    return {real,imag};
  });
  const frames=[];
  for(let i=0;i<width;i++){
    const start=i*stride;
    for(let k=0;k<bins;k++){
      let re=0,im=0;
      for(let j=0;j<n;j++){const sample=samples[start+j]??0;re+=sample*basis[k].real[j];im+=sample*basis[k].imag[j];}
      const db=20*Math.log10(Math.max(1e-10,Math.hypot(re,im)/((k===0||k===n/2)?(n-1)/2:(n-1)/4)));
      frames.push({time_s:(start+n/2)/rate,frequency_hz:k*rate/n,dbfs:db});
      const t=Math.min(1,Math.max(0,(db+85)/65)), pixel=((bins-k-1)*width+i)*4;
      image.data.set([18+232*t*t,29+192*t,67+153*t*(1-t),255],pixel);
    }
  }
  ctx.putImageData(image,0,0);
  return {samples,rate,duration,points,frames,spectrum:canvas.toDataURL('image/png')};
}

export async function mountAnalysis(host,{experimentId='',openScene}={}) {
  let generation=0, sourceResponse, sources=new Map(), result, chart={...initialChart}, chartZoom=1, rendered, signal;
  let filters={}, plotFocus=null, staging=[], page=0, casesPerPage=15, sourceLimit=36;
  let ticket=0, datasetRequest;
  host.classList.add('statistics-lab');
  host.innerHTML=`<header class="lab-header"><div><h2>科研分析</h2><p class="muted">从已有评测比较方案、查阅分布并定位异常场景。</p></div>
    <button type="button" data-lab-reload>刷新来源</button></header>
    <div class="lab-controls" data-lab-controls></div><p data-lab-status class="lab-status" role="status"></p>
    <div data-lab-results></div>`;
  const el=selector=>host.querySelector(selector);
  const status=(message,error=false)=>{
    const target=el('[data-lab-status]');target.textContent=message;target.classList.toggle('error',error);
  };
  const value=name=>el(`[name="${name}"]`)?.value||'';
  const checked=name=>el(`[name="${name}"]`)?.checked||false;
  const selectedSources=()=>new Map((result?.sources||[]).map(row=>[row.id,sources.get(row.id)||{
    ...row,short:displaySource(row),long:displaySource(row),
  }]));
  const activeChart=()=>result?{...chart,type:chart.type}:chart;
  const chartIsSignal=()=>['waveform','spectrogram'].includes(chart.type);
  const comparators=()=>staging.map(id=>[id,sources.get(id).short]);
  const sourceChoices=()=>[...sources.values()].map(source=>[source.id,source.short]);
  const activeFilterDescription=()=>Object.entries(filters).map(([key,rule])=>{
    const content=Array.isArray(rule)?rule.join(' / '):[rule.min,rule.max].map(x=>x??'不限').join(' 至 ');
    return `<button type="button" class="lab-filter-chip" data-remove-filter="${esc(key)}" title="移除筛选">${esc(sourceResponse.dimensions[key])} · ${esc(content)} ×</button>`;
  }).join('');
  function drawSources(){
    const target=el('[data-lab-picks]');
    const search=value('sourceSearch').trim().toLowerCase();
    const owner=value('sourceOwner');
    const found=[...sources.values()].filter(row=>(!owner||row.experiment===owner)&&(!search||
      `${row.short} ${row.long} ${row.checkpoint||''} ${row.stage||''}`.toLowerCase().includes(search)));
    target.innerHTML=found.length?found.slice(0,sourceLimit).map(row=>`<label class="lab-source">
      <input type="checkbox" data-lab-source="${esc(row.id)}" ${staging.includes(row.id)?'checked':''}>
      <span><strong>${esc(row.short)}</strong><small>${esc(row.label||row.experiment_title)} · ${esc(row.reference||row.dataset)} ${row.latest===false?' · 历史修订':''}</small></span></label>`).join('')+
      (sourceLimit<found.length?`<button type="button" data-lab-more>显示更多 · ${found.length-sourceLimit} 项</button>`:''):note('没有符合搜索的评测来源');
    for(const input of target.querySelectorAll('[data-lab-source]'))input.onchange=()=>{
      if(input.checked&&staging.length>=12){input.checked=false;status('一次可对比最多 12 项来源',true);return;}
      staging=input.checked?[...staging,input.dataset.labSource]:staging.filter(id=>id!==input.dataset.labSource);
      syncPicks();
    };
    const more=target.querySelector('[data-lab-more]');
    if(more)more.onclick=()=>{sourceLimit+=36;drawSources();};
  }
  function syncPicks(preferred=value('baseline')){
    const baseline=el('[name="baseline"]');
    baseline.innerHTML=options([['','无基准'],...comparators()],staging.includes(preferred)?preferred:'');
    el('[data-lab-selection]').innerHTML=staging.map(id=>`<button type="button" class="lab-filter-chip" data-remove-source="${esc(id)}" title="移除来源">${esc(sources.get(id).short)} ×</button>`).join('')||'<span class="muted">尚未选择评测来源</span>';
    el('[data-lab-apply]').disabled=!staging.length;
    el('[data-lab-save]').disabled=!staging.length;
    for(const button of host.querySelectorAll('[data-remove-source]'))button.onclick=()=>{
      staging=staging.filter(id=>id!==button.dataset.removeSource);syncPicks();drawSources();
    };
  }
  function drawFilters(){
    el('[data-lab-filters]').innerHTML=activeFilterDescription()||'<span class="muted">全部场景</span>';
    for(const button of host.querySelectorAll('[data-remove-filter]'))button.onclick=()=>{
      delete filters[button.dataset.removeFilter];drawFilters();
    };
    const used=result?.dimensions;
    const dSelect=el('[name="filterDimension"]'), previous=dSelect.value;
    if(!used){
      dSelect.innerHTML=options([['','先载入一次结果']]);return;
    }
    dSelect.innerHTML=options([['','添加条件'],...Object.keys(used).map(key=>[key,sourceResponse.dimensions[key]])],previous);
    drawFilterEntry();
  }
  function drawFilterEntry(){
    const selection=value('filterDimension'), container=el('[data-lab-filter-entry]');
    if(!selection||!result?.dimensions[selection]){container.replaceChildren();return;}
    const rule=filters[selection];
    const numeric=sourceResponse.numeric_dimensions.includes(selection);
    const values=result.dimensions[selection];
    container.innerHTML=numeric?`<label>最小值<input type="number" step="any" name="filterMin" placeholder="${esc(number(values[0]))}" value="${esc(rule?.min??'')}"></label>
      <label>最大值<input type="number" step="any" name="filterMax" placeholder="${esc(number(values.at(-1)))}" value="${esc(rule?.max??'')}"></label>`:
      `<label>条件值<select name="filterCategory" multiple size="4">${values.map(item=>`<option value="${esc(item)}" ${rule?.includes(String(item))?'selected':''}>${esc(item)}</option>`).join('')}</select></label>`;
    container.innerHTML+='<button type="button" data-add-filter>加入条件</button>';
    container.querySelector('[data-add-filter]').onclick=()=>{
      let rule;
      if(numeric){
        const min=value('filterMin'), max=value('filterMax');
        rule={...(min!==''?{min:Number(min)}:{}),...(max!==''?{max:Number(max)}:{})};
        if(!Object.keys(rule).length || (rule.min??-Infinity)>(rule.max??Infinity)){
          status('请输入有效的区间端点',true);return;
        }
      }else{
        rule=[...container.querySelector('select').selectedOptions].map(option=>option.value);
        if(!rule.length||rule.length>64){status('请选择 1–64 个条件值',true);return;}
      }
      filters={...filters,[selection]:rule};drawFilters();status('已加入条件，点击计算分析应用筛选。');
    };
  }
  function normalizeSource(list){
    const labels=new Map(), output=new Map();
    for(const row of list){
      const long=displaySource(row);
      const mode=({deployment:'完整模型',raw:'原始输出',frozen:'冻结增益',fixed:'固定增益',
        adaptive_m0:'自适应 M0'})[row.output_mode]||(row.output_mode?.startsWith('V-')?`方案 ${row.output_mode.slice(2,8)}`:'');
      const base=[row.experiment_number||row.experiment_title,row.group||row.algorithm,
        row.step==null?'':`${row.step} 步`,`${row.mic_count} MIC`,mode].filter(Boolean).join(' · ');
      const unique=(labels.get(base)||0)+1;labels.set(base,unique);
      const short=unique>1?`${base} · ${unique}`:base;
      output.set(row.id,{...row,short,long});
    }
    return output;
  }
  const curQuery=()=>({
    id:experimentId,sources:staging,baseline:value('baseline')||null,metric:value('metric')||'si_sdri_db',
    group:value('group'),filters,failure:value('failure')||'low',marked_only:checked('markedOnly'),
    case_scope:value('caseScope')||'active',
    chart_x:chart.type==='pareto'?'metric:rtf':['histogram','cdf'].includes(chart.type)?'source':chart.x,
    chart_series:chart.series,
  });

  function drawPlans(){
    el('[name="saved"]').innerHTML=options([['','载入已保存方案'],...sourceResponse.plans.map(plan=>[plan.id,plan.name])]);
  }
  function drawControls(saved={}){
    const owners=new Map([...sources.values()].map(row=>[row.experiment,[row.experiment_number,row.experiment_title].filter(Boolean).join(' · ')]));
    el('[data-lab-controls]').innerHTML=`
      <div class="lab-layout">
        <section class="lab-card">
          <div class="lab-card-heading"><h3>评测来源</h3><div class="lab-tools">
            <label>正式对照<select name="collection">${options([['','选择正式清单'],...Object.entries(sourceResponse.collections).map(([id,item])=>[id,item.name])])}</select></label>
            <label>实验范围<select name="sourceOwner">${options([['','所有实验'],...[...owners]],owners.has(experimentId)?experimentId:'')}</select></label>
          </div></div>
          <label class="lab-search">搜索模型、组、阶段或检查点<input type="search" name="sourceSearch" placeholder="搜索评测来源"></label>
          <div class="lab-source-list" data-lab-picks></div>
          <div class="lab-selected" data-lab-selection></div>
        </section>
        <section class="lab-card">
          <div class="lab-card-heading"><h3>分析设置</h3></div>
          <div class="lab-form-grid">
            <label>指标<select name="metric">${options(Object.keys(sourceResponse.metrics).map(key=>[key,metricLabel(sourceResponse.metrics,key)]),saved.metric||'si_sdri_db')}</select></label>
            <label>基准来源<select name="baseline"></select></label>
            <label>分组统计<select name="group">${options([['','按来源汇总'],...Object.entries(sourceResponse.dimensions)],saved.group||'')}</select></label>
            <label>保存方案<select name="saved"></select></label>
          </div>
          <details class="lab-filter-panel"><summary>场景筛选</summary><div class="lab-selected" data-lab-filters></div>
            <div class="lab-tools lab-filter-editor"><label>筛选字段<select name="filterDimension"></select></label><div class="lab-tools" data-lab-filter-entry></div></div>
          </details>
          <div class="lab-tools lab-actions">
            <button type="button" class="primary" data-lab-apply>计算分析</button>
            <button type="button" data-lab-save>保存对比方案</button>
          </div>
        </section>
      </div>`;
    el('[name="sourceSearch"]').oninput=()=>{sourceLimit=36;drawSources();};
    el('[name="sourceOwner"]').onchange=()=>{sourceLimit=36;drawSources();};
    el('[name="filterDimension"]').onchange=drawFilterEntry;
    el('[name="collection"]').onchange=()=>{
      const id=value('collection');
      if(!id)return;
      staging=[...sources.values()].filter(row=>row.collections.includes(id)).map(row=>row.id).slice(0,12);
      syncPicks(staging[0]);drawSources();status(`已载入 ${staging.length} 项正式修订。`);
    };
    el('[name="saved"]').onchange=()=>{
      const plan=sourceResponse.plans.find(item=>item.id===value('saved'));
      if(!plan)return;
      if(plan.query.sources.some(id=>!sources.has(id))){status('保存方案的一项或多项评测已不可用。',true);return;}
      staging=[...plan.query.sources];filters={...plan.query.filters};
      chart={...initialChart,...plan.chart};chartZoom=1;
      el('[name="metric"]').value=plan.query.metric;el('[name="group"]').value=plan.query.group;
      syncPicks(plan.query.baseline);drawSources();drawFilters();run(plan.query);
    };
    el('[data-lab-apply]').onclick=()=>run();
    el('[data-lab-save]').onclick=()=>showSave();
    drawPlans();drawSources();syncPicks(saved.baseline);drawFilters();
  }

  function showSave(){
    const dialog=document.createElement('dialog');
    dialog.className='lab-dialog';
    dialog.innerHTML=`<form><h3>保存对比方案</h3><label>方案名称<input name="name" required maxlength="100"></label>
      <p class="lab-dialog-error" role="alert"></p><div class="lab-tools"><button type="button" data-close>取消</button><button class="primary">保存</button></div></form>`;
    host.append(dialog);
    dialog.querySelector('[data-close]').onclick=()=>dialog.close();
    dialog.querySelector('form').onsubmit=async event=>{
      event.preventDefault();
      const button=dialog.querySelector('.primary');button.disabled=true;
      try{
        const plan=await post('evaluation-analysis-state',{...curQuery(),action:'save', name:new FormData(event.target).get('name'),chart});
        sourceResponse.plans.push(plan);drawPlans();status(`已保存「${plan.name}」。`);dialog.close();
      }catch(error){dialog.querySelector('[role="alert"]').textContent=error.message;button.disabled=false;}
    };
    dialog.addEventListener('close',()=>dialog.remove(),{once:true});
    dialog.showModal();
  }

  function statMarkup(){
    const map=selectedSources(), metric=result.config.metric;
    const direction=sourceResponse.metrics[metric][2];
    const hasFormal=result.comparisons.length>0&&result.comparisons.every(item=>item.formal);
    const measured=result.stats.map(row=>row.mean).filter(Number.isFinite);
    const best=direction==='max'?Math.max(...measured):Math.min(...measured);
    const base=result.config.baseline;
    const sourceRow=row=>{
      const labels=Object.entries(row.statuses).map(([key,count])=>`${statusNames[key]||key} ${count}`).join(' · ');
      const title=lookup(map,row.source)+(row.source===base?' · 基准':'');
      const highlight=hasFormal&&direction&&row.mean===best;
      return `<tr><th scope="row">${esc(title)}</th>${statCells(row).map((item,i)=>i===1&&highlight?
        `<td class="lab-best">${esc(item)} <small>最优</small></td>`:td(item)).join('')}${td(labels||'—')}</tr>`;
    };
    return `<section class="lab-card lab-result-card">
      <div class="lab-card-heading"><div><h3>${esc(metricLabel(sourceResponse.metrics,metric))}</h3><p class="muted">${esc(statNote(result))}</p></div></div>
      ${analysisTable(result.stats,['评测来源',...statHead,'座区状态'],sourceRow)}
      ${result.config.group?`<details><summary>查看分组统计 · ${esc(sourceResponse.dimensions[result.config.group])}</summary>
        ${analysisTable(result.groups.slice(0,350),['评测来源','分组',...statHead.slice(0,-1)],row=>tr([lookup(map,row.source),row.group??'字段缺失',...statCells(row).slice(0,-1)]))}
        ${result.groups.length>350?`<p class="muted">前 350 个分组，共 ${result.groups.length} 个。完整分组随分析配置下载。</p>`:''}</details>`:''}
      ${base?`<section class="lab-pair"><h4>基准差值</h4><p class="muted">差值等于当前减基准。配对统计使用共同有效座区的场景均值。胜率包含平局作为分母。同一指标的双侧精确符号检验使用 Holm 校正。</p>
        ${analysisTable(result.comparisons,['评测来源','对照类型','总体 Δ','相对 Δ','配对 N','配对 Mean','配对 95% CI','有效座区','排除座区','胜率','平局','符号检验 p','Holm p'],row=>tr([
          lookup(map,row.source),row.formal?'正式对照':map.get(row.source).kind==='legacy'||map.get(base).kind==='legacy'?'历史参考':'探索性对照',number(row.absolute),pct(row.relative),
          row.paired.n,number(row.paired.mean),ci(row.paired.ci95),row.paired.rows,row.paired.excluded_rows,
          pct(row.paired.win_rate),row.paired.ties,number(row.paired.p_value),number(row.paired.p_holm),
        ]))}
        ${result.comparisons.map(row=>intersectContext(result,row.source,map)).join('')}</section>`:''}
    </section>`;
  }

  function chartMarkup(){
    const metrics=Object.keys(sourceResponse.metrics).filter(key=>result.metrics.includes(key));
    const dimensions=Object.entries(sourceResponse.dimensions).filter(([key])=>result.dimensions[key]);
    const xKeys=[['source','评测来源'],...dimensions,...metrics.map(key=>[`metric:${key}`,metricLabel(sourceResponse.metrics,key)])];
    return `<section class="lab-card lab-result-card" data-lab-chart>
      <div class="lab-card-heading"><div><h3>图表工作台</h3><p class="muted" data-chart-description></p></div><button type="button" data-chart-full>全屏图表</button></div>
      <div class="lab-tools lab-chart-tools">
        <label>图表类型<select name="chartType">${options(Object.entries(types),chart.type)}</select></label>
        <label>横轴<select name="chartX">${options(xKeys,chart.x)}</select></label>
        <label>纵轴<select name="chartY">${options(Object.keys(sourceResponse.metrics).map(key=>[key,metricLabel(sourceResponse.metrics,key)]),result.config.metric)}</select></label>
        <label>图例分组<select name="chartSeries">${options([['','按评测来源'],...dimensions],chart.series)}</select></label>
        <label>统计方式<select name="chartAggregate">${options(Object.entries(aggregates),chart.aggregate)}</select></label>
        <label ${chart.type==='crosstalk'?'':'hidden'}>矩阵来源<select name="crosstalkSource">${options(result.sources.map(row=>[row.id,lookup(selectedSources(),row.id)]),chart.crosstalkSource)}</select></label>
      </div>
      <div data-lab-signal-controls></div>
      <div class="lab-tools lab-zoom" aria-label="图表缩放"><button type="button" data-chart-zoom="in">放大</button><button type="button" data-chart-zoom="out">缩小</button><button type="button" data-chart-zoom="reset">重置缩放</button><span class="muted" data-chart-zoom-log></span></div>
      <div class="lab-figure" data-lab-figure tabindex="0" aria-label="科研图表"></div><p class="lab-status" role="status" data-figure-status></p>
      <details class="lab-paper"><summary>论文绘图与导出</summary>
        <div class="lab-paper-form">
          <label>图题<input name="paperTitle" maxlength="120" value="${esc(chart.title)}"></label>
          <label>背景<select name="paperBackground">${options([['white','纯白'],['transparent','透明']],chart.background)}</select></label>
          <label>配色<select name="paperPalette">${options([['academic','学术配色'],['accessible','色盲友好'],['mono','灰度']],chart.palette)}</select></label>
          <label>字体<select name="paperFont">${options([['system-ui','系统字体'],['serif','衬线字体'],['monospace','等宽字体']],chart.font)}</select></label>
          <label>字号 (px)<input type="number" min="9" max="34" name="paperFontSize" value="${chart.fontSize}"></label>
          <label>宽 (px)<input type="number" min="480" max="2200" name="paperWidth" value="${chart.width}"></label>
          <label>高 (px)<input type="number" min="330" max="1600" name="paperHeight" value="${chart.height}"></label>
          <label>线型<select name="paperLine">${options([['mixed','按系列'],['solid','实线'],['dashed','虚线']],chart.seriesLine)}</select></label>
          <label>标记<select name="paperMark">${options([['mixed','按系列'],['circle','圆'],['square','方形'],['diamond','菱形'],['triangle','三角形']],chart.seriesMark)}</select></label>
          <label class="lab-check"><input type="checkbox" name="paperLegend" ${chart.legend?'checked':''}>图例</label>
          <label class="lab-check"><input type="checkbox" name="paperAxes" ${chart.axes?'checked':''}>坐标轴</label>
          <label class="lab-check"><input type="checkbox" name="paperAnnotations" ${chart.annotations?'checked':''}>数值标注</label>
        </div>
        <div class="lab-tools lab-downloads">${[['png','PNG · 3×'],['svg','SVG'],['pdf','PDF · 3×'],['csv','原始 CSV'],['json','分析与绘图配置']].map(([key,title])=>`<button type="button" data-chart-export="${key}">${title}</button>`).join('')}</div>
      </details>
    </section>`;
  }

  function contextFor(candidate){
    const map=selectedSources(), base=result.config.baseline;
    const verified=result.comparisons.find(row=>row.source===candidate.source)?.listening_scenes||[];
    const pair=base&&verified.includes(candidate.scene_id)&&!legacyListeningMode(map.get(base))&&
      !legacyListeningMode(map.get(candidate.source))?base:null;
    const context=sceneContext(map,candidate,pair,experimentId);
    if(legacyListeningMode(map.get(candidate.source))){
      context.algorithm='identity';
      context.checkpoint='';
    }
    return context;
  }
  function bindSceneLink(link,candidate){
    if(typeof openScene==='function')link.onclick=event=>{event.preventDefault();openScene(contextFor(candidate));};
  }
  function figureStatus(message,error=false){
    const target=el('[data-figure-status]');target.textContent=message;target.classList.toggle('error',error);
  }
  function drawFigure(){
    const target=el('[data-lab-figure]');
    if(!target)return;
    rendered=renderChart(result,activeChart(),selectedSources(),sourceResponse,chartZoom,signal);
    target.innerHTML=rendered.svg||note(rendered.empty);
    el('[data-chart-zoom-log]').textContent=`×${number(chartZoom)}`;
    el('[data-chart-description]').textContent=rendered.message||
      (chartIsSignal()?'同一场景的已存储信号。播放增益与场景试听一致。':'图中的每个观测从场景及所选座区聚合。');
    for(const mark of target.querySelectorAll('[data-analysis-scene]'))mark.onclick=()=>{
      plotFocus={source:mark.dataset.analysisSource,scene_id:mark.dataset.analysisScene};
      renderFocus();
    };
    for(const button of host.querySelectorAll('[data-chart-export]')){
      button.disabled=!rendered.svg&&['png','svg','pdf'].includes(button.dataset.chartExport);
    }
  }
  function drawSignalControls(){
    const target=el('[data-lab-signal-controls]');
    if(!chartIsSignal()){target.replaceChildren();return;}
    const seen=new Map();
    for(const row of result.rows){
      if(!seen.has(row.source))seen.set(row.source,new Set());
      seen.get(row.source).add(row.scene_id);
    }
    const sourceOptions=sourceChoices().filter(([id])=>seen.has(id));
    const initial=seen.has(plotFocus?.source)?plotFocus.source:sourceOptions[0]?.[0];
    target.innerHTML=`<div class="lab-tools">
      <label>评测来源<select name="signalSource">${options(sourceOptions,initial)}</select></label>
      <label>场景<select name="signalScene"></select></label>
      <label>座区<select name="signalZone">${options(['FL','FR','RL','RR'],plotFocus?.zone||'FL')}</select></label>
      <label>信号<select name="signalKind">${options([['reference','参考语音'],['mixture','原始混合'],['estimate','已生成算法输出']])}</select></label>
      <button type="button" data-signal-load ${initial?'':'disabled'}>读取信号</button></div>`;
    function sceneChoice(){
      el('[name="signalScene"]').innerHTML=options([...(seen.get(value('signalSource'))||[])].sort(),plotFocus?.scene_id);
    }
    el('[name="signalSource"]').onchange=sceneChoice;sceneChoice();
    el('[data-signal-load]').onclick=async()=>{
      const signalTicket=++generation;
      const candidate={source:value('signalSource'),scene_id:value('signalScene'),zone:value('signalZone')};
      const row=sources.get(candidate.source), kind=value('signalKind'), type=chart.type;
      if(!row||!candidate.scene_id)return;
      if(kind==='estimate'&&legacyListeningMode(row)){
        figureStatus('此历史输出缺少可用的试听方案。可查看归档统计或同场景的参考信号。',true);return;
      }
      const ctx=contextFor(candidate);
      const channel=kind==='mixture'?(row.layout?.split(' / ')[0]||(row.mic_count===2?'M9':'M0')):candidate.zone;
      const audioArgs={dataset:ctx.dataset,split:ctx.split,scene:ctx.scene,mic:ctx.mic,algorithm:ctx.algorithm,
        checkpoint:ctx.checkpoint||'',output_mode:ctx.output_mode||'deployment',kind,channel};
      figureStatus('正在读取信号…');signal=null;drawFigure();
      try{
        const response=await fetch(uri('/api/v2/audio',audioArgs));
        if(!response.ok)throw Error((await response.json().catch(()=>({}))).error||`音频读取失败 HTTP ${response.status}`);
        const buffer=await response.arrayBuffer();
        if(signalTicket!==generation||type!==chart.type||!host.isConnected)return;
        signal={...signalFromWav(buffer,type),candidate,kind};
        drawFigure();figureStatus(`${ctx.scene} · ${channel} · ${signal.rate.toLocaleString()} Hz · ${number(signal.duration)} s`);
      }catch(error){if(signalTicket===generation)figureStatus(error.message,true);}
    };
  }

  function renderFocus(){
    const target=el('[data-lab-focus]');
    if(!target)return;
    if(!plotFocus){target.replaceChildren();return;}
    const candidate={...plotFocus,zone:plotFocus.zone||result.rows.find(row=>
      row.source===plotFocus.source&&row.scene_id===plotFocus.scene_id&&row.activity==='有目标')?.zone||'FL'};
    const context=contextFor(candidate);
    target.innerHTML=`<p>已选 ${esc(candidate.scene_id)} · ${esc(candidate.zone)} · ${esc(lookup(selectedSources(),candidate.source))}
      <a data-plot-scene href="${esc(uri('/scene',context))}">打开场景</a> <button type="button" data-clear-focus>取消定位</button></p>`;
    bindSceneLink(target.querySelector('[data-plot-scene]'),candidate);
    target.querySelector('[data-clear-focus]').onclick=()=>{plotFocus=null;renderFocus();};
  }

  function showCase(candidate, trigger){
    const dialog=document.createElement('dialog');
    const map=selectedSources(), input=map.get(candidate.source);
    dialog.className='lab-dialog';
    dialog.innerHTML=`<form><h3>${esc(candidate.scene_id)} · ${esc(candidate.zone||'全场景')}</h3>
      <p class="muted">${esc(input.long)} · ${esc(metricLabel(sourceResponse.metrics,candidate.metric))} ${number(candidate.value)}</p>
      <label class="lab-check"><input type="checkbox" name="marked" ${candidate.marked?'checked':''}>标记供复核</label>
      <label class="lab-check"><input type="checkbox" name="favorite" ${candidate.favorite?'checked':''}>收藏案例</label>
      <label class="lab-check"><input type="checkbox" name="archived" ${candidate.archived?'checked':''}>归档案例</label>
      ${sourceResponse.hypothesis?`<label class="lab-check"><input type="checkbox" name="linkHypothesis" ${candidate.hypothesis?'checked':''}>关联当前实验的研究假设</label>
        <p class="muted">${esc(candidate.hypothesis?.text||sourceResponse.hypothesis)}</p>`:''}
      <label>研究备注<textarea name="note" rows="5" maxlength="2000">${esc(candidate.note)}</textarea></label>
      <p class="lab-dialog-error" role="alert"></p><div class="lab-tools"><button type="button" data-close>取消</button><button class="primary">保存标记与备注</button></div></form>`;
    host.append(dialog);
    dialog.querySelector('[data-close]').onclick=()=>dialog.close();
    dialog.querySelector('form').onsubmit=async event=>{
      event.preventDefault();
      const button=dialog.querySelector('.primary'), fields=new FormData(event.target);
      button.disabled=true;
      try{
        const updated=await post('evaluation-analysis-state',{...candidate,id:experimentId,action:'case',
          marked:fields.has('marked'),favorite:fields.has('favorite'),archived:fields.has('archived'),
          link_hypothesis:fields.has('linkHypothesis'),note:fields.get('note')});
        Object.assign(candidate,updated);
        dialog.close();drawFailures();status('研究记录已保存。');
        el(`[data-case-edit="${candidate.id}"]`)?.focus();
      }catch(error){dialog.querySelector('[role="alert"]').textContent=error.message;button.disabled=false;}
    };
    dialog.addEventListener('close',()=>{dialog.remove();if(trigger.isConnected)trigger.focus();},{once:true});
    dialog.showModal();
  }

  function drawFailures(){
    const map=selectedSources(), sameQuery=result.config.failure;
    const scope=result.config.case_scope;
    const candidateFilter=result.failure.filter(row=>(!result.config.marked_only||row.marked)&&
      (scope!=='favorite'||row.favorite)&&(scope==='all'||(scope==='archived')===row.archived));
    const total=Math.ceil(candidateFilter.length/casesPerPage);
    page=Math.min(page,Math.max(0,total-1));
    const visible=candidateFilter.slice(page*casesPerPage,(page+1)*casesPerPage);
    const target=el('[data-lab-failures]');
    target.innerHTML=`<section class="lab-card lab-result-card">
      <div class="lab-card-heading"><div><h3>失败案例</h3><p class="muted">按每个来源、每个场景的最严重座区排序。</p></div>
        <div class="lab-tools"><label>排序依据<select name="failure">${options(Object.entries(sourceResponse.failures).map(([key,[label]])=>[key,label]),sameQuery)}</select></label>
        <label>案例范围<select name="caseScope">${options(Object.entries(caseScopes),scope)}</select></label>
        <label class="lab-check"><input type="checkbox" name="markedOnly" ${result.config.marked_only?'checked':''}>仅已标记</label></div></div>
      ${sameQuery==='regression'&&!result.config.baseline?note('请选择基准以查找配对退化场景。'):''}
      ${analysisTable(visible,['场景','座区','评测来源','排序值','备注','操作'],candidate=>{
        const ctx=contextFor(candidate);
        const source=map.get(candidate.source);
        const unavailable=legacyListeningMode(source);
        const label=ctx.baseline_algorithm?'配对试听':'打开场景';
        return `<tr><th scope="row">${esc(candidate.scene_id)}</th>${td(candidate.zone)}${td(lookup(map,candidate.source))}
          ${td(number(candidate.value))}${td(candidate.note?compact(candidate.note,28):[
            candidate.marked?'已标记':'',candidate.favorite?'已收藏':'',candidate.archived?'已归档':'',
          ].filter(Boolean).join(' · ')||'—')}
          <td><div class="lab-case-actions">
            <a href="${esc(uri('/scene',ctx))}" data-case-link="${candidate.id}">${unavailable?'打开参考场景':label}</a>
            <button type="button" data-case-edit="${candidate.id}">${candidate.marked?'编辑标记':'标记／备注'}</button>
            <button type="button" data-case-focus="${candidate.id}">定位图表</button>
          </div></td></tr>`;
      })}
      ${total>1?`<div class="lab-tools lab-pagination"><button type="button" data-case-page="previous" ${page===0?'disabled':''}>上一页</button>
        <span>第 ${page+1} / ${total} 页 · ${result.failure_count} 个场景</span>
        <button type="button" data-case-page="next" ${page===total-1?'disabled':''}>下一页</button></div>`:''}
      ${result.failure_count>250?'<p class="muted">最多显示最严重的 250 个案例。缩小筛选范围以查看其余场景。</p>':''}
    </section>`;
    for(const candidate of visible){
      const edit=el(`[data-case-edit="${candidate.id}"]`);
      edit.onclick=()=>showCase(candidate,edit);
      el(`[data-case-focus="${candidate.id}"]`).onclick=()=>{
        plotFocus=candidate;renderFocus();drawSignalControls();
        el('[data-lab-chart]').scrollIntoView({block:'nearest'});
      };
      const link=el(`[data-case-link="${candidate.id}"]`);
      if(link)bindSceneLink(link,candidate);
    }
    for(const button of target.querySelectorAll('[data-case-page]'))button.onclick=()=>{
      const selector=`[data-case-page="${button.dataset.casePage}"]`;
      page+=button.dataset.casePage==='next'?1:-1;drawFailures();
      (el(selector)?.disabled?el('[name="failure"]'):el(selector))?.focus();
    };
    el('[name="failure"]').onchange=()=>run();
    el('[name="caseScope"]').onchange=()=>run();
    el('[name="markedOnly"]').onchange=()=>run();
  }

  function updatePaper(){
    const limit=(name, min, max, fallback)=>{
      const result=Math.round(Number(value(name)));
      return result>=min && result<=max?result:fallback;
    };
    chart={
      ...chart,title:value('paperTitle'),background:value('paperBackground'),palette:value('paperPalette'),
      font:value('paperFont'),fontSize:limit('paperFontSize',9,34,chart.fontSize),
      width:limit('paperWidth',480,2200,chart.width),height:limit('paperHeight',330,1600,chart.height),
      legend:checked('paperLegend'),axes:checked('paperAxes'),annotations:checked('paperAnnotations'),
      seriesLine:value('paperLine'),seriesMark:value('paperMark'),
    };
    el('[name="paperFontSize"]').value=chart.fontSize;
    el('[name="paperWidth"]').value=chart.width;
    el('[name="paperHeight"]').value=chart.height;
    drawFigure();
  }

  async function exportChart(kind, button){
    const source=selectedSources();
    const filename='zonepick-'+(experimentId?sources.values().next().value.experiment_number.toLowerCase()||'analysis':'analysis')+'-'+activeChart().type;
    button.disabled=true;
    try{
      if(kind==='json'){
        const {stats,groups,comparisons,method,config}=result;
      const signalConfig=signal?{candidate:signal.candidate, kind:signal.kind, rate:signal.rate, duration:signal.duration}:null;
        const payload={schema:1,experiment:experimentId,query:config,method,chart:activeChart(),zoom:chartZoom,
          sources:[...source.values()].map(({short,long,...immutable})=>immutable),
          stats,groups,comparisons,crosstalk:result.crosstalk,signal:signalConfig};
        downloads(JSON.stringify(payload,null,2),'application/json',`${filename}.json`);
      }else if(kind==='csv'){
        let rows=result.rows;
        if(chartIsSignal()&&signal){
          rows=signal.frames||Array.from(signal.samples,(amplitude,index)=>({time_s:index/signal.rate,amplitude}));
        }
        downloads('\uFEFF'+csv(rows),'text/csv;charset=utf-8',`${filename}.csv`);
      }else if(rendered.svg){
        if(kind==='svg')downloads(rendered.svg,'image/svg+xml;charset=utf-8',`${filename}.svg`);
        if(kind==='png'){
          const output=await raster(rendered.svg,chart.width,chart.height,3,'image/png');
          downloads(output.blob,'image/png',`${filename}.png`);
        }
        if(kind==='pdf')downloads(await pdf(rendered.svg,chart.width,chart.height),'application/pdf',`${filename}.pdf`);
      }
      figureStatus('已准备下载文件。');
    }catch(error){figureStatus(error.message,true);}
    finally{button.disabled=false;}
  }

  function bindChart(){
    const type=el('[name="chartType"]');
    const x=el('[name="chartX"]'), y=el('[name="chartY"]'), series=el('[name="chartSeries"]');
    const adjust=()=>{
      const distribution=['cdf','histogram'].includes(chart.type), matrix=chart.type==='crosstalk';
      x.disabled=distribution||chart.type==='pareto'||chartIsSignal()||matrix;
      y.disabled=chartIsSignal()||matrix;series.disabled=chartIsSignal()||matrix;
      el('[name="crosstalkSource"]').closest('label').hidden=!matrix;
      for(const button of host.querySelectorAll('[data-chart-zoom]'))button.disabled=matrix;
      el('[name="chartAggregate"]').disabled=['cdf','histogram','box','scatter','waveform','spectrogram'].includes(chart.type);
    };
    type.onchange=()=>{
      chart={...chart,type:type.value};chartZoom=1;signal=null;generation++;
      if(chart.type==='pareto'||result.config.chart_x!==curQuery().chart_x)run();
      else{adjust();drawSignalControls();drawFigure();}
    };
    x.onchange=()=>{chart={...chart,x:x.value};chartZoom=1;run();};
    y.onchange=()=>{el('[name="metric"]').value=y.value;chartZoom=1;run();};
    series.onchange=()=>{chart={...chart,series:series.value};run();};
    el('[name="crosstalkSource"]').onchange=event=>{chart={...chart,crosstalkSource:event.target.value};drawFigure();};
    el('[name="chartAggregate"]').onchange=event=>{chart={...chart,aggregate:event.target.value};drawFigure();};
    el('[data-chart-full]').onclick=async()=>{
      const target=el('[data-lab-chart]');
      try{
        if(document.fullscreenElement){await document.exitFullscreen();return;}
        if(target.requestFullscreen){await target.requestFullscreen();return;}
        target.classList.toggle('lab-expanded');
      }catch{target.classList.toggle('lab-expanded');}
    };
    for(const button of host.querySelectorAll('[data-chart-zoom]'))button.onclick=()=>{
      const mode=button.dataset.chartZoom;
      chartZoom=mode==='reset'?1:Math.max(1,Math.min(16,chartZoom*(mode==='in'?2:.5)));
      drawFigure();
    };
    for(const input of host.querySelectorAll('[name^="paper"]'))input.onchange=updatePaper;
    for(const button of host.querySelectorAll('[data-chart-export]'))button.onclick=()=>exportChart(button.dataset.chartExport,button);
    adjust();drawSignalControls();drawFigure();
  }

  function drawResults(){
    el('[data-lab-results]').innerHTML=statMarkup()+chartMarkup()+
      '<div class="lab-focus" data-lab-focus role="status"></div><div data-lab-failures></div>';
    bindChart();renderFocus();drawFailures();
  }
  async function run(overrides={}){
    const current=++ticket;
    const preservePaper=el('.lab-paper')?.open;
    const focusName=document.activeElement?.name;
    const params={...curQuery(),...overrides,id:experimentId};
    if(!params.sources.length){status('至少选择一项评测来源。',true);return;}
    el('[data-lab-apply]').disabled=true;
    status('正在读取归档并计算场景统计…');
    try{
      const response=await post('evaluation-analysis',params);
      if(current!==ticket||!host.isConnected)return;
      result=response;page=0;signal=null;generation++;
      if(plotFocus&&!response.rows.some(row=>row.source===plotFocus.source&&row.scene_id===plotFocus.scene_id))plotFocus=null;
      drawFilters();drawResults();
      if(preservePaper)el('.lab-paper').open=true;
      if(focusName)el(`[name="${CSS.escape(focusName)}"]`)?.focus();
      status(`已读取 ${result.sources.length} 项评测 · ${result.rows.length.toLocaleString()} 条场景座区记录`);
    }catch(error){
      if(current===ticket)status(error.message,true);
    }finally{
      if(current===ticket&&host.isConnected)el('[data-lab-apply]').disabled=!staging.length;
    }
  }
  async function load(){
    const existing=result?.config||{};
    const current=++datasetRequest;
    el('[data-lab-reload]').disabled=true;
    status('正在读取评测来源…');
    try{
      const response=await api('evaluation-analysis-sources',experimentId?{id:experimentId}:undefined);
      if(current!==datasetRequest||!host.isConnected)return;
      sourceResponse=response;
      sources=normalizeSource(response.sources);
      staging=staging.filter(id=>sources.has(id));
      if(!staging.length){
        const choice=[...sources.values()].find(row=>row.experiment===experimentId)||
          (!experimentId?[...sources.values()][0]:null);
        if(choice)staging=[choice.id];
      }
      drawControls(existing);
      if(staging.length)await run(existing.sources?.every(id=>sources.has(id))?existing:{});
      else status(experimentId?'本实验尚无归档评测。可以选择其他实验来源。':'当前没有归档评测。');
      if(response.unavailable.length)status(`有 ${response.unavailable.length} 个归档目录暂不可读。`,true);
    }catch(error){if(current===datasetRequest)status(error.message,true);}
    finally{if(current===datasetRequest&&host.isConnected)el('[data-lab-reload]').disabled=false;}
  }
  datasetRequest=0;
  el('[data-lab-reload]').onclick=load;
  await load();
}
