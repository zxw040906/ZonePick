import { envelope } from './time-series.js';

export const $ = (selector, root = document) => root.querySelector(selector);
export const esc = value => String(value ?? '—').replace(/[&<>"']/g, char => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));
export const num = (value, digits = 2) => value == null || value === '' || !Number.isFinite(Number(value)) ? '—' : Number(value).toFixed(digits);
export const units = bytes => bytes == null ? '—' : `${num(bytes / 1e9)} GB`;
export const uri = (path, params = {}) => `${path}?${new URLSearchParams(params)}`;
export async function request(path, params, options) {
  const response = await fetch(params ? uri(path, params) : path, options);
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw Error(error.error || `HTTP ${response.status}`);
  }
  return response.json();
}
export const api = (route, params, options) => request(`/api/v2/${route}`, params, options);
export const post = (route,data) => api(route,null,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
export async function waitAction(task, cancelled = () => false, progress = null) {
  while (!cancelled()) {
    const result = await api('action-status',{id:task});
    if (result.status==='completed') return result.result;
    if (result.status==='failed') throw Error(result.error);
    progress?.(result);
    await new Promise(resolve=>setTimeout(resolve,800));
  }
}
const paths = {
 home:'M3 10l9-7 9 7v10h-6v-6H9v6H3z', wave:'M3 11v2m4-6v10m5-14v18m5-14v10m4-6v2',
 flask:'M9 3h6m-5 0v7L4 20h16l-6-10V3M8 15h8',
 layers:'M12 3l9 5-9 5-9-5zm-9 9 9 5 9-5m-18 5 9 5 9-5',
 db:'M3 6c0-5 18-5 18 0s-18 5-18 0v12c0 5 18 5 18 0V6M3 12c0 5 18 5 18 0',
 cpu:'M6 6h12v12H6zM9 9h6v6H9zM9 3v3m6-3v3m-6 12v3m6-3v3M3 9h3m-3 6h3m12-6h3m-3 6h3',
 chart:'M4 19h16M7 15v-4m5 4V7m5 8V3', car:'M3 16v-4l3-6h12l3 6v4H3zm1 0v3m16-3v3M4 12h16',
 folder:'M3 6h7l2 2h9v11H3z', target:'M20 11a8 8 0 1 1-7-7m4 0 2 2 3 0-5 5-3 0-2 2'
};
export const icon = name => `<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${paths[name] || paths.chart}"/></svg>`;
export const badge = (status,label) => `<span class="badge ${({completed:'good',archived:'good',failed:'bad',archive_failed:'bad',publication_failed:'bad',running:'warn',invalidated:'bad'})[status] || ''}">${esc(label||({completed:'已完成',archived:'已归档',failed:'失败',archive_failed:'归档失败',publication_failed:'发布失败',running:'运行中',planned:'计划中',paused:'暂停',queued:'等待资源',cancelled:'已取消',invalidated:'已失效',pending:'待归档',reused:'已复用',discarded:'已丢弃'})[status] || status)}</span>`;
export function archiveDownloadName(entry, run, name) {
  if (!entry.number) return name;
  const experiment=entry.number.replace('-','');
  const stats=run['statistics.json']||{};
  const end=stats.end_step??run.metadata.training_steps;
  const step=run.metadata.evaluation_protocol==='neural-training-validation-v1'&&end!=null
    ? `-step${String(end).padStart(6,'0')}`:'';
  const source=run.metadata.run_id.replace(/[^a-zA-Z0-9-]/g,'-');
  return `${experiment}${step}-${source}-${name}`;
}

export function hero(title, english, intro, dashboard = false) {
  return `<section class="hero"><div><h1>${esc(dashboard ? '项目总览' : title)}</h1><p>${esc(intro)}</p></div></section>`;
}
export const heading = (name, title, english = '') => `<h2><span class="accent">${icon(name)}</span>${esc(title)}</h2>`;
export const panel = (name,title,english,content) => `<section class="panel">${heading(name,title,english)}${content}</section>`;
export const note = (message, error = false) => `<p class="notice${error ? ' error' : ''}">${esc(message)}</p>`;
export const options = (items, selected) => items.map(item => {
  const [id,label] = Array.isArray(item) ? item : [item,item];
  return `<option value="${esc(id)}" ${String(id) === String(selected) ? 'selected' : ''}>${esc(label)}</option>`;
}).join('');
export const naturalOrder = (a='',b='') => (a||'').localeCompare(b||'','zh-CN',{numeric:true});
const experimentNumber = row => row.number||row.experiment_number||'';
export const compareExperiments = (a,b) => Number(!experimentNumber(a))-Number(!experimentNumber(b))||
  naturalOrder(experimentNumber(a),experimentNumber(b));
export const experimentLabel = row => [experimentNumber(row)||'未归属实验',row.title||row.experiment_title].filter(Boolean).join(' · ');
export const compareSeries = (a,b) => compareExperiments(a,b)||
  Number(!a.group_name)-Number(!b.group_name)||naturalOrder(a.group_name,b.group_name)||
  (a.series_number??Infinity)-(b.series_number??Infinity)||naturalOrder(a.series_date||a.date,b.series_date||b.date);
export function groupedOptions(items, selected) {
  const groups=new Map();
  for(const [group,value,label] of items) {
    if(!groups.has(group))groups.set(group,[]);
    groups.get(group).push([value,label]);
  }
  return [...groups].map(([label,choices])=>
    `<optgroup label="${esc(label)}">${options(choices,selected)}</optgroup>`).join('');
}
export const table = (rows, columns) => rows.length ? `<div class="table-wrap"><table><thead><tr>${columns.map(([,label])=>`<th>${esc(label)}</th>`).join('')}</tr></thead><tbody>${rows.map(row=>`<tr>${columns.map(([key,,format])=>`<td>${esc(format ? format(row[key]) : row[key])}</td>`).join('')}</tr>`).join('')}</tbody></table></div>` : note('暂无记录');
const colors = ['#3768f7','#8858f4','#1f9d77','#d58123','#74839e'];
export function chart(rows, {x='mic_count', y='si_sdr_db', group='algorithm', label='MIC 数量', unit='SI-SDR (dB)', numeric=false, breakBy=null, domain=null, width=800} = {}) {
  const points = rows.filter(row => num(row[x]) !== '—' && num(row[y]) !== '—');
  if (!points.length) return note('此运行未记录该指标');
  const names = [...new Set(points.map(row=>row[group] || unit))];
  const xs = points.map(row=>Number(row[x])), ys = points.map(row=>Number(row[y]));
  const left = 52, right = 567, top = 23, bottom = 177;
  const extent = values => values.reduce(([min,max],value)=>[Math.min(min,value),Math.max(max,value)],[Infinity,-Infinity]);
  const [xmin,xmax] = domain || extent(xs);
  const [smallest,largest] = extent(ys);
  const spread = largest-smallest;
  const tickSize = spread ? 10**Math.floor(Math.log10(spread)) : 1;
  const ymin = spread ? Math.floor(smallest/tickSize)*tickSize : smallest;
  const ymax = spread ? Math.ceil(largest/tickSize)*tickSize : largest;
  // A shared exponent avoids rounding the entire power / LR axis to zero.
  const magnitude=Math.max(Math.abs(smallest),Math.abs(largest));
  const exponent=magnitude>0&&magnitude<0.001?Math.floor(Math.log10(magnitude)):0;
  const scale=10**exponent||1;
  const axisUnit=exponent?`${unit} (×10^${exponent})`:unit;
  const digits = spread ? Math.min(5,Math.max(1,1-Math.floor(Math.log10(spread/scale)))) : 2;
  const xp = value => xmin === xmax ? (left+right)/2 : left + (value-xmin)/(xmax-xmin)*(right-left);
  const yp = value => ymin === ymax ? (top+bottom)/2 : bottom - (value-ymin)/(ymax-ymin)*(bottom-top);
  const range=xmax-xmin;
  const power=range?10**Math.floor(Math.log10(range/6)):1;
  const step=([1,2,2.5,5,10].find(n=>n*power>=range/6)||10)*power;
  const first=Math.ceil(xmin/step)*step;
  const xticks = numeric&&range
    ? Array.from({length:Math.max(0,Math.floor((xmax-first)/step+1e-9)+1)},(_,i)=>first+i*step)
    : [...new Set(xs)].sort((a,b)=>a-b);
  const tickText=value=>Math.abs(value)>=1000?`${Number((value/1000).toFixed(2))}k`:Number(value.toFixed(4));
  const yticks = ymin === ymax ? [ymin] : Array.from({length:5},(_,i)=> ymin+(ymax-ymin)*i/4);
  return `<svg class="chart" viewBox="0 0 590 217" role="img" aria-label="${esc(unit)}">${yticks.map(y=>`<line x1="${left}" x2="${right}" y1="${yp(y)}" y2="${yp(y)}"/><text x="45" y="${yp(y)+4}" text-anchor="end">${num(y/scale,digits)}</text>`).join('')}
  ${xticks.filter((_,i)=>xticks.length<=9 || i % Math.ceil(xticks.length/8) === 0).map(x=>`<line x1="${xp(x)}" x2="${xp(x)}" y1="${top}" y2="${bottom}"/><text x="${xp(x)}" y="195" text-anchor="middle">${numeric?tickText(x):x}</text>`).join('')}
  <text x="10" y="12">${esc(axisUnit)}</text><text x="310" y="213" text-anchor="middle">${esc(label)}</text>
  ${names.map((name,i)=>{
    const values=points.filter(p=>(p[group] || unit)===name).sort((a,b)=>a[x]-b[x]), color=colors[i%colors.length];
    const spans=[];
    for(const point of values){
      const span=spans.at(-1), previous=span?.at(-1);
      if(!previous || (breakBy && point[breakBy]!==previous[breakBy]) ||
        (point.window_start && previous.window_start && Number(point.window_start)>Number(previous.step)+1) ||
        (point.split==='raw' && point.step>previous.step+1))spans.push([point]);
      else span.push(point);
    }
    const diagnostic = name === '真实验证' || name === 'val';
    const shown = spans.map(span=>diagnostic ? span : envelope(span,x,y,xmin,xmax,width));
    return shown.map(span=>`<polyline fill="none" stroke="${color}" stroke-width="2"
      ${diagnostic?'stroke-dasharray="5 3"':''}
      points="${span.map(p=>`${xp(p[x]).toFixed(2)},${yp(p[y]).toFixed(2)}`).join(' ')}"/>${
      (diagnostic || !numeric || span.length===1 ? span : []).map(p=>`<circle cx="${xp(p[x])}" cy="${yp(p[y])}" r="2.5" fill="var(--surface, white)" stroke="${color}" stroke-width="2"><title>${esc(name)} · ${esc(p[x])} · ${Number(p[y]).toString()}</title></circle>`).join('')
    }`).join('');
  }).join('')}</svg><div class="chart-legend">${names.map((name,i)=>`<span class="${name==='val'||name==='真实验证'?'validation':''}" style="--series-color:${colors[i%colors.length]}">${esc(name)}</span>`).join('')}</div>`;
}

export function preferredDataset(versions) {
  return ['small_v2','pilot_v2','pilot_v1','smoke_v2','smoke_v1']
    .map(id=>versions.find(version=>version.id===id)).find(Boolean) || versions.at(-1);
}
