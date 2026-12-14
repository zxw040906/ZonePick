import {$,api,esc,experimentLabel,icon,uri} from './ui.js';

const root=document.documentElement;
const defaults={accent:'blue',opacity:82,blur:22,motion:'auto',rail:'open',width:232};
let prefs={...defaults};
try { Object.assign(prefs,JSON.parse(localStorage.getItem('zonepick.shell'))); } catch {}
const system=matchMedia('(prefers-color-scheme: dark)');
function paint(){
  const theme=localStorage.getItem('zonepick.theme')||'system';
  root.dataset.theme=theme==='system'?(system.matches?'dark':'light'):theme;
  root.dataset.density=localStorage.getItem('zonepick.density')||'comfortable';
  for(const key of ['accent','motion','rail'])root.dataset[key]=prefs[key];
  root.style.setProperty('--tint',prefs.opacity+'%');
  root.style.setProperty('--blur',prefs.blur+'px');
  root.style.setProperty('--rail',prefs.width+'px');
  $('#rail-toggle').setAttribute('aria-expanded',String(prefs.rail==='open'));
}
function saveShell(){
  localStorage.setItem('zonepick.shell',JSON.stringify(prefs));
}
function settings(){
  const dialog=$('#preferences');
  $('#appearance').value=localStorage.getItem('zonepick.theme')||'system';
  $('#density').checked=localStorage.getItem('zonepick.density')==='compact';
  for(const key of Object.keys(defaults))dialog.querySelector('[name='+key+']').value=prefs[key];
  dialog.oninput=({target})=>{
    if(target.id==='appearance')localStorage.setItem('zonepick.theme',target.value);
    else if(target.id==='density')localStorage.setItem('zonepick.density',target.checked?'compact':'comfortable');
    else if(Object.hasOwn(defaults,target.name))prefs[target.name]=target.value;
    paint();
    if(target.type!=='range')saveShell();
  };
  dialog.onchange=({target})=>{if(target.type==='range')saveShell();};
  dialog.onclose=saveShell;
  $('#reset-look').onclick=()=>{
    prefs={...defaults};
    for(const key of ['theme','density'])localStorage.removeItem('zonepick.'+key);
    paint();saveShell();settings();
  };
  if(!dialog.open)dialog.showModal();
}
let catalog=[],versions=[];
export function indexProject(experiments,data){
  versions=data||[];
  catalog=(experiments||[]).filter(e=>e.number).sort((a,b)=>b.number.localeCompare(a.number));
  shortcuts();
}
export function shortcuts(){
  const box=$('#recent-links');
  if(box)box.innerHTML=catalog.slice(0,3).map(e=>`<a data-nav href="${esc(uri('/experiments',{id:e.experiment_id}))}" title="${esc(e.title)}">${icon('flask')}<span>${esc(e.number)}</span></a>`).join('');
}
export function taskLink(row){
  if(row.workflow_id)return uri('/experiments',{id:row.experiment_id,tab:'training',workflow:row.workflow_id});
  if(row.kind==='scene-lab')return uri('/scene-lab',row.local_run?{run:row.local_run}:{});
  if(row.kind==='train'&&row.run_id)return uri('/training',{run:row.run_id});
  if(row.experiment_id)return uri(row.kind?.startsWith('evaluat')?'/evaluations':'/experiments',{id:row.experiment_id,stage:row.source_run||''});
  return row.run_id?uri('/training',{run:row.run_id}):'';
}
export function bindShell(pages){
  paint();system.addEventListener('change',paint);
  $('#rail-toggle').onclick=()=>{prefs.rail=prefs.rail==='open'?'closed':'open';paint();saveShell();};
  $('#look').onclick=settings;
  const dialog=$('#commands'), input=$('#command-input'), results=$('#matches');
  async function open(){
    if(dialog.open)return;
    input.value='';dialog.showModal();input.focus();
    $('#index-status').textContent='';
    const entries=Object.entries(pages).map(([url,[,title]])=>[title,url]);
    entries.push(['任务中心','#tasks-button'],['外观设置','#look']);
    entries.push(...catalog.map(e=>[experimentLabel(e),uri('/experiments',{id:e.experiment_id})]));
    for(const v of versions)entries.push(['数据集 · '+v.id,uri('/scene',{dataset:v.id,split:'val'})]);
    function filter(){
      const q=input.value.trim().toLowerCase();
      const rows=entries.filter(([label])=>label.toLowerCase().includes(q));
      const scene=/^(train|test|val)-(\d{6})$/.exec(q);
      if(scene)for(const v of versions)if(+scene[2]<v.config.counts[scene[1]])rows.unshift([v.id+' · '+q,uri('/scene',{dataset:v.id,split:scene[1],scene:q})]);
      results.innerHTML=rows.slice(0,60).map(([label,url])=>url.startsWith('#')?
        `<button data-action="${url}">${esc(label)}</button>`:`<a data-nav href="${esc(url)}">${esc(label)}</a>`).join('')||'<p>没有匹配项</p>';
    }
    input.oninput=filter;filter();
    const [models,tasks]=await Promise.allSettled([api('models'),api('tasks',{compact:1})]);
    if(!dialog.open||input.oninput!==filter)return;
    for(const m of models.value||[])entries.push([['模型',m.experiment_number,m.group_name,m.id].filter(Boolean).join(' · '),uri('/models',{run:m.run_id,checkpoint:m.id})]);
    for(const row of [...tasks.value?.jobs||[],...tasks.value?.actions||[]])
      entries.push([['任务',row.kind,row.status,row.run_id||row.source_run,row.evaluation_id].filter(Boolean).join(' · '),taskLink(row)||'#tasks-button']);
    $('#index-status').textContent=[models,tasks].some(r=>r.status==='rejected')?'部分索引读取失败':'';
    if(document.activeElement===input)filter();
  }
  results.onclick=event=>{
    const item=event.target.closest('a,button');if(!item)return;
    dialog.close();if(item.dataset.action)$(item.dataset.action).click();
  };
  dialog.onkeydown=event=>{
    const items=[input,...results.querySelectorAll('a,button')];
    if(event.key==='Enter'&&event.target===input){event.preventDefault();items[1]?.click()}
    if(['ArrowDown','ArrowUp'].includes(event.key)){
      event.preventDefault();
      items[(items.indexOf(event.target)+(event.key==='ArrowDown'?1:-1)+items.length)%items.length].focus();
    }
  };
  $('#search').onclick=open;
  document.addEventListener('keydown',e=>{
    if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='k'&&!document.querySelector('dialog[open]')){e.preventDefault();open()}
  });
  const network=()=>$('#network').hidden=navigator.onLine;
  window.addEventListener('offline',network);window.addEventListener('online',network);network();
}

// A soft edge lens for the sticky toolbar. Keep the content plane undistorted.
function toolbarLens(){
  if(!CSS.supports('backdrop-filter','url("#lens")')||!window.ResizeObserver)return;
  const bar=$('#topbar'),cache=new Map();
  const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
  svg.setAttribute('width','0');svg.setAttribute('height','0');svg.style.position='absolute';
  svg.innerHTML='<defs><filter id="lens" x="0" y="0" width="100%" height="100%" color-interpolation-filters="sRGB"><feImage preserveAspectRatio="none" width="100%" height="100%" result="map"/><feDisplacementMap in="SourceGraphic" in2="map" xChannelSelector="R" yChannelSelector="G"/></filter></defs>';
  document.body.append(svg);
  const ease=t=>t*t*(3-2*t);
  function map(w,h){
    const canvas=document.createElement('canvas');canvas.width=w;canvas.height=h;
    const ctx=canvas.getContext('2d'),image=ctx.createImageData(w,h);
    const edge=9,vector=new Float32Array(w*h*2);
    let peak=0;
    for(let y=0;y<h;y++)for(let x=0;x<w;x++){
      const d=Math.min(x,y,w-1-x,h-1-y);
      if(d>=edge)continue;
      const k=edge*ease(ease(1-d/edge))*Math.min(1,d/2);
      const i=2*(y*w+x);
      vector[i]=(1-2*x/w)*k;vector[i+1]=(1-2*y/h)*k;
      peak=Math.max(peak,Math.abs(vector[i]),Math.abs(vector[i+1]));
    }
    const scale=2*peak*.58||1;
    for(let i=0;i<w*h;i++){
      image.data[4*i]=127.5+255*vector[2*i]/scale;
      image.data[4*i+1]=127.5+255*vector[2*i+1]/scale;
      image.data[4*i+3]=255;
    }
    ctx.putImageData(image,0,0);
    return [canvas.toDataURL(),scale];
  }
  let scheduled;
  new ResizeObserver(()=>{
    clearTimeout(scheduled);
    scheduled=setTimeout(()=>{
      const w=bar.offsetWidth,h=bar.offsetHeight,key=w+'x'+h;
      if(!w||!h||w*h>700000)return;
      if(!cache.has(key)){
        if(cache.size===4)cache.delete(cache.keys().next().value);
        cache.set(key,map(w,h));
      }
      const [url,scale]=cache.get(key);
      $('feImage',svg).setAttribute('href',url);
      $('feDisplacementMap',svg).setAttribute('scale',scale);
      bar.style.setProperty('--lens','url("#lens")');
    },120);
  }).observe(bar);
}
toolbarLens();
