import { $, api, badge, compareExperiments, esc, experimentLabel, icon, naturalOrder, note, preferredDataset, uri } from './ui.js';
import { dashboard, datasets, experiments, system, training } from './pages.js';
import { models } from './models.js';
import { scene } from './scene.js';

const pages = {
  '/':['home','项目总览','Dashboard',dashboard],
  '/scene':['wave','场景试听','Scene Explorer',scene],
  '/experiments':['flask','科研实验','Experiments',experiments],
  '/evaluations':['chart','科研评测','', (view,query)=>experiments(view,query,{evaluation:true})],
  '/training':['layers','模型训练','Training',training],
  '/models':['folder','模型库','',models],
  '/datasets':['db','数据集管理','Datasets',datasets],
  '/system':['cpu','运行环境','System',system],
};
let dispose;
let generation = 0;
const content = $('#content');
function navigation(path) {
  const link = href => {
    const [name, label] = pages[href];
    return `<a data-nav href="${href}" aria-label="${label}" title="${label}" ${path===href?'class="active" aria-current="page"':''}>${icon(name)}<span>${label}</span></a>`;
  };
  $('#sidebar').innerHTML = `<a class="brand" href="/" data-nav aria-label="ZonePick 首页">
    <span class="brand-mark">${icon('wave')}</span><span class="brand-text"><b>ZonePick</b><small>车载区域拾音科研平台</small></span></a>
    <nav aria-label="工作台导航">
      ${link('/')}
      <div class="nav-group"><span class="nav-label">科研工作流</span>${['/experiments','/training','/models','/evaluations','/scene'].map(link).join('')}</div>
      <div class="nav-group"><span class="nav-label">资源与环境</span>${['/datasets','/system'].map(link).join('')}</div>
    </nav>`;
}
function bindAppearance() {
  $('#tasks-button').onclick=taskCenter;
  const appearance=$('#appearance'), density=$('#density');
  appearance.value=localStorage.getItem('zonepick.theme')||'system';
  density.checked=localStorage.getItem('zonepick.density')==='compact';
  appearance.onchange=()=>{localStorage.setItem('zonepick.theme',appearance.value);applyAppearance();};
  density.onchange=()=>{localStorage.setItem('zonepick.density',density.checked?'compact':'comfortable');applyAppearance();};
}
async function topbar() {
  const results = await Promise.allSettled([api('system'),api('datasets'),api('research')]);
  const [system, data, archive] = results.map(r=>r.value);
  const dataset = data ? preferredDataset(data.versions) : null;
  const train = system?.training;
  const recent = [...(archive?.experiments||[])].sort((a,b)=>(b.date||'').localeCompare(a.date||''))[0];
  $('#project-status').innerHTML = [
    ['db',dataset?.id || '暂无数据集'],
    ['flask',recent?.number || '暂无实验'],
    ['layers',train?.status==='running' ? `训练 ${train.step}/${train.target_step}` : system ? '训练空闲' : '训练状态不可用'],
    ['cpu',`主机 GPU ${system?.gpu.length ?? '—'} 张`]
  ].map(([name,value])=>`<span class="chip">${icon(name)}${esc(value)}</span>`).join('');
}
function taskCenter() {
  if($('#task-center'))return;
  const dialog=document.createElement('dialog');
  dialog.id='task-center';dialog.className='research-dialog';
  dialog.setAttribute('aria-labelledby','task-title');
  dialog.innerHTML='<h2 id="task-title">任务中心</h2><button data-close>关闭</button><div data-tasks></div>';
  document.body.append(dialog);dialog.showModal();
  $('[data-close]',dialog).onclick=()=>dialog.close();
  let timer;
  const catalog=api('research').then(({experiments})=>new Map(experiments.map(row=>[row.experiment_id,row])))
    .catch(()=>new Map());
  dialog.onclose=()=>{clearTimeout(timer);dialog.remove();};
  async function refresh(){
    const target=$('[data-tasks]',dialog);
    try {
      const [{jobs,actions},experiments]=await Promise.all([api('tasks'),catalog]);
      if(!dialog.open)return;
      const types={train:'模型训练',evaluate:'CPU 评测','evaluation-batch':'CPU 对照评测',scene:'场景试听',save:'实验归档',attachments:'保存附件'};
      const rows=[...jobs,...actions].filter(row=>row.status!=='discarded')
        .sort((a,b)=>compareExperiments(experiments.get(a.experiment_id)||{},experiments.get(b.experiment_id)||{})||
          naturalOrder(b.date||b.run_id,a.date||a.run_id));
      target.innerHTML=rows.map(row=>{
        const progress=row.progress;
        const href=row.kind==='train'&&row.run_id?uri('/training',{run:row.run_id}):row.experiment_id?uri('/experiments',{id:row.experiment_id,stage:row.source_run||''}):
          row.run_id?uri('/training',{run:row.run_id}):'';
        return `<article class="panel"><div class="row between"><strong>${esc(types[row.kind]||row.kind)}</strong>${badge(row.status)}</div>
          <small>${esc([experiments.has(row.experiment_id)?experimentLabel(experiments.get(row.experiment_id)):'',
            row.scope||[row.config?.model_name,row.config?.dataset].filter(Boolean).join(' · ')].filter(Boolean).join(' · '))}</small>
          ${progress?.percent!=null?`<progress aria-label="评测进度" max="100" value="${progress.percent}"></progress>`:''}
          ${progress?.target_step?`<p>${progress.step} / ${progress.target_step} 步</p>`:''}
          ${row.waiting_reason?note(row.waiting_reason):''}${row.failure?note(row.failure,true):''}${href?`<a data-nav href="${esc(href)}">查看详情</a>`:''}</article>`;
      }).join('')||note('暂无后台任务');
      target.querySelectorAll('a').forEach(link=>link.addEventListener('click',()=>dialog.close()));
    }catch(error){target.innerHTML=note(error.message,true);}
    if(dialog.open)timer=setTimeout(refresh,3000);
  }
  refresh();
}

function applyAppearance(){
  const theme=localStorage.getItem('zonepick.theme')||'system';
  document.documentElement.dataset.theme=theme==='system'?(matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light'):theme;
  document.documentElement.dataset.density=localStorage.getItem('zonepick.density')||'comfortable';
}
matchMedia('(prefers-color-scheme: dark)').addEventListener('change',applyAppearance);
applyAppearance();
bindAppearance();
async function navigate() {
  const current = ++generation;
  dispose?.();
  dispose = undefined;
  const path = location.pathname;
  navigation(path);
  const view = document.createElement('div');
  view.innerHTML = note('正在读取项目数据…');
  content.replaceChildren(view);
  document.title = `${pages[path]?.[1] || '科研工作台'} · ZonePick`;
  try {
    const callback = await (pages[path]?.[3] || dashboard)(view, new URLSearchParams(location.search));
    if (current === generation) dispose = callback;
    else callback?.();
  } catch (error) {
    if (current === generation) {
      view.innerHTML = note(error.message,true) + '<button id="page-retry">重试</button>';
      $('#page-retry',view).onclick = navigate;
    }
  }
}
document.addEventListener('click', event => {
  const link = event.target.closest('a[data-nav]');
  if (!link || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
  event.preventDefault();
  history.pushState({}, '', link.href);
  scrollTo(0,0);
  navigate();
});
window.addEventListener('popstate', navigate);
document.addEventListener('play', event => {
  if (event.target instanceof HTMLAudioElement) document.querySelectorAll('audio').forEach(audio=> {
    if (audio !== event.target) audio.pause();
  });
}, true);
topbar();
setInterval(topbar, 15000);
navigate();
