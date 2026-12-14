import {bindShell,indexProject,shortcuts} from './shell.js';
import {activeTask,openTaskCenter,taskRows} from './tasks.js';
import { $, api, esc, icon, note, preferredDataset } from './ui.js';
import { dashboard, datasets, experiments, system, training } from './pages.js';
import { models } from './models.js';
import { scene } from './scene.js';
import { presentation } from './presentation.js';
import { sceneLab } from './scene-lab.js';
import { bindPlayback } from './studio.js';

const pages = {
  '/':['home','项目总览','Dashboard',dashboard],
  '/scene':['wave','场景试听','Scene Explorer',scene],
  '/presentation':['chart','成果演示','Presentation',presentation],
  '/scene-lab':['target','场景实验室','Scene Lab',sceneLab],
  '/experiments':['flask','科研实验','Experiments',experiments],
  '/evaluations':['chart','科研评测','', (view,query)=>experiments(view,query,{evaluation:true})],
  '/training':['layers','模型训练','Training',training],
  '/models':['folder','模型库','',models],
  '/datasets':['db','数据集管理','Datasets',datasets],
  '/system':['cpu','运行环境','System',system],
};
let dispose;
let generation = 0;
let archive,data,systemStatus,taskPollRunning=false,projectRefreshAt=0;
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
      <div class="nav-group"><span class="nav-label">科研工作流</span>${['/experiments','/training','/models','/evaluations','/scene','/scene-lab'].map(link).join('')}</div>
      <div class="nav-group"><span class="nav-label">资源与环境</span>${['/datasets','/system'].map(link).join('')}</div>
      <div class="nav-group recent"><span class="nav-label">最近实验</span><div id="recent-links"></div></div>
    </nav>`;
  shortcuts();
}
async function topbar() {
  if(taskPollRunning||document.hidden||document.body.dataset.presenting)return;
  taskPollRunning=true;
  const controller=new AbortController();
  const timeout=setTimeout(()=>controller.abort(),8000);
  const request=(route,params)=>api(route,params,{signal:controller.signal});
  try {
    const refreshProject=Date.now()>=projectRefreshAt;
    const [tasks,nextSystem,nextData,nextArchive]=await Promise.allSettled([
      request('tasks',{compact:1}),...(refreshProject?[request('system',{view:'summary'}),request('datasets'),request('research')]:[])
    ]);
    if(refreshProject){
      systemStatus=nextSystem.value ?? systemStatus;
      data=nextData.value ?? data;
      archive=nextArchive.value ?? archive;
      if(nextData.value||nextArchive.value)indexProject(archive?.experiments,data?.versions);
      if(nextSystem.value&&nextData.value&&nextArchive.value)projectRefreshAt=Date.now()+60000;
    }
    const dataset=data?preferredDataset(data.versions):null;
    const rows=taskRows(tasks.value);
    const train=rows.find(row=>row.kind==='train' && row.status==='running');
    const progress=train?.progress;
    const recent=[...(archive?.experiments||[])].sort((a,b)=>(b.date||'').localeCompare(a.date||''))[0];
    $('#project-status').innerHTML=[
      ['db',dataset?.id||'暂无数据集'],
      ['flask',recent?.number||'暂无实验'],
      ['layers',progress?.target_step?`训练 ${progress.step}/${progress.target_step}`:train?'训练运行中':tasks.value?'训练空闲':'训练状态不可用'],
      ['cpu',`主机 GPU ${systemStatus?.gpu.length ?? '—'} 张`]
    ].map(([name,value])=>`<span class="chip">${icon(name)}${esc(value)}</span>`).join('');
    const count=rows.filter(activeTask).length;
    const badge=$('[data-active-task-count]');
    badge.hidden=!count;
    badge.textContent=count;
    const description=count?`任务中心，${count} 项项目任务运行中、排队或暂停`:'任务中心';
    $('#tasks-button').title=description;
    $('#tasks-button').setAttribute('aria-label',description);
  } finally {clearTimeout(timeout);taskPollRunning=false;}
}

bindShell(pages);
$('#tasks-button').onclick=openTaskCenter;
async function navigate() {
  const current = ++generation;
  dispose?.();
  dispose = undefined;
  const path = location.pathname;
  navigation(path);
  const view = document.createElement('div');
  view.innerHTML = '<div class="skeleton" role="status">正在读取项目数据…</div>';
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
  if(event.target.closest('[data-open-tasks]'))openTaskCenter();
  const link = event.target.closest('a[data-nav]');
  if (!link || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
  event.preventDefault();
  history.pushState({}, '', link.href);
  scrollTo(0,0);
  navigate();
});
window.addEventListener('popstate', navigate);
bindPlayback();
topbar();
setInterval(topbar,15000);
document.addEventListener('visibilitychange',topbar);
window.addEventListener('online',topbar);
navigate();
