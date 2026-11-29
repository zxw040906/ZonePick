import { $, api, esc, icon, note, request } from './ui.js';
import { dashboard, datasets, experiments, system, training } from './pages.js';
import { scene } from './scene.js';

const pages = {
  '/':['home','项目总览','Dashboard',dashboard],
  '/scene':['wave','场景试听','Scene Explorer',scene],
  '/experiments':['flask','实验评测','Experiments',experiments],
  '/training':['layers','模型训练','Training',training],
  '/datasets':['db','数据集管理','Datasets',datasets],
  '/system':['cpu','运行环境','System',system],
};
let dispose;
let generation = 0;
const content = $('#content');
function navigation(path) {
  $('#sidebar').innerHTML = `<a class="brand" href="/" data-nav aria-label="ZonePick 首页">${icon('wave')}<span><b>ZonePick</b><small>车载区域拾音科研平台</small></span></a><nav>${Object.entries(pages).map(([href,[name,cn,en]])=>`<a data-nav href="${href}" aria-label="${cn}" title="${cn}" ${path===href?'class="active" aria-current="page"':''}>${icon(name)}<span><strong>${cn}</strong><small>${en}</small></span></a>`).join('')}</nav><footer>ZonePick · Web 2.0</footer>`;
}
async function topbar() {
  const results = await Promise.allSettled([api('system'),api('datasets'),request('/api/experiments')]);
  const [system, data, archive] = results.map(r=>r.value);
  const dataset = data?.versions.find(v=>v.id==='pilot_v1') || data?.versions.at(-1);
  const train = system?.training;
  $('#topbar').innerHTML = [
    ['folder',`Git ${system?.git || '不可读取'}`],
    ['db',`数据集 ${dataset?.id || '暂无'}`],
    ['flask',`最近实验 ${archive?.at(-1)?.experiment_id || '暂无'}`],
    ['layers',train?.status==='running' ? `训练 ${train.step}/${train.target_step}` : system ? 'ZonePick 训练未检测到活动任务' : '训练状态不可用'],
    ['cpu',`物理 GPU ${system?.gpu.length ?? '—'} 张`]
  ].map(([name,value])=>`<span class="chip">${icon(name)}${esc(value)}</span>`).join('');
}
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
