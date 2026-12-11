import {esc} from './ui.js';

export const zoneNames={FL:'主驾驶',FR:'副驾驶',RL:'后排左侧',RR:'后排右侧'};

export function zoneGrid(content, className='zone-overview') {
  return `<dl class="${className}" aria-label="车厢四区">${Object.entries(zoneNames).map(([id,label],index)=>
    `<div><dt>${id} ${esc(label)}</dt><dd>${content(id,index)}</dd></div>`).join('')}</dl>`;
}
