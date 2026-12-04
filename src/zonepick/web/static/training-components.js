import { $, esc, options } from './ui.js';

export function trainingComponents(host, schema, model) {
  const spatial = Object.entries(schema.spatial);
  const optimizerParameters=Object.entries(schema.optimizer_parameters);
  host.innerHTML = `<details><summary>模型结构、损失与优化器</summary>
    <div data-cnn><label>CNN 通道宽度 <input type="number" min="1" max="512" data-width value="16"></label></div>
    <div data-spatial class="grid train-fields">
      ${spatial.map(([key,[value,min,max]])=>`<label>${esc(key)} ${(Array.isArray(value)?value:[value]).map((item,index)=>
        `<input aria-label="${esc(key)} ${index+1}" data-structure="${esc(key)}" type="number" min="${min}" max="${max}" step="${key==='dropout'?'any':1}" value="${item}">`).join('')}</label>`).join('')}
      <small>STFT 512 FFT / 256 Hop · Hann · FL、FR、RL、RR</small>
    </div>
    <div class="toolbar"><label>优化器 <select data-optimizer>${options([['','模型默认'],...Object.entries(schema.optimizers)])}</select></label>
    <label>调度器 <select data-scheduler>${options(Object.entries(schema.schedulers))}</select></label>
    <label>梯度裁剪 <input type="number" min="0" step="any" value="5" data-gradient></label></div>
    <div class="toolbar">${optimizerParameters.map(([key,[value,min,max]])=>
      `<label>${esc(key)} <input data-optimizer-param="${key}" type="number" min="${min}" ${max==null?'':`max="${max}"`} step="any" placeholder="${value??'优化器默认'}"></label>`).join('')}</div>
    <label>损失配置 <select data-loss-mode>${options([['default','模型默认'],['custom','自定义组合']])}</select></label>
    <div data-loss-editor hidden><div data-terms></div><button type="button" data-add>添加损失项</button></div>
    <p data-expression></p></details>`;
  const el=selector=>$(selector,host);
  function rows() {
    return [...el('[data-terms]').querySelectorAll('.loss-term')].map(row=>({
      id:$('[data-loss-id]',row).value,region:$('[data-region]',row).value,weight:Number($('[data-weight]',row).value)
    }));
  }
  function update() {
    const custom=el('[data-loss-mode]').value==='custom';
    el('[data-loss-editor]').hidden=!custom;
    const isSpatial=model.value==='spatialnet_small';
    el('[data-cnn]').hidden=isSpatial;
    el('[data-spatial]').hidden=!isSpatial;
    const l1=host.closest('form').elements.namedItem('l1_weight');
    if(l1)l1.closest('label').hidden=custom||!isSpatial;
    el('[data-expression]').textContent=custom ? rows().map(term=>
      `${term.weight} × ${schema.losses[term.id].label} [${term.region}]`).join(' + ') :
      isSpatial ? `Negative SI-SDR + ${l1?.value||0.1} × L1 + 空区输出能量` : '时域 L1';
  }
  function append(term) {
    const row=document.createElement('div');
    row.className='row loss-term';
    row.innerHTML=`<label>损失项 <select data-loss-id>${options(Object.entries(schema.losses).map(([key,item])=>[key,item.label]),term.id)}</select></label>
      <label>区域 <select data-region></select></label><label>权重 <input data-weight type="number" step="any" min="0" value="${esc(term.weight)}"></label>
      <button type="button" data-remove>移除</button>`;
    const id=$('[data-loss-id]',row), region=$('[data-region]',row);
    const sync=selected=>{region.innerHTML=options(schema.losses[id.value].regions,selected);};
    sync(term.region);
    id.onchange=()=>sync('');
    $('[data-remove]',row).onclick=()=>{row.remove();update();host.dispatchEvent(new Event('change',{bubbles:true}));};
    el('[data-terms]').append(row);
  }
  const starter=()=>model.value==='spatialnet_small'
    ? [{id:'negative_si_sdr',region:'active',weight:1},
       {id:'l1',region:'all',weight:Number(host.closest('form').elements.namedItem('l1_weight').value||0.1)},
       {id:'empty_power',region:'empty',weight:1}]
    : [{id:'l1',region:'all',weight:1}];
  el('[data-add]').onclick=()=>{append({id:'l1',region:'all',weight:0});update();host.dispatchEvent(new Event('change',{bubbles:true}));};
  el('[data-loss-mode]').onchange=()=>{if(!rows().length)starter().forEach(append);};
  host.addEventListener('input',update);
  host.addEventListener('change',update);
  return {
    apply(config) {
      el('[data-width]').value=config.width??16;
      el('[data-optimizer]').value=config.optimizer||'';
      el('[data-scheduler]').value=config.scheduler||'exponential';
      el('[data-gradient]').value=config.gradient_clip??5;
      optimizerParameters.forEach(([key])=>{el(`[data-optimizer-param="${key}"]`).value=config.optimizer_parameters?.[key]??'';});
      for(const [key,[value]] of spatial) {
        const configured=config.spatial_parameters?.[key]??value;
        host.querySelectorAll(`[data-structure="${key}"]`).forEach((input,index)=>{
          input.value=Array.isArray(configured)?configured[index]:configured;
        });
      }
      el('[data-loss-mode]').value=config.loss?'custom':'default';
      el('[data-terms]').replaceChildren();
      (config.loss||[]).forEach(append);
      update();
    },
    update,
    payload() {
      const isSpatial=model.value==='spatialnet_small', parameters={};
      if(isSpatial)for(const [key,[defaultValue]] of spatial) {
        const values=[...host.querySelectorAll(`[data-structure="${key}"]`)].map(input=>Number(input.value));
        const configured=Array.isArray(defaultValue)?values:values[0];
        if(JSON.stringify(configured)!==JSON.stringify(defaultValue))parameters[key]=configured;
      }
      const optimizerOptions=Object.fromEntries(optimizerParameters.map(([key])=>[key,el(`[data-optimizer-param="${key}"]`).value])
        .filter(([,value])=>value!=='').map(([key,value])=>[key,Number(value)]));
      return {optimizer_parameters:Object.keys(optimizerOptions).length?optimizerOptions:null,width:isSpatial?16:Number(el('[data-width]').value),
        spatial_parameters:Object.keys(parameters).length?parameters:null,
        loss:el('[data-loss-mode]').value==='custom'?rows():null, optimizer:el('[data-optimizer]').value||null,
        scheduler:el('[data-scheduler]').value,gradient_clip:Number(el('[data-gradient]').value)};
    }
  };
}
