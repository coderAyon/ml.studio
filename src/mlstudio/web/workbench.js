// Context helps discover existing tools without adding duplicate destinations.
const workbenchRender=render;
render=function(){
 const mode=document.activeElement?.dataset.workspaceMode;
 workbenchRender();
 if(mode)document.querySelector(`[data-workspace-mode="${CSS.escape(mode)}"]`)?.focus({preventScroll:true});
 if(state.busy){
  document.querySelector('.busy-strip')?.insertAdjacentHTML('beforeend',button(state.cancelling?'Stopping…':'Cancel operation','close','cancel_job',false,state.cancelling));
 }
 if(state.recovery_available&&!state.dataset&&!state.busy){
  document.querySelector('#content')?.insertAdjacentHTML('afterbegin',button('Restore recovery copy','history','restore_recovery'));
 }
 const help={data:'Rows · columns · version history',preprocessing:'Review · fill · scale · verify',dataset_visuals:'Charts · outliers · correlations',workflow:'Connect steps · inspect real outputs',models:'Train · baseline · compare methods',results:'Saved models · predictions · exports',tools:'Validation · impact · reproducibility',business_drivers:'Period change · segment contributions'};
 document.querySelectorAll('#navigation [data-page]').forEach(el=>{const note=help[el.dataset.page];if(note)el.title=note;});
 if(view.page==='preprocessing'&&state.dataset){
  const host=document.querySelector('.prep-workspace');
  if(host&&!document.querySelector('.prep-quick-actions')){
   const box=document.createElement('section');box.className='prep-quick-actions';box.setAttribute('aria-label','Choose how to prepare your data');
   box.innerHTML=`<button class="prep-quick-action" data-workbench-tool="training" ${state.busy?'disabled':''}><span class="prep-quick-icon">${icon('brain')}</span><span><b>Prepare for model training</b><small>Choose how to fill gaps, encode categories, scale values and select inputs. These settings use training rows only.</small></span>${icon('arrow')}</button><button class="prep-quick-action" data-workbench-tool="manual" ${state.busy?'disabled':''}><span class="prep-quick-icon">${icon('filter')}</span><span><b>Make a manual data change</b><small>Rename, convert, filter, remove or fill data. Preview the result before applying it.</small></span>${icon('arrow')}</button>`;
   host.before(box);
  }
 }
 const tableVisible=view.page==='data'||(view.page==='dataset_visuals'&&visualsHub.tab==='table');
 if(state.dataset?.table_loading&&tableVisible){
  const notice=document.createElement('div');notice.className='query-progress';notice.setAttribute('role','status');notice.innerHTML='<span class="spinner"></span><div><strong>Updating your full-data view</strong><p>Search and sort are running in the background. The table appears when the exact result is ready.</p></div>';
  document.querySelector('#content')?.prepend(notice);
 }
 if(state.dataset?.table_cancelled&&tableVisible){
  const notice=document.createElement('div');notice.className='query-progress';notice.setAttribute('role','status');notice.innerHTML='<div><strong>Search stopped</strong><p>Your search settings are still here. Retry the same search or change a setting.</p></div>'+button('Retry search','search','table_retry');
  document.querySelector('.toolbar')?.insertAdjacentElement('afterend',notice);
 }
};
document.addEventListener('click',e=>{
 const tool=e.target.closest('[data-workbench-tool]');if(!tool||tool.disabled)return;
 const kind=tool.dataset.workbenchTool;
 if(kind==='training'){
  document.querySelectorAll('.prep-training details').forEach(d=>d.open=true);
  document.querySelector('.prep-training')?.scrollIntoView({block:'start',behavior:document.documentElement.dataset.motion==='reduced'?'auto':'smooth'});return;
 }
 if(kind==='manual'){const panel=document.querySelector('.prep-manual');if(panel){panel.open=true;panel.scrollIntoView({block:'start',behavior:document.documentElement.dataset.motion==='reduced'?'auto':'smooth'});document.querySelector('#prep-operation')?.focus({preventScroll:true});}}
});
