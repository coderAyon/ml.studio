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

 const tableVisible=!!content.querySelector('.easy-dataset-table');
 if(state.dataset?.table_loading&&tableVisible){
  const notice=document.createElement('div');notice.className='query-progress';notice.setAttribute('role','status');notice.innerHTML='<span class="spinner"></span><div><strong>Updating your full-data view</strong><p>Search and sort are running in the background. The table appears when the exact result is ready.</p></div>';
  document.querySelector('#content')?.prepend(notice);
 }
 if(state.dataset?.table_cancelled&&tableVisible){
  const notice=document.createElement('div');notice.className='query-progress';notice.setAttribute('role','status');notice.innerHTML='<div><strong>Search stopped</strong><p>Your search settings are still here. Retry the same search or change a setting.</p></div>'+button('Retry search','search','table_retry');
  document.querySelector('.toolbar')?.insertAdjacentElement('afterend',notice);
 }
};
