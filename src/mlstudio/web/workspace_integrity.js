// Dataset identity, selection and capability information shared across the workspace.
let integrityInstance='';
const integrityRender=render;
render=function(){
 const instance=state?.dataset?.instance_key||'';
 if(instance!==integrityInstance){integrityInstance=instance;explorer.page=0;explorer.sort='';explorer.descending=false;explorer.column='';explorer.selected.clear();explorer.hidden.clear();view.search='';outlierUI.selected=null;}
 integrityRender();
};
const integrityData=renderData;
renderData=function(){const html=integrityData();if(!state?.dataset||view.dataTab!=='preview'||!explorer.selected.size)return html;const t=document.createElement('template');t.innerHTML=html;const toolbar=t.content.querySelector('#dataset-search')?.closest('.toolbar');if(toolbar)toolbar.insertAdjacentHTML('beforeend',`<button class="button small" data-integrity-selection ${state.busy?'disabled':''}>Preview keeping ${explorer.selected.size} selected rows</button><button class="text-link" data-integrity-clear>Clear selection</button>`);return t.innerHTML;};window.studioPages.data=renderData;
document.addEventListener('click',e=>{if(e.target.closest('[data-integrity-clear]')){explorer.selected.clear();render();}if(e.target.closest('[data-integrity-selection]')){const positions=Array.from(explorer.selected).sort((a,b)=>a-b).map(p=>p-1);openPrepareSection('issues');prepUI.previewSection='issues';cmd('preprocess_preview',{operation:'Select row positions',column:'',value:JSON.stringify(positions)});}});
// Settings contains only editable workspace preferences.
renderSettings=function(){const p=state.preferences||{};return title('Settings','Personalize your workspace.')+`
<div class="preferences-layout">
 <section class="preferences-section" aria-labelledby="settings-appearance">
  <header class="preferences-section-heading"><h2 id="settings-appearance">${icon('layers')}Appearance</h2></header>
  <fieldset class="studio-theme-picker"><legend>Theme</legend>${[['pastel','Light'],['dark','Dark'],['contrast','High contrast']].map(([value,label])=>
    `<label><input type="radio" class="studio-theme-radio" id="theme-choice-${value}" name="studio-theme" value="${value}" ${(p.theme||'pastel')===value?'checked':''}>
      <span class="studio-theme-card"><i class="theme-sample" data-sample="${value}" aria-hidden="true"></i><b>${label}</b></span></label>`).join('')}</fieldset>
  <div class="preference-row"><div class="preference-copy"><label for="pref-reduce-motion">Reduce motion</label><p>Use quieter transitions and animations.</p></div><label class="preferences-toggle"><input type="checkbox" id="pref-reduce-motion" ${p.reduce_motion?'checked':''}><span aria-hidden="true"></span></label></div>
 </section>
 <section class="preferences-section" aria-labelledby="settings-saving">
  <header class="preferences-section-heading"><h2 id="settings-saving">${icon('folder')}Saving & storage</h2></header>
  <div class="preference-row"><div class="preference-copy"><label for="pref-autosave">Autosave projects</label><p>Save every minute while the workspace is idle. Save a project once to choose its file.</p></div><label class="preferences-toggle"><input type="checkbox" id="pref-autosave" ${p.autosave===true?'checked':''}><span aria-hidden="true"></span></label></div>
  <div class="preference-row preference-storage"><div class="preference-copy"><h3>Storage folder</h3><p class="preferences-path" title="${esc(state.storage)}">${esc(state.storage)}</p>${p.next_storage?`<p class="preferences-restart">After restart: ${esc(p.next_storage)}</p>`:''}<p>Folder changes take effect after restarting. Existing files stay in their current folder.</p></div><div class="preference-control">${button('Change folder','folder','storage_location',false,state.busy)}</div></div>
 </section>
 <details class="preferences-advanced"><summary>Advanced preferences</summary><div class="preference-row"><div class="preference-copy"><label for="pref-budget">Evaluation row budget</label><p>Choose how many records an advanced comparison can use.</p></div><div class="preference-control"><input class="input" id="pref-budget" type="number" min="100" max="20000" step="100" value="${p.research_rows||10000}"></div></div></details>
</div>`;};window.studioPages.settings=renderSettings;
document.addEventListener('change',event=>{
 if(event.target.matches('.studio-theme-radio')) cmd('preferences',{theme:event.target.value});
});
