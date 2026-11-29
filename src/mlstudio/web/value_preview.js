// Always-visible numeric changes; simple controls keep the detailed evidence accessible.
function valueComparison(p,workflow=false){
 const cells=p.cells||[];
 return `<section class="value-comparison"><h3>Before → After</h3><div class="prep-settings-grid"><label>Active row (1–${p.total_rows})<input class="input value-row" type="number" min="1" max="${p.total_rows}" placeholder="Missing / outliers first" value="${p.selected_row||''}"></label><label>Numeric column<select class="value-column"><option value="">First 20 numeric columns</option>${p.numeric_columns.map(c=>`<option value="${esc(c)}" ${p.selected_column===c?'selected':''}>${esc(c)}</option>`).join('')}</select></label><button class="button" data-value-refresh="${workflow?'workflow':'preparation'}" ${state.busy?'disabled':''}>Show values</button></div><div class="table-scroll prep-evidence-table"><table><thead><tr><th>Active row</th><th>Column</th><th>Before</th><th>After</th><th>Original finding</th><th>Split</th></tr></thead><tbody>${cells.map(c=>`<tr class="${c.original_outlier?'value-outlier':''}"><td title="Index ${esc(c.index)}">${c.row}</td><td>${esc(c.column)}</td><td>${c.before===null?'Missing':esc(c.before)}</td><td class="prep-highlight"><strong>${c.after===null?'Missing':esc(c.after)}</strong></td><td>${c.original_outlier?'⚑ IQR outlier':'—'}</td><td>${esc(c.split)}</td></tr>`).join('')||'<tr><td colspan="6">No numeric inputs to compare. Categorical outputs remain available in Prepared output.</td></tr>'}</tbody></table></div><details><summary>How this preview is calculated</summary><p>${esc(p.label||p.scaling)}</p><p class="hint">${esc(p.note)}</p></details></section>`;
}
const valueFlowOutput=flowOutputMarkup;
flowOutputMarkup=function(id){
  const r=state.flow?.outputs[id], output=valueFlowOutput(id);
  if(r?.status!=='ready')return output;
  if(r.preview_error)return `<p class="wf-error">${esc(r.preview_error)}</p>${output}`;
  if(!r.comparison)return output;
  const comparison=valueComparison(r.comparison,true);
  if(flowGraph().nodes[id]?.type==='Impute missing'||r.kind==='prepared')
    return `${output}<details><summary>Compare individual values</summary>${comparison}</details>`;
  return `${comparison}<details><summary>Input table</summary>${output}</details>`;
};
document.addEventListener('click',e=>{
 const plan=e.target.closest('[data-value-plan]'),refresh=e.target.closest('[data-value-refresh]');if(!plan&&!refresh)return;if(state.busy)return;
 const section=refresh?.closest('.value-comparison'),raw=section?.querySelector('.value-row').value||'',column=section?.querySelector('.value-column').value||'';
 const params={};if(raw)params.preview_row=Number(raw);if(column)params.preview_column=column;
 if(refresh?.dataset.valueRefresh==='workflow')return flowChange(g=>{const p=g.nodes[flowUI.selected].params??={};delete p.preview_row;delete p.preview_column;Object.assign(p,params);});
 cmd('training_preview',{preparation:prepUI.draft,test_size:easy.testSize,...params});
 setTimeout(()=>document.querySelector('.prep-review')?.scrollIntoView({block:'start',behavior:'smooth'}),150);
});
document.addEventListener('change',event=>{
  if (!event.target.closest('.prep-training') || !state.preprocessing?.training_preview) return;
  state.preprocessing.training_preview = null;
  const review = document.querySelector('[data-prep-area="training"] .prep-review');
  if (review) {
    review.parentElement.classList.replace('prep-workspace-evidence','prep-workspace-list');
    review.remove();
  }
});
