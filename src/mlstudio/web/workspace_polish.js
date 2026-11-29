// One workspace, quiet evidence panels and progressively disclosed advanced tools.
const workspaceData=renderData,workspaceResults=renderResultsHub;
const homeIndex=minimalNavigation.findIndex(([id])=>id==='home');if(homeIndex>=0)minimalNavigation.splice(homeIndex,1);
minimalNavigation.find(([id])=>id==='data')[2]='Workspace';
const workspaceGroup=minimalGroup;minimalGroup=function(page){return page==='home'?'data':page==='workflow'?'workflow':workspaceGroup(page);};
studentPages.data=['Workspace','Your data and next steps in one place.'];
function workspaceCover(heading, actions, {label='', description='', dataset=null} = {}) {
 return `<section class="studio-cover${dataset?' has-dataset':''}">
   <div class="studio-cover-copy">
     ${label?`<span class="studio-cover-label">${icon('database')}${esc(label)}</span>`:''}
     <h2${dataset?` id="active-dataset-name" title="${esc(dataset.source)}"`:''}>${esc(heading)}</h2>
     ${description?`<p>${esc(description)}</p>`:''}
     <div class="actions">${actions}</div>
   </div>
   <div class="studio-cover-art" aria-hidden="true"><img src="workspace-folder.png" alt="" width="520" height="390" decoding="async"></div>
 </section>`;
}

function workspaceFieldKinds(fields) {
 const colors = {'Numeric':'numeric','Text / category':'category','Date / time':'date','Boolean':'boolean'};
 const counts = new Map();
 for (const field of fields) counts.set(field.kind, (counts.get(field.kind) || 0) + 1);
 const groups = [...counts].sort(([a],[b]) => a.localeCompare(b));
 let total = 0;
 const stops = groups.map(([kind,count]) => {
   const start = total;
   total += count;
   return `var(--field-${colors[kind] || 'other'}) ${100*start/fields.length}% ${100*total/fields.length}%`;
 });
 return `<article class="studio-fact-card"><header>${icon('layers')}<h3>Column types</h3></header>
   <div class="field-kinds"><div class="field-ring" aria-hidden="true"${stops.length?` style="background:conic-gradient(${stops.join(',')})"`:''}>
     <span><b>${num(fields.length)}</b>columns</span></div>
   <ul class="field-kind-list" aria-label="Columns by data type">${groups.map(([kind,count]) =>
     `<li><span class="field-swatch" style="background:var(--field-${colors[kind] || 'other'})" aria-hidden="true"></span><span>${esc(kind)}</span><b>${num(count)}</b></li>`).join('')}</ul></div>
   <button type="button" class="studio-inline-action" data-studio-data-tab="profile">Open column profile ${icon('arrow')}</button>
 </article>`;
}

function renderWorkspace(){
 const d=state.dataset;
 if (!d) return workspaceCover('Start with your data', button('Import dataset','upload','import',true,state.busy) +
   button('Open project','folder','open',false,state.busy), {description:'Open a CSV, TSV, Excel, ARFF or JSON file.'}) +
   `<nav class="studio-start-links" aria-label="Start without a dataset">
     ${[['workflow','flow','Build a workflow','Connect steps on a canvas.'],['code_lab','code','Open Code Lab','Write and run a Python notebook.']].map(([page,glyph,name,description]) =>
       `<button type="button" data-page="${page}"><span class="start-tool-icon">${icon(glyph)}</span><span><b>${name}</b><small>${description}</small></span>${icon('arrow')}</button>`).join('')}
   </nav>`;
 const facts=[['Rows (instances)',d.rows],['Columns (attributes)',d.columns],['Missing values',d.missing_cells],
   ['Repeated rows',d.duplicates],['Outlier rows',d.outlier_rows],['Dataset version',d.version]];
 const links=`<button type="button" class="button primary" data-page="dataset_visuals" data-visuals-tab="charts">${icon('chart')}Explore visuals</button>
   <button type="button" class="button" data-dataset-preview>${icon('table')}Open data table</button>`;
 return workspaceCover(d.name, links, {label:'Active dataset',dataset:d}) +
   `<section class="workspace-unified" aria-labelledby="active-dataset-name">
   <article class="studio-fact-card"><header>${icon('report')}<h3>Dataset details</h3></header>
     <dl class="workspace-dataset-facts" aria-label="Dataset details">${d.worksheet?`<div><dt>Worksheet</dt><dd>${esc(d.worksheet)}</dd></div>`:''}${facts.map(([label,value])=>`<div><dt>${label}</dt><dd>${num(value)}</dd></div>`).join('')}</dl>
   </article>${workspaceFieldKinds(d.fields)}
 </section>`;
}
function renderWorkspaceTable(withNavigation=true){
 if(!state.dataset)return title('Data table','Import a CSV to explore its rows.')+noData();
 const t=document.createElement('template');t.innerHTML=workspaceData();
 t.content.querySelector('.dataset-management')?.remove();
 const picker=t.content.querySelector('.easy-column-picker'),sizing=t.content.querySelector('.column-size-settings'),note=t.content.querySelector('.easy-table-note');
 if(picker){const options=document.createElement('details');options.className='workspace-table-options';options.id='workspace-table-options';options.innerHTML='<summary>Table options · columns, widths & wrapping</summary><div></div>';picker.before(options);const body=options.querySelector('div');picker.open=true;body.append(picker);if(sizing){sizing.open=true;body.append(sizing);}if(note)body.append(note);}
 const heading=t.content.querySelector('.page-title');
 const chips=t.content.querySelector('.dataset-chips');
 const summary=`<div class="visual-table-header"><div><b>${esc(state.dataset.name)}</b><span>${num(state.dataset.rows)} rows · ${state.dataset.columns} columns · version ${state.dataset.version}</span></div></div>`;
 heading?.remove();chips?.remove();
 if(!withNavigation){
   t.content.querySelector('.tabs')?.remove();
   if(view.dataTab!=='preview') t.content.querySelector('.outlier-overview')?.remove();
 }
 return (withNavigation?summary:'')+t.innerHTML;
}
renderHome=renderWorkspace;renderData=renderWorkspace;window.studioPages.home=renderWorkspace;window.studioPages.data=renderWorkspace;

function effectTable(p){const rows=p?.effects||[];return `<div class="table-scroll effect-table"><table><thead><tr><th>Input</th><th>Missing</th><th>Range</th><th>Changed</th></tr></thead><tbody>${rows.map(r=>`<tr><td>${esc(r.column)}</td><td>${r.before_missing} → ${r.after_missing}</td><td>${insightNumber(r.before_min)}…${insightNumber(r.before_max)}<br>→ ${insightNumber(r.after_min)}…${insightNumber(r.after_max)}</td><td>${num(r.changed)}</td></tr>`).join('')||'<tr><td colspan="4">No numeric inputs. Categorical encoding is included in the prepared input count.</td></tr>'}</tbody></table></div><p class="hint">${p.output_columns} prepared inputs · ${p.training_rows} training / ${p.test_rows} holdout records. Numeric effects cover all active rows, transformed using training-fitted statistics.</p>`;}
const effectsComparison=valueComparison;
valueComparison=function(p,workflow=false){return effectsComparison(p,workflow)+(p.effects?`<details class="prep-column-effects"><summary>Column effects · missing values, ranges & changed cells</summary>${effectTable(p)}</details>`:'');};
const prepAlternatives={robust:{scaling:'robust'},minmax:{scaling:'minmax'},standard:{scaling:'standard'},mean:{imputation:'mean'},median:{imputation:'median'},cap:{outliers:'cap_iqr'}};
const advancedTrainingPrep=renderTrainingPrep;
renderTrainingPrep=function(){const comparison=state.preprocessing?.comparison,current=comparison&&JSON.stringify(comparison.baseline_plan)===JSON.stringify(prepUI.draft);return advancedTrainingPrep()+`<details class="panel prep-plan-compare" id="prep-plan-compare"><summary>Compare preparation alternatives</summary><div class="panel-body"><p>Inspect the effects of one alternative on the same training/holdout split. The dataset and saved plan stay unchanged.</p><div class="actions"><select id="prep-alternative"><option value="robust">Try robust scaling</option><option value="minmax">Try Min–Max scaling</option><option value="standard">Try standard scaling</option><option value="mean">Try mean filling</option><option value="median">Try median filling</option><option value="cap">Try training-only IQR capping</option></select><button class="button" data-prep-compare ${state.busy?'disabled':''}>Compare effects</button></div>${current?`<div class="prep-side-by-side"><section><h3>Current choices</h3>${effectTable(comparison.baseline)}</section><section><h3>Alternative</h3>${effectTable(comparison.candidate)}<button class="button primary" data-prep-use-alternative>Use this preparation plan</button></section></div><p class="hint">Data effects do not establish better prediction. Compare model performance with the same validation design before choosing.</p>`:comparison?'<p class="hint">Choices changed. Compare again to refresh the evidence.</p>':''}</div></details>`;};
function renderSavedModelRuns(){const runs=(state.experiments||[]).filter(item=>item.result?.metadata?.algorithm&&item.result?.metrics);if(!runs.length)return '';const chronological=runs.slice().reverse(),regression=chronological[0]?.result?.metrics?.RMSE!==undefined;return `<section class="panel saved-model-runs"><div class="panel-head"><div><h2>Saved model runs</h2><p>${runs.length} individual algorithm results · newest run stays at the bottom of the timeline.</p></div><div class="actions"><span class="tag green">Stored locally</span>${pageButton('Full history','history','history')}</div></div><ol class="saved-model-run-list">${chronological.map((entry,index)=>{const result=entry.result,metrics=result.metrics||{},metadata=result.metadata||{},isRegression=metrics.RMSE!==undefined,keys=(isRegression?['RMSE','MAE','R2']:['Accuracy','F1 (weighted)','Precision (weighted)','Recall (weighted)']).filter(key=>Object.prototype.hasOwnProperty.call(metrics,key)).slice(0,3);return `<li class="saved-model-run-item"><details class="saved-model-run"><summary><span class="saved-model-run-number">${String(index+1).padStart(2,'0')}</span><span class="saved-model-run-identity"><b>${esc(metadata.algorithm||entry.algorithm)}</b><small>${esc(entry.created)} UTC · ${esc(metadata.target||'No target')} · ${esc(metadata.protocol||'Holdout evaluation')}</small></span><span class="saved-model-run-metrics">${keys.map(key=>`<span><small>${esc(key==='R2'?'R²':key)}</small><b>${modelMetricText(metrics[key],isRegression)}</b></span>`).join('')}</span><span class="tag purple">Open result</span></summary>${resultView(result)}</details><button class="text-link history-delete saved-model-delete" type="button" data-delete-experiment="${entry.id}" data-delete-label="${esc(metadata.algorithm||entry.algorithm)}" aria-label="Delete ${esc(metadata.algorithm||entry.algorithm)} from history">Delete run</button></li>`;}).join('')}</ol><div class="saved-model-run-footer"><span>Each run keeps its own metrics, per-class report and confusion matrix.</span><span>Results survive later training runs and app restarts.</span></div></section>`;}
function renderQuietResults(){const b=state.result_brief,t=document.createElement('template');t.innerHTML=workspaceResults();t.content.querySelector('.page-title')?.remove();const runs=renderSavedModelRuns();if(runs)t.content.querySelector('.minimal-results-grid>section.panel:first-child')?.remove();if(!b)return title('Results','Your trained models, experiments and exports.')+runs+t.innerHTML;const percent=b.metric==='Accuracy',format=v=>v===null?'—':percent?(100*v).toFixed(1)+'%':Number(v).toFixed(3),direction=b.improvement===null?'A baseline comparison is unavailable.':b.improvement>0?'Better than the simple baseline on this holdout.':b.improvement<0?'The simple baseline performed better on this holdout.':'Matches the simple baseline on this holdout.';
 return `<header class="workspace-header"><div><span class="hq-label">RESULTS</span><h1>${esc(b.algorithm)}</h1><p>Predicting ${esc(b.target)} · ${esc(b.protocol)}</p></div><div class="actions">${button('Export result brief','download','result_brief_export',false,state.busy)}${pageButton('Make predictions','play','predictions',true)}</div></header><section class="result-lead"><div><span>${esc(b.metric)} · ${percent?'higher':'lower'} is better</span><strong>${format(b.score)}</strong></div><div><span>${esc(b.baseline_name||'Simple baseline')}</span><strong>${format(b.baseline)}</strong></div><p>${direction}<small>${num(b.training_rows)} training · ${num(b.test_rows)} held-out records · ${b.input_count} input columns</small></p></section><details class="result-checks"><summary>How to explain this result</summary><p>${esc(b.interpretation)}</p><ul>${b.warnings.map(w=>`<li>${esc(w)}</li>`).join('')}</ul></details>${renderHoldoutEvidence()}${runs}<details class="results-more" id="results-more"><summary>Models, experiment history & other exports</summary>${t.innerHTML}</details>`;
}
renderResultsHub=renderQuietResults;window.studioPages.results=renderQuietResults;
document.addEventListener('click',e=>{if(e.target.closest('[data-prep-compare]')){const choice=document.getElementById('prep-alternative').value;cmd('training_compare_preview',{preparation:prepUI.draft,test_size:easy.testSize,candidate:{...structuredClone(prepUI.draft),...prepAlternatives[choice]}});}if(e.target.closest('[data-prep-use-alternative]')){const c=state.preprocessing?.comparison;if(c&&JSON.stringify(c.baseline_plan)===JSON.stringify(prepUI.draft))cmd('training_preparation',c.candidate_plan);}});
document.addEventListener('click',e=>{const button=e.target.closest('[data-delete-experiment]');if(!button)return;e.preventDefault();e.stopPropagation();const id=Number(button.dataset.deleteExperiment);const algorithm=button.dataset.deleteLabel||'this experiment';if(!Number.isSafeInteger(id)||id<1)return toast('This saved run could not be identified. Refresh the page and try again.','error');if(!window.confirm(`Delete “${algorithm}” from saved experiment history? This cannot be undone. The active dataset and session model will stay unchanged.`))return;cmd('delete_experiment',{id});});
const quietRender=render;render=function(){quietRender();document.body.classList.add('quiet-studio');document.querySelector('.breadcrumb')?.classList.toggle('is-root',view.page==='home');document.querySelectorAll('.workspace-table-options details').forEach(d=>d.open=true);};
