// Optional deeper tools keep the main workflow small.
const associationUI={source:'',algorithm:'apriori',columns:[],support:.1,confidence:.6,length:3,numeric:false};
function associationSync(){const d=state.dataset,key=d?d.instance_key+'|'+d.version:'';if(associationUI.source!==key){associationUI.source=key;associationUI.columns=(d?.fields||[]).filter(f=>f.kind!=='Numeric'&&f.unique<=50).slice(0,5).map(f=>f.name);}}
function renderAssociation(){associationSync();if(!state.dataset)return noData();const r=state.association?.result;return title('Association rules','Find values that often occur together. Each row is one record.',pageButton('More tools','layers','advanced'))+`<div class="analysis-layout"><section class="panel"><div class="panel-head"><h2>What should we look for?</h2></div><div class="panel-body"><p>Select 2–20 category columns. Numeric values need your explicit choice below.</p><div class="analysis-column-list">${state.dataset.fields.map(f=>`<label><input type="checkbox" data-association-column="${esc(f.name)}" ${associationUI.columns.includes(f.name)?'checked':''}>${esc(f.name)} <small>${num(f.unique)} values</small></label>`).join('')}</div><label class="wf-field">Minimum support · share of all rows<input class="input" id="association-support" type="number" min=".01" max="1" step=".01" value="${associationUI.support}"></label><label class="wf-field">Minimum confidence · share when the left side occurs<input class="input" id="association-confidence" type="number" min=".01" max="1" step=".01" value="${associationUI.confidence}"></label><label class="wf-field">Maximum items in a pattern<select id="association-length">${[2,3,4].map(n=>`<option ${associationUI.length===n?'selected':''}>${n}</option>`).join('')}</select></label><label><input id="association-numeric" type="checkbox" ${associationUI.numeric?'checked':''}> Treat exact numeric values as category labels</label><p class="hint">No automatic numeric binning. Missing cells add no item. A rule describes association; it does not prove cause.</p><label class="wf-field">Mining method<select id="association-algorithm">${[['apriori','Apriori'],['fp_growth','FP-Growth']].map(([k,n])=>`<option value="${k}" ${associationUI.algorithm===k?'selected':''}>${n}</option>`).join('')}</select></label><button class="button primary" id="association-run" ${state.busy?'disabled':''}>Find rules</button></div></section><section class="panel"><div class="panel-head"><h2>${r?`${r.shown_rules} rules · ${num(r.rows)} rows`:'Patterns will appear here'}</h2>${r?button('Export rules','download','association_export',false,state.busy):''}</div><div class="panel-body">${r?`<p>Support: both sides together. Confidence: how often the right side follows the left. Lift above 1: more co-occurrence than independence suggests.</p><div class="table-scroll">${table({...r.table,columns:r.table.columns.slice(0,6),data:r.table.data.map(row=>row.slice(0,6).map((v,i)=>i===3||i===4?(v*100).toFixed(1)+'%':i===5?Number(v).toFixed(3):v))},[],100)}</div><p class="hint">${esc(r.note)} ${r.truncated?`Showing ${r.shown_rules} of ${r.total_rules} rules, ordered by lift.`:''}</p>`:empty('layers','Find patterns across records','Choose category columns and press Find rules. This leaves your dataset unchanged.','',true)}</div></section></div>`;}
function renderModelDiagnostics(){const r=state.model_diagnostics;if(!state.model)return title('Model diagnostics','Review predictions on the recorded holdout.')+empty('brain','Train or open a model first','Your current trained model supplies the held-out predictions.',pageButton('Train a model','brain','models',true));return title('Model diagnostics','Inspect the records your model did not learn from.')+`<section class="panel"><div class="panel-body analysis-controls"><div><h2>${esc(state.model.metadata.algorithm)}</h2><p>Outcome: ${esc(state.model.metadata.target)}</p></div>${r?.classes.length?`<label>Class to inspect<select id="diagnostics-class">${options(r.classes,r.positive_class)}</select></label>`:''}<button class="button primary" id="diagnostics-build" ${state.busy?'disabled':''}>${r?'Refresh diagnostics':'Build diagnostics'}</button></div></section>${r?`<p class="analysis-protocol">${num(r.training_rows)} training · ${num(r.holdout_rows)} recorded holdout rows. ${esc(r.caution)}</p><div class="analysis-metrics">${Object.entries(r.metrics).map(([k,v])=>`<div><span>${esc(k)}</span><strong>${v===null?'—':typeof v==='number'?v.toLocaleString(undefined,{maximumFractionDigits:3}):esc(v)}</strong></div>`).join('')}</div><div class="diagnostic-charts">${r.charts.map(c=>`<section class="panel"><div class="panel-head"><h2>${esc(c.title)}</h2></div><img src="${c.image}" alt="${esc(c.title)}"><div class="panel-body"><p>${esc(c.help)}</p><button class="button small" data-diagnostics-image="${esc(c.id)}">Save SVG</button></div></section>`).join('')}</div>${r.notes.map(n=>`<p class="warning">${esc(n)}</p>`).join('')}<section class="panel"><div class="panel-head"><h2>Test records & evidence</h2></div><div class="panel-body">${Object.entries(r.tables).map(([key,t])=>`<details class="help-details" ${key==='per_class'?'open':''}><summary>${esc(key.replaceAll('_',' '))} · ${num(t.data.length)} rows</summary><div class="help-body"><button class="button small" data-diagnostics-table="${key}">Export full CSV</button><div class="table-scroll">${table(t,[],100)}</div></div></details>`).join('')}</div></section>`:empty('chart','See how your model performs','Build diagnostics using its recorded held-out predictions. No model is trained here.','',true)}`;}
window.studioPages.association=renderAssociation;window.studioPages.model_diagnostics=renderModelDiagnostics;
studentPages.association=['Association rules','Find values that occur together.'];studentPages.model_diagnostics=['Model diagnostics','Read the evidence behind your scores.'];
const comparisonMinimalGroup=minimalGroup;minimalGroup=function(page){return ['association','model_diagnostics'].includes(page)?'advanced':comparisonMinimalGroup(page);};
const comparisonAdvancedHub=renderAdvancedHub;renderAdvancedHub=function(){const t=document.createElement('template');t.innerHTML=comparisonAdvancedHub();t.content.querySelector('.tool-list')?.insertAdjacentHTML('beforeend',minimalHubCard('model_diagnostics','chart','Model diagnostics','ROC, precision–recall, calibration and prediction errors.')+minimalHubCard('association','layers','Association rules','Find category values that often occur together.'));return t.innerHTML;};window.studioPages.advanced=renderAdvancedHub;

const comparisonReports=renderReports;renderReports=function(){return comparisonReports()+`<section class="panel"><div class="panel-head"><div><h2>Weka exchange</h2><p>Save the active table as dense ARFF for Weka.</p></div>${button('Export ARFF','download','export_arff',false,!state.dataset||state.busy)}</div></section>`;};
document.addEventListener('change',e=>{if(e.target.hasAttribute('data-association-column'))associationUI.columns=Array.from(document.querySelectorAll('[data-association-column]:checked')).map(n=>n.dataset.associationColumn);if(e.target.id==='association-algorithm')associationUI.algorithm=e.target.value;if(e.target.id==='association-support')associationUI.support=Number(e.target.value);if(e.target.id==='association-confidence')associationUI.confidence=Number(e.target.value);if(e.target.id==='association-length')associationUI.length=Number(e.target.value);if(e.target.id==='association-numeric')associationUI.numeric=e.target.checked;});
document.addEventListener('click',e=>{if(state.busy)return;if(e.target.closest('#association-run'))cmd('association_run',{algorithm:associationUI.algorithm,columns:associationUI.columns,min_support:associationUI.support,min_confidence:associationUI.confidence,max_length:associationUI.length,max_rules:100,numeric_as_categories:associationUI.numeric});if(e.target.closest('#diagnostics-build'))cmd('model_diagnostics_build',{positive_class:document.querySelector('#diagnostics-class')?.value});const t=e.target.closest('[data-diagnostics-table]');if(t)cmd('model_diagnostics_export',{table:t.dataset.diagnosticsTable});const img=e.target.closest('[data-diagnostics-image]');if(img)cmd('model_diagnostics_image',{id:img.dataset.diagnosticsImage});});

// Keep every registered estimator available, then put the common choices directly in Model Lab.
minimalAlgorithms=function(task){const regression=new Set(state.regression_algorithms||[]);return (state.algorithms||[]).filter(name=>regression.has(name)===(task==='regression'));};

function modelMetricOrder(metrics,regression){const order=regression?['RMSE','MAE','MSE','R2','Adjusted R2','MAPE','Explained variance']:['Accuracy','Precision (weighted)','Recall (weighted)','F1 (weighted)','Balanced accuracy','Macro F1','ROC-AUC','ROC-AUC (weighted OVR)','Average precision','Log loss','MCC',"Cohen's kappa"];const available=order.filter(key=>Object.prototype.hasOwnProperty.call(metrics||{},key)&&((typeof metrics[key]==='number'&&Number.isFinite(metrics[key]))||metrics[key]===null)).map(key=>[key,metrics[key]]);const numeric=Object.entries(metrics||{}).filter(([key,value])=>!order.includes(key)&&typeof value==='number'&&Number.isFinite(value));return [...available,...numeric];}
function modelMetricText(value,regression,key){return typeof value!=='number'||!Number.isFinite(value)?'N/A':(regression && key!=='MAPE')||['Log loss','MCC',"Cohen's kappa"].includes(key)?Number(value).toLocaleString(undefined,{maximumFractionDigits:4}):`${(value*100).toFixed(1)}%`;}
function resultView(model){const metrics=model?.metrics||{},metadata=model?.metadata||{},regression=metrics.RMSE!==undefined,entries=modelMetricOrder(metrics,regression),matrix=metrics['Confusion matrix'],labels=metrics['Class labels']||[],report=metrics['Per-class report']||{},classRows=Object.entries(report).filter(([name,value])=>!['accuracy','macro avg','weighted avg'].includes(name)&&value&&typeof value==='object'&&('precision'in value||'recall'in value||'f1-score'in value));return `<div class="panel-body model-result-detail"><div class="result-summary"><div><h3>${esc(metadata.algorithm||'Model result')}</h3><p>${esc(metadata.protocol||'Holdout evaluation')} · ${num(metadata.test_rows)} test rows</p></div><span class="tag green">Completed</span></div><div class="metric-grid model-all-metrics">${entries.map(([key,value])=>`<div class="metric"><small>${esc(key)}</small><b>${modelMetricText(value,regression,key)}</b><small>${value===null?'Not available for this holdout':regression?'Holdout estimate · outcome units where applicable':'Holdout estimate · score'}</small></div>`).join('')}</div>${metrics['ROC-AUC note']?`<div class="warning">${esc(metrics['ROC-AUC note'])}</div>`:''}${classRows.length?`<details class="help-details model-report-disclosure"><summary>Per-class scores · ${classRows.length} classes</summary><div class="model-report-block"><div class="table-scroll"><table class="model-class-table"><thead><tr><th>CLASS</th><th>PRECISION</th><th>RECALL</th><th>F1</th><th>SUPPORT</th></tr></thead><tbody>${classRows.map(([name,row])=>`<tr><th scope="row">${esc(name)}</th><td>${modelMetricText(row.precision,false)}</td><td>${modelMetricText(row.recall,false)}</td><td>${modelMetricText(row['f1-score'],false)}</td><td>${num(row.support)}</td></tr>`).join('')}</tbody></table></div></div></details>`:''}${Array.isArray(matrix)&&matrix.length?`<details class="help-details model-report-disclosure"><summary>Confusion matrix · ${matrix.length} classes</summary><div class="model-report-block"><p class="hint">Rows are actual classes; columns are predicted classes.</p><div class="table-scroll"><table class="model-confusion-table"><thead><tr><th>ACTUAL ↓ / PREDICTED →</th>${matrix.map((_,i)=>`<th>${esc(labels[i]??String(i))}</th>`).join('')}</tr></thead><tbody>${matrix.map((row,i)=>`<tr><th scope="row">${esc(labels[i]??String(i))}</th>${row.map(value=>`<td>${num(value)}</td>`).join('')}</tr>`).join('')}</tbody></table></div></div></details>`:''}<div class="dataset-chips"><span class="tag">${Number(metadata.seconds||0).toFixed(2)}s training</span><span class="tag">Seed ${esc(metadata.seed??'—')}</span>${preprocessingBadge(metadata)}</div>${renderFittedPreparation(metadata)}${(metadata.warnings||[]).map(w=>`<div class="warning">${esc(w)}</div>`).join('')}</div>`;}
function comparisonView(){const results=state.comparison||[];if(!results.length)return '';const regression=results[0]?.result?.metrics?.RMSE!==undefined,candidates=regression?['MAE','MSE','RMSE','R2']:['Accuracy','Precision (weighted)','Recall (weighted)','F1 (weighted)','Balanced accuracy','Macro F1','ROC-AUC','ROC-AUC (weighted OVR)'],columns=candidates.filter(key=>results.some(row=>typeof row.result?.metrics?.[key]==='number'));return `<div class="panel-body model-comparison-results">${comparisonReason()}<div class="result-summary"><div><h3>${results.length} algorithms · same evaluation split</h3><p>Models use the same holdout rows. ${results.some(row=>hasExploratoryCleaning(row.result.metadata))?'Full-dataset cleaning preceded this exploratory comparison.':'Learned preparation is fitted inside the training split.'}</p></div><span class="tag green">Comparison complete</span></div><div class="table-scroll"><table class="model-comparison-table"><thead><tr><th>ALGORITHM</th>${columns.map(key=>`<th>${esc(key==='R2'?'R²':key)}</th>`).join('')}<th>TRAINING</th></tr></thead><tbody>${results.map(row=>`<tr><th scope="row">${esc(row.algorithm)}</th>${columns.map(key=>`<td>${modelMetricText(row.result?.metrics?.[key],regression,key)}</td>`).join('')}<td>${Number(row.result?.metadata?.seconds||0).toFixed(2)}s</td></tr>`).join('')}</tbody></table></div><div class="comparison-model-stack"><h3>Each model’s result</h3><p class="hint">Scores are shown model by model. Open a report for class-level scores, confusion matrix and run details.</p>${results.map((row,index)=>{const metrics=row.result?.metrics||{},scores=modelMetricOrder(metrics,regression);return `<article class="comparison-model-card"><header><div><small>MODEL ${String(index+1).padStart(2,'0')}</small><h4>${esc(row.algorithm)}</h4></div><span class="tag">${Number(row.result?.metadata?.seconds||0).toFixed(2)}s</span></header><div class="comparison-model-scores">${scores.map(([key,value])=>`<div><span>${esc(key==='R2'?'R²':key)}</span><b>${modelMetricText(value,regression,key)}</b></div>`).join('')}</div><details class="help-details"><summary>Full evaluation report</summary>${resultView(row.result)}</details></article>`;}).join('')}</div><div class="warning">Use this comparison to shortlist methods. Repeatedly choosing from the same holdout can bias its score; confirm the final choice with a separate validation plan.</div>${pageButton('Inspect individual experiments','history','history')}</div>`;}

function savedValidationDesign() {
  const config = state.research.config;
  const column = {group:config.group, time:config.time_column}[config.protocol] || '';
  const label = {random:'Random holdout', group:'Grouped holdout', time:'Chronological holdout'}[config.protocol];
  return {protocol:config.protocol, column, label, excluded:config.excluded};
}

const labInputs = {dataset: null, selected: null};

function modelInputSelection() {
  const {fields, instance_key: dataset} = state.dataset;
  if (labInputs.dataset !== dataset) {
    labInputs.dataset = dataset;
    labInputs.selected = null;
  }
  const target = minimalModel.target;
  const design = savedValidationDesign();
  const {min_rows,max_rows,max_inputs} = state.training_limits;
  const excluded = new Set([...(state.preprocessing?.preparation?.excluded || []), ...design.excluded]);
  const missingExclusion = [...excluded].some(name => !fields.some(field => field.name === name));
  const locked = new Map();
  for (const field of fields) {
    if (field.name === target) locked.set(field.name, 'Prediction target');
    else if (field.name === design.column) locked.set(field.name, 'Validation split column');
    else if (excluded.has(field.name)) locked.set(field.name, 'Excluded in saved settings');
  }
  const eligible = fields.filter(field => !locked.has(field.name));
  const kept = eligible.filter(field => labInputs.selected === null || labInputs.selected.has(field.name));
  const omittedCount = fields.length - kept.length - Number(fields.some(field => field.name === target));
  let problem = '';
  if (state.dataset.rows > max_rows) {
    problem = `Training supports up to ${num(max_rows)} rows. This dataset has ${num(state.dataset.rows)}.`;
  } else if (state.dataset.rows < min_rows) {
    problem = `Training needs at least ${num(min_rows)} rows.`;
  } else if (design.protocol !== 'random' && (!design.column || design.column === target || !fields.some(field=>field.name===design.column))) {
    problem = 'In Validation design, select an available split column different from the outcome.';
  } else if (missingExclusion) problem = 'An excluded input is unavailable. Update the exclusions in Validation design or Preprocessing.';
  else if (target && excluded.has(target)) problem = 'The selected outcome is also excluded in the saved plan. Update the feature selection.';
  else if (target && !kept.length) problem = 'Choose at least one model input.';
  else if (target && kept.length > max_inputs) problem = `Choose up to ${num(max_inputs)} model inputs for this training run.`;
  return {kept, locked, omittedCount, problem};
}

function modelInputSummary() {
  const {kept, omittedCount, problem} = modelInputSelection();
  const summary = minimalModel.target ? `${num(kept.length)} selected · ${num(omittedCount)} excluded`
    : 'Choose the column to predict first.';
  return `<section class="training-input-summary" aria-label="Model inputs">
    <div><span><b>Model inputs</b><small>${summary}</small></span>
      <button type="button" class="button small" data-edit-model-inputs aria-haspopup="dialog"
        ${state.busy || !minimalModel.target ? 'disabled' : ''}>${icon('filter')}Select input columns</button></div>
    ${problem ? `<p class="warning" data-model-input-problem>${esc(problem)}</p>` : ''}
  </section>`;
}

document.addEventListener('click', event => {
  const trigger = event.target.closest('[data-edit-model-inputs]:not(:disabled)');
  if (!trigger) return;
  const {kept, locked} = modelInputSelection();
  const selected = new Set(kept.map(field => field.name));
  const limit = state.training_limits.max_inputs;
  const picker = document.createElement('dialog');
  picker.className = 'model-input-picker';
  picker.setAttribute('aria-labelledby', 'model-input-picker-heading');
  picker.innerHTML = `<form method="dialog">
    <header><h2 id="model-input-picker-heading">Select input columns</h2>
      <p>Choose the columns this training setup can use.</p></header>
    <div class="model-input-search">
      <input class="input" type="search" autofocus aria-label="Search input columns" placeholder="Search columns">
      <div class="actions"><button class="button small" type="button" data-pick-all>Select all</button>
        <button class="button small" type="button" data-pick-none>Clear selection</button></div>
    </div>
    <div class="model-input-list">${state.dataset.fields.map(field => `
      <label><input type="checkbox" value="${esc(field.name)}" ${locked.has(field.name) ? 'disabled' : ''}
        ${selected.has(field.name) ? 'checked' : ''}><span><strong>${esc(field.name)}</strong>
        <small>${esc(locked.get(field.name) || field.kind)}</small></span></label>`).join('')}
      <p class="hint" data-input-empty hidden>No matching columns.</p></div>
    <footer><span role="status"></span><div class="actions">
      <button class="button" type="button" data-pick-cancel>Cancel</button>
      <button class="button primary" type="submit">Use selected columns</button></div></footer>
  </form>`;
  content.append(picker);
  const inputs = [...picker.querySelectorAll('input[type=checkbox]')];
  const eligible = inputs.filter(input => !input.disabled);
  const search = picker.querySelector('input[type=search]');
  const apply = picker.querySelector('[type=submit]');
  const refresh = () => {
    const count = eligible.filter(input => input.checked).length;
    apply.disabled = count < 1 || count > limit;
    picker.querySelector('[role=status]').textContent = count > limit
      ? `${num(count)} selected. Choose up to ${num(limit)}.`
      : `${num(count)} of ${num(eligible.length)} available columns selected`;
  };
  search.addEventListener('input', () => {
    const query = search.value.trim().toLowerCase();
    for (const input of inputs) input.parentElement.hidden = !input.value.toLowerCase().includes(query);
    picker.querySelector('[data-input-empty]').hidden = inputs.some(input => !input.parentElement.hidden);
  });
  picker.addEventListener('change', refresh);
  for (const [selector, checked] of [['[data-pick-all]',true], ['[data-pick-none]',false]]) {
    picker.querySelector(selector).addEventListener('click', () => {
      eligible.forEach(input => { input.checked = checked; });
      refresh();
    });
  }
  picker.querySelector('[data-pick-cancel]').addEventListener('click', () => picker.close());
  picker.addEventListener('close', () => picker.remove());
  picker.querySelector('form').addEventListener('submit', event => {
    event.preventDefault();
    if (apply.disabled) return;
    labInputs.selected = new Set(eligible.filter(input => input.checked).map(input => input.value));
    picker.close();
    render();
    content.querySelector('[data-edit-model-inputs]')?.focus({preventScroll:true});
  });
  refresh();
  picker.showModal();
});

const modelLabBaseRender=renderModels;
renderModels=function(){const regression=new Set(state.regression_algorithms||[]);for(const name of regression)minimalRegression.add(name);const template=document.createElement('template');template.innerHTML=modelLabBaseRender();if(!state.dataset||minimalModel.task==='clustering')return template.innerHTML;
 const algorithmField=template.content.querySelector('#minimal-algorithm')?.closest('.form-field'),targetField=template.content.querySelector('#minimal-target')?.closest('.form-field'),advanced=template.content.querySelector('#minimal-advanced'),primary=template.content.querySelector('.minimal-primary-action');
 if(algorithmField){algorithmField.classList.add('model-algorithm-field');const label=algorithmField.querySelector('label');if(label)label.textContent='Algorithm to train';const select=algorithmField.querySelector('select');if(select){const chosen=minimalModel.algorithm;select.innerHTML=`<option value="auto" ${chosen==='auto'?'selected':''}>Recommended · ${esc(minimalModel.task==='regression'?'Ridge':'Logistic Regression')}</option>${minimalAlgorithms(minimalModel.task).map(name=>`<option value="${esc(name)}" ${chosen===name?'selected':''}>${esc(name)}</option>`).join('')}`;}if(targetField)targetField.after(algorithmField);algorithmField.insertAdjacentHTML('beforeend','<p class="hint">Choose KNN, Random Forest, or another available method. Preparation is fitted on training rows only.</p>');}
 if (primary) primary.insertAdjacentHTML('beforebegin', modelInputSummary());
 if (modelInputSelection().problem) {
   const train = template.content.querySelector('[data-action="simple_train"]');
   if (train) train.disabled = true;
 }
 if(advanced){const summary=advanced.querySelector(':scope > summary');if(summary)summary.textContent='Validation protocol & model settings';}
 const compare=template.content.querySelector('[data-action="simple_compare"]'),oldDetails=compare?.closest('details'),choices=oldDetails?.querySelector('.feature-choices'),oldHint=oldDetails?.querySelector('.hint');
 if(compare&&oldDetails&&choices){const methods=minimalAlgorithms(minimalModel.task),labels=Array.from(choices.querySelectorAll('label')),byName=new Map(labels.map(label=>[label.querySelector('[data-compare-method]')?.dataset.compareMethod,label])),featured=minimalModel.task==='regression'?['Ridge','Linear Regression','Random Forest Regressor','Decision Tree Regressor','KNN Regressor','SVR']:['Logistic Regression','Random Forest','Decision Tree','KNN','SVM','Naive Bayes'],primaryLabels=featured.filter(name=>methods.includes(name)).map(name=>byName.get(name)).filter(Boolean),extraLabels=labels.filter(label=>!primaryLabels.includes(label)),selectedCount=choices.querySelectorAll('[data-compare-method]:checked').length;const panel=document.createElement('section');panel.className='model-compare-panel';panel.innerHTML='<div class="model-compare-heading"><div><h3>Compare algorithms</h3><p>Run selected methods on the same split and compare their holdout scores.</p></div><span class="tag purple" data-compare-selected-count></span></div><div class="compare-method-grid" data-compare-featured></div><details class="model-more-algorithms"><summary>More algorithms</summary><div class="compare-method-grid" data-compare-extra></div></details><p class="hint">Choose 2–6 methods. Each comparison uses its default settings; the single-model tuning controls apply to Train.</p><div class="model-compare-footer"><span data-compare-selection-help></span></div>';const featuredHost=panel.querySelector('[data-compare-featured]');primaryLabels.forEach(label=>featuredHost.append(label));if(extraLabels.length){panel.querySelector('.model-more-algorithms summary').textContent=`More algorithms (${extraLabels.length})`;extraLabels.forEach(label=>panel.querySelector('[data-compare-extra]').append(label));}else panel.querySelector('.model-more-algorithms').remove();panel.querySelector('[data-compare-selected-count]').textContent=`${selectedCount} selected`;panel.querySelector('[data-compare-selection-help]').textContent=selectedCount>=2?`${selectedCount} methods will use the same holdout rows.`:'Select at least two methods to compare.';compare.textContent=selectedCount>=2?`Compare ${selectedCount} algorithms`:'Select 2 or more algorithms';compare.classList.add('model-compare-button');compare.disabled=state.busy||!minimalModel.target||!!modelInputSelection().problem||selectedCount<2;panel.querySelector('.model-compare-footer').append(compare);oldDetails.replaceWith(panel);if(oldHint)oldHint.remove();}
 if(primary&&advanced){const protocol=advanced.querySelector('.help-body');if(protocol&&!protocol.textContent.includes('same holdout'))protocol.insertAdjacentHTML('afterbegin','<p class="hint">Classification shows accuracy, precision, recall and F1. Regression shows MAE, MSE, RMSE and R².</p>');}
 return template.innerHTML;};

function refreshCompareSelection(){const checks=Array.from(document.querySelectorAll('[data-compare-method]')),selected=checks.filter(input=>input.checked),badge=document.querySelector('[data-compare-selected-count]'),help=document.querySelector('[data-compare-selection-help]'),button=document.querySelector('[data-action="simple_compare"]');if(badge)badge.textContent=`${selected.length} selected`;if(help)help.textContent=selected.length>=2?`${selected.length} methods will use the same holdout rows.`:'Select at least two methods to compare.';if(button){button.textContent=selected.length>=2?`Compare ${selected.length} algorithms`:'Select 2 or more algorithms';button.disabled=state.busy||!minimalModel.target||!!modelInputSelection().problem||state.dataset.fields.some(f=>f.name===minimalModel.target && f.missing)||selected.length<2;}}
document.addEventListener('change',event=>{if(!event.target.hasAttribute('data-compare-method'))return;const checked=Array.from(document.querySelectorAll('[data-compare-method]:checked'));if(checked.length>6){event.target.checked=false;toast('Compare up to 6 algorithms at a time.','error');}auditUI.compare=Array.from(document.querySelectorAll('[data-compare-method]:checked')).map(input=>input.dataset.compareMethod);refreshCompareSelection();});
const completeResultsHub=renderResultsHub;
const comparisonResultSelection={algorithm:''};
function comparisonDecisionMatrix(){const rows=state.comparison||[];if(!rows.length)return '';const regression=rows[0]?.result?.metrics?.RMSE!==undefined,metricKeys=[...new Set(rows.flatMap(row=>modelMetricOrder(row.result?.metrics||{},regression).map(([key])=>key)))],selected=rows.find(row=>row.algorithm===comparisonResultSelection.algorithm)||rows[0];comparisonResultSelection.algorithm=selected.algorithm;return `<section class="panel results-comparison-hub"><div class="panel-head"><div><h2>Decision matrix</h2><p>All tested algorithms on the same holdout rows. Select a row to inspect its complete result.</p></div><span class="tag green">${rows.length} algorithms</span></div><div class="panel-body decision-matrix-body"><div class="decision-model-picker" role="tablist" aria-label="Select a model result">${rows.map((row,index)=>`<button type="button" role="tab" aria-selected="${row.algorithm===selected.algorithm}" class="decision-model-tab ${row.algorithm===selected.algorithm?'active':''}" data-comparison-result="${esc(row.algorithm)}"><span>${String(index+1).padStart(2,'0')}</span>${esc(row.algorithm)}</button>`).join('')}</div><p class="hint">Higher is better for score metrics; lower is better for error metrics (MAE, MSE, RMSE). R² is better when higher. N/A means a metric could not be calculated for that holdout.</p><div class="table-scroll"><table class="decision-matrix-table"><thead><tr><th>ALGORITHM</th>${metricKeys.map(key=>`<th>${esc(key==='R2'?'R²':key)}</th>`).join('')}<th>TRAIN TIME</th></tr></thead><tbody>${rows.map(row=>`<tr class="${row.algorithm===selected.algorithm?'selected':''}"><th scope="row"><button type="button" data-comparison-result="${esc(row.algorithm)}">${esc(row.algorithm)}</button></th>${metricKeys.map(key=>`<td>${modelMetricText(row.result?.metrics?.[key],regression,key)}</td>`).join('')}<td>${Number(row.result?.metadata?.seconds||0).toFixed(2)}s</td></tr>`).join('')}</tbody></table></div><section class="decision-selected-result"><div class="decision-selected-heading"><div><span class="hq-label">SELECTED RESULT</span><h3>${esc(selected.algorithm)}</h3><p>${esc(selected.result?.metadata?.target||'')} · ${esc(selected.result?.metadata?.protocol||'Holdout evaluation')}</p></div><span class="tag">${num(selected.result?.metadata?.test_rows)} test rows</span></div>${resultView(selected.result)}</section><details class="help-details decision-all-reports"><summary>Open every algorithm’s detailed report</summary><div class="decision-all-report-list">${rows.map(row=>`<details class="help-details"><summary>${esc(row.algorithm)} · full metrics and confusion matrix</summary>${resultView(row.result)}</details>`).join('')}</div></details><div class="warning">This matrix helps compare observed holdout scores; it does not prove one algorithm will generalize best. Confirm a final choice with an independent validation design.</div></div></section>`;}
renderResultsHub=function(){const template=document.createElement('template');template.innerHTML=completeResultsHub();if(state.model){const firstPanel=template.content.querySelector('.panel');const body=firstPanel?.querySelector('.panel-body');if(body)body.insertAdjacentHTML('beforeend',`<details class="help-details model-results-hub-detail" open><summary>Complete holdout results</summary>${resultView(state.model)}</details>`);}if(state.comparison?.length){const section=document.createElement('template');section.innerHTML=comparisonDecisionMatrix();const resultMore=template.content.querySelector('.results-more');const grid=template.content.querySelector('.minimal-results-grid');if(resultMore)resultMore.before(section.content);else if(grid)grid.before(section.content);else template.content.append(section.content);}return template.innerHTML;};
window.studioPages.results=renderResultsHub;
document.addEventListener('click',event=>{const select=event.target.closest('[data-comparison-result]');if(!select)return;comparisonResultSelection.algorithm=select.dataset.comparisonResult;render();});
document.addEventListener('change',event=>{if(['minimal-task','minimal-target','minimal-algorithm'].includes(event.target.id))setTimeout(refreshCompareSelection,0);});
minimalLastModel=function(){
 const model=state.model;if(!model)return '';
 const {metrics,metadata}=model,regression=metrics.RMSE!==undefined;
 const headline=(regression?['RMSE','MAE','R2']:['Accuracy','Precision (weighted)','Recall (weighted)','F1 (weighted)']).filter(key=>key in metrics);
 const report=resultView(model)+(metadata.tuning?`<p class="hint">Training-fold search chose ${esc(JSON.stringify(metadata.tuning.best_parameters))}.</p>`:'');
 return `<div class="panel-body"><div class="result-summary"><div><h3>${esc(metadata.algorithm)}</h3>
  <p>${esc(metadata.protocol||'Holdout evaluation')} · ${num(metadata.test_rows)} test rows</p></div></div>
  <div class="studio-headline-metrics">${headline.map(key=>`<div><small>${esc(key==='R2'?'R²':key)}</small><strong>${modelMetricText(metrics[key],regression,key)}</strong></div>`).join('')}</div>
  ${(metadata.warnings||[]).map(w=>`<div class="warning">${esc(w)}</div>`).join('')}
  <div class="minimal-result-actions">${pageButton('View evaluation','chart','results',true)}</div>
  <details class="help-details studio-model-report"><summary>Full metrics and model details</summary>${report}</details></div>`;
};

const comparisonRender=render;render=function(){comparisonRender();const label={association:'Association rules',model_diagnostics:'Model diagnostics'}[view.page];if(label)document.querySelector('#breadcrumb-current').textContent=label;};
const checkedAnswerModels=renderModels;renderModels=function(){const t=document.createElement('template');t.innerHTML=checkedAnswerModels();const f=state.dataset?.fields.find(f=>f.name===minimalModel.target);if(f?.missing&&minimalModel.task!=='clustering'){const primary=t.content.querySelector('.minimal-primary-action');primary?.insertAdjacentHTML('beforebegin',`<div class="warning"><b>${num(f.missing)} answer cells are missing in “${esc(f.name)}”.</b><p>Training needs known answers. Correct those labels, or preview excluding those records. Input imputation leaves answer labels unchanged.</p><button class="button small" data-review-answer-gaps>Review missing answers</button></div>`);}return t.innerHTML;};
const missingOutcomeGuard=renderModels;renderModels=function(){const t=document.createElement('template');t.innerHTML=missingOutcomeGuard();const field=state.dataset?.fields.find(item=>item.name===minimalModel.target);if(field?.missing&&minimalModel.task!=='clustering'){const train=t.content.querySelector('[data-action="simple_train"]'),compare=t.content.querySelector('[data-action="simple_compare"]');if(train)train.disabled=true;if(compare)compare.disabled=true;const warning=t.content.querySelector('[data-review-answer-gaps]')?.closest('.warning');if(warning){const text=warning.querySelector('p');if(text)text.textContent='A model can only learn from known answers. Review this column, correct the labels if you know them, or remove rows whose answers are missing. ML Studio will not guess outcome labels.';const action=warning.querySelector('[data-review-answer-gaps]');if(action)action.textContent='Review missing answers before training';}}return t.innerHTML;};
document.addEventListener('click',e=>{if(!e.target.closest('[data-review-answer-gaps]'))return;const issue=state.issues.find(i=>i.title==='Missing values'&&i.columns.includes(minimalModel.target));prepUI.previewSection='issues';openPrepareSection('issues');if(issue)cmd('preprocess_inspect',{id:issue.id});});
