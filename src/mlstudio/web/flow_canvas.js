// A main Visuals destination and an independent, reactive node canvas.
const visualsHub={tab:'charts'};
const flowUI={selected:null,search:'',collapsed:new Set(),connect:null,drag:null,auto:true,timer:null,zoom:1,inspector:false,inspectorTab:null,scroll:[0,0],pending:false};
const flowPreprocessDefault={imputation:'none',categorical_imputation:'none',scaling:'none',outliers:'keep',excluded:[],constant_value:0,categorical_constant:'Missing',knn_neighbors:5,category_min_count:1,missing_indicators:false,discretization:'none',bins:5,remove_constant:false,feature_selection:'none',selection_k:10,pca_components:2,categorical_encodings:{},text_max_features:100};
minimalNavigation.splice(0,minimalNavigation.length,['home','grid','Home'],['data','database','My dataset'],['dataset_visuals','chart','Visuals'],['workflow','flow','Workflow'],['preprocessing','filter','Prepare data'],['models','brain','Train & compare'],['results','box','My results'],['advanced','layers','More tools']);
const flowMinimalGroup=minimalGroup;minimalGroup=function(page){return page==='workflow'?'workflow':page==='analytics'?'dataset_visuals':flowMinimalGroup(page);};
studentPages.dataset_visuals=['Visuals','Explore charts, ask questions, and inspect the data table.'];
studentPages.workflow=['Workflow','Drag steps into the canvas. Connect them to see real outputs.'];
const originalFlowNavigate=navigate;navigate=function(page){if(page==='analytics'){visualsHub.tab='questions';page='dataset_visuals';}return originalFlowNavigate(page);};studioUI.navigate=navigate;
const chartsHubRender=renderDatasetVisuals;
function renderVisualsHub(){
 const prepare = state.dataset ? pageButton('Prepare data','filter','preprocessing') : '';
 if (visualsHub.tab === 'table') {
   const charts = `<button class="button" data-visuals-action="charts">${icon('chart')}View charts</button>`;
   return title('Data table', 'Inspect rows and choose visible columns.', charts + prepare) + renderWorkspaceTable();
 }
 const questions=visualsHub.tab==='questions';
 if (!state.dataset && !questions) return title('Explore','')+
   workspaceCover('Explore a dataset',button('Import dataset','upload','import',true,state.busy),
     {description:'Import your file to see its distributions and compare columns.'});
 const t=document.createElement('template');
 t.innerHTML=questions?renderAnalytics():chartsHubRender();
 t.content.querySelectorAll('.page-title').forEach(n=>n.remove());
 const actions=questions?`<button class="button" data-visuals-action="charts">${icon('chart')}View charts</button>`:
   `<button class="button" data-dataset-preview>${icon('table')}Data table</button><button class="button" data-visuals-action="questions">${icon('search')}Ask a question</button>`;
 return title('Visuals',questions?'Describe the result you want to see, then review the chart plan.':'',actions+prepare)+t.innerHTML;
}
window.studioPages.dataset_visuals=renderVisualsHub;
document.addEventListener('click',e=>{const dataPreview=e.target.closest('[data-dataset-preview]');if(dataPreview){e.preventDefault();e.stopImmediatePropagation();visualsHub.tab='table';view.dataTab='preview';navigate('dataset_visuals');return;}const action=e.target.closest('[data-visuals-action]');if(action){e.preventDefault();e.stopImmediatePropagation();visualsHub.tab=action.dataset.visualsAction;render();return;}const tab=e.target.closest('[data-visuals-tab]');if(!tab)return;e.preventDefault();e.stopImmediatePropagation();visualsHub.tab=tab.dataset.visualsTab;if(visualsHub.tab==='table')view.dataTab='preview';if(tab.dataset.page)navigate(tab.dataset.page);else render();},true);
function flowGraph(){return state.workflow;}
function renderWorkflowAudit(graph, flow) {
  const nodes = Object.entries(graph.nodes);
  if (!nodes.length) return '';
  const rows = nodes.map(([id, node]) => {
    const result = flow?.outputs?.[id];
    const status = flow?.active_node === id ? 'running' : flow?.stale ? 'awaiting update' : result?.status || 'waiting';
    const message = !flow?.stale && result?.message ? result.message : '';
    return `<tr><td><button class="text-link" data-flow-audit-node="${esc(id)}">${esc(flowNodeLabel(node.type))}</button></td>
      <td>${esc(status)}</td><td>${esc(message)}</td></tr>`;
  }).join('');
  return `${flow?.cancelled?'<p class="hint" role="status">Workflow stopped. Select Run workflow to try again.</p>':''}
    <details class="help-details"><summary>Workflow audit · ${nodes.length} steps</summary>
    <div class="help-body table-scroll"><table><thead><tr><th>Step</th><th>Status</th><th>Engine message</th></tr></thead>
    <tbody>${rows}</tbody></table></div></details>`;
}

document.addEventListener('click', event => {
  const button = event.target.closest('[data-flow-audit-node]');
  if (!button || view.page !== 'workflow') return;
  flowSelect(button.dataset.flowAuditNode);
});

// Match the names people use for a task as well as engine and display names.
const flowSearchAliases = {
  Dataset: 'load open file dataset import CSV ARFF',
  'Data info': 'summary dimensions shape profile data types schema',
  'Data table': 'browse inspect preview rows records',
  'Impute missing': 'fill replace missing null NaN gaps blanks imputation mean median mode',
  'Drop missing rows': 'delete remove missing null NaN records',
  'Remove duplicates': 'deduplicate dedup repeated rows records',
  Normalize: 'normalization normalise standardize standardise standardization scaling min max quantile percentile rank',
  'Select columns': 'choose keep exclude attributes features inputs',
  'Select features': 'rank attributes supervised F test feature selection',
  'Prepare training': 'preprocessing recipe training pipeline rare category grouping percentile rank quantile transform one hot ordinal text tfidf',
  'Filter rows': 'subset records keep numeric range minimum maximum lower upper between text',
  'Prepared output': 'before after transformed preview',
  'Cross-validation': 'cross validation cv k fold stratified grouped time series evaluate test and score experimenter',
  'External evaluation': 'supplied independent test data actual labels confusion matrix score',
  'Split data': 'partition train test holdout data sampler random grouped time chronological',
  Prediction: 'predict score inference labels probabilities new unseen data',
  'Fit model': 'train on all input training rows fit only estimator learner',
  Discretize: 'discretization discretise binning quantiles intervals',
  PCA: 'principal component analysis dimensionality reduction',
  Statistics: 'descriptive summary statistics average mean standard deviation',
  'Outlier review': 'outliers unusual values IQR',
  'Merge data': 'join datasets by key',
  Concatenate: 'append stack combine rows',
  'Group by': 'aggregate summarize groups',
  'Convert numeric': 'convert to number parse text',
  'Box plot': 'boxplot whiskers outliers',
  Histogram: 'frequency distribution',
  'Scatter plot': 'scatterplot relationship',
  DBSCAN: 'density clustering noise',
  Hierarchical: 'agglomerative clustering',
  SVM: 'support vector machine classifier',
  SVR: 'support vector regression',
  KNN: 'k nearest neighbors neighbours classifier',
  'KNN Regressor': 'k nearest neighbors neighbours regression',
  'Neural Network': 'mlp multilayer perceptron classifier',
  'Neural Network Regressor': 'mlp multilayer perceptron regression',
  'SGD Classifier': 'stochastic gradient descent classification',
  'SGD Regressor': 'stochastic gradient descent regression',
  'Train model': 'fit classifier regression predict holdout test',
  'Compare models': 'benchmark evaluate algorithms comparison',
  Results: 'model scores metrics evaluation predictions'
};

function flowSearchWords(value) {
  return String(value).toLowerCase().replace(/[^\p{L}\p{N}]+/gu, ' ').trim();
}

function flowSearchMatches(step, query) {
  const words = flowSearchWords(query);
  if (!words) return true;
  const description = [step.type, step.label, step.group, flowSearchAliases[step.type] || ''];
  const haystack = flowSearchWords(description.join(' '));
  return words.split(' ').every(word => haystack.includes(word));
}

function flowNodeLabel(kind){return state.flow?.catalog.find(n=>n.type===kind)?.label||kind;}
function flowNodeIcon(kind){return state.flow?.catalog.find(n=>n.type===kind)?.icon||'layers';}
function flowDragImage(kind){
 const ports=state.flow?.ports?.[kind]||['data','data'],preview=document.createElement('div');
 preview.className='wf-drag-image';preview.setAttribute('aria-hidden','true');
 preview.innerHTML=`<span class="wf-drag-image-circle">${ports[0]?'<i class="wf-drag-image-port input"></i>':''}${icon(flowNodeIcon(kind))}<i class="wf-drag-image-status">○</i>${ports[1]?'<i class="wf-drag-image-port output"></i>':''}</span><b></b>`;
 preview.querySelector('b').textContent=flowNodeLabel(kind);
 document.body.append(preview);flowUI.dragPreview=preview;return preview;
}
function flowSave(){if(state.busy)return;cmd('flow_commit',{graph:flowGraph(),auto:flowUI.auto});}
const workflowRedo = [];
let workflowClipboard;
function flowChange(fn){if(state.busy)return toast('The connected steps are running. Edit when they finish.','error');workflowRedo.length=0;view.graphHistory.push(structuredClone(flowGraph()));if(view.graphHistory.length>30)view.graphHistory.shift();fn(state.workflow);flowSave();render();}
function flowAdd(kind,x=70,y=80){if(state.busy)return toast('Wait for the connected steps to finish before adding another step.','error');const id=String(Math.max(0,...Object.keys(flowGraph().nodes).map(Number))+1);flowUI.justAdded=id;flowUI.justAddedAt=performance.now();flowChange(g=>g.nodes[id]={type:kind,position:[Math.max(15,x),Math.max(15,y)],params:{}});flowUI.selected=id;flowUI.inspector=false;flowUI.suggestion=null;render();}
function flowPortMap(kind, direction){
  return state.flow?.[direction==='output'?'output_ports':'input_ports']?.[kind]||{};
}
function flowPortAccepts(output,input){
  return Boolean(output&&input&&(output===input||(output==='result'&&input==='model')));
}
function flowPorts(kind,id,direction){
  const entries=Object.entries(flowPortMap(kind,direction));
  const labels={model:['Model','M'],data:['Data','D'],train:['Training','Tr'],test:['Test','Te']};
  const side=direction==='output'?'out':'in';
  return entries.map(([name,type],i)=>{
    const [description,short]=labels[name]||[type,''];
    return `<button class="wf-port ${direction} ${entries.length>1?(i===0?'wf-port-first':'wf-port-second'):''}"
      data-flow-${side}="${id}" data-flow-port="${name}" title="${esc(description)} ${direction}"
      aria-label="${esc(flowNodeLabel(kind))} ${esc(description)} ${direction}">${short}</button>`;
  }).join('');
}
function flowEdge(source,dest,output,input){
  return output==='output'&&input==='input'?[source,dest]:[source,dest,output,input];
}
function flowEdgeKey([source,dest,output='output',input='input']){
  return flowEdge(source,dest,output,input).join(':');
}
function flowConnect(source,dest,output='output',input){
 const g=flowGraph();if(source===dest||!g.nodes[source]||!g.nodes[dest])return;
 const inputPorts=flowPortMap(g.nodes[dest].type,'input');
 const type=flowPortMap(g.nodes[source].type,'output')[output];
 input??=Object.keys(inputPorts).find(name=>flowPortAccepts(type,inputPorts[name]));
 if(!flowPortAccepts(type,inputPorts[input]))return toast('These steps need compatible data or model connections.','error');
 const link=flowEdge(source,dest,output,input);
 const capacity=['Merge data','Concatenate'].includes(g.nodes[dest].type)?2:1;
 if(g.edges.some(edge=>flowEdgeKey(edge)===flowEdgeKey(link)))return toast('These ports are already connected.','error');
 if(g.edges.filter(([,b,,port='input'])=>b===dest&&port===input).length>=capacity)return toast('This input is already connected. Disconnect it first.','error');
 const reaches=(a,b,seen=new Set())=>{if(a===b)return true;if(seen.has(a))return false;seen.add(a);return g.edges.filter(([x])=>x===a).some(([,y])=>reaches(y,b,seen));};if(reaches(dest,source))return toast('That connection would create a loop.','error');
 flowUI.connect=null;flowUI.newEdge=flowEdgeKey(link);flowUI.newEdgeAt=performance.now();flowChange(graph=>graph.edges.push(link));}
function flowWire(a,b,output='output',input='input'){
 const offset=(node,port,direction)=>{
   const ports=Object.keys(flowPortMap(node.type,direction));
   return ports.length>1?(ports[0]===port?16:40):28;
 };
 const x1=a.position[0]+56,y1=a.position[1]+offset(a,output,'output');
 const x2=b.position[0],y2=b.position[1]+offset(b,input,'input'),bend=Math.max(45,Math.abs(x2-x1)/2);
 return `M${x1} ${y1}C${x1+bend} ${y1},${x2-bend} ${y2},${x2} ${y2}`;
}
function flowDrawWires(){document.querySelectorAll('[data-flow-edge]').forEach(path=>{const [a,b,output,input]=path.dataset.flowEdge.split(':');if(flowGraph().nodes[a]&&flowGraph().nodes[b])path.setAttribute('d',flowWire(flowGraph().nodes[a],flowGraph().nodes[b],output,input));});}
function flowOutputMarkup(id){const node=flowGraph().nodes[id],r=state.flow?.outputs[id];if(node?.type==='Dataset')return flowImportOutput(id,r);if(!node)return '<p>Choose a step to inspect its settings and output.</p>';
 if(node.type==='Impute missing'&&r?.status==='pending')return `<h3>${num(r.missing_cells)} missing ${r.missing_cells===1?'cell':'cells'} in the input</h3><p class="hint">Choose a method above and click <b>Impute</b> to fill the preview and continue this branch.</p><div class="wf-output-table table-scroll">${table(r.table,[],40)}</div>`;
 if(node.type==='Impute missing'&&r?.status==='ready'&&r.imputation_preview){const p=r.imputation_preview;return `<h3>Missing inputs: ${num(p.before_missing)} → ${num(p.after_missing)}</h3><p class="hint">${p.untouched_missing?`${num(p.untouched_missing)} missing outcome or excluded cells are unchanged. `:''}${esc(p.note)}</p><div class="wf-output-table table-scroll">${table(p.table,[],40)}</div>`;}
 if(!r)return `<div class="wf-output-empty">${icon(state.busy?'layers':'flow')}<h3>${state.busy?'Updating connected steps…':'Connect this step to begin'}</h3><p>Outputs appear when inputs and required settings are ready.</p></div>`;
 if(r.status!=='ready')return `<div class="wf-output-empty ${r.status==='error'?'wf-error':''}">${icon(r.status==='error'?'help':'flow')}<h3>${r.status==='error'?'This step needs attention':r.status==='blocked'?'An earlier step needs attention':'Waiting for an input'}</h3><p>${esc(r.message)}</p></div>`;
 if(r.kind==='external'){
   const scores=Object.entries(r.metrics).map(([name,value])=>`<dt>${esc(name)}</dt><dd>${value==null?'Unavailable':num(value)}</dd>`).join('');
   return `<h3>External test scores</h3><dl class="wf-score-list">${scores}</dl><p class="hint">${esc(r.note)}</p>
     ${r.confusion?`<h3>Confusion matrix</h3><div class="table-scroll">${table(r.confusion,[],200)}</div>`:''}
     ${r.per_class?`<details class="help-details"><summary>Per-class scores</summary>
       <div class="table-scroll">${table(r.per_class,[],200)}</div></details>`:''}
     <h3>Prediction preview</h3><div class="table-scroll">${table(r.table,[],40)}</div>`;
 }
 if(r.kind==='split')return `<h3>Split outputs</h3><dl class="wf-score-list">
   <dt>Training rows</dt><dd>${num(r.counts.train)}</dd><dt>Test rows</dt><dd>${num(r.counts.test)}</dd>
   </dl><p class="hint">${esc(r.note)}</p>`;
 if(r.kind==='fitted_model')return `<h3>${esc(r.algorithm)} fitted</h3>
   <dl class="wf-score-list"><dt>Training rows</dt><dd>${num(r.training_rows)}</dd>
   <dt>Outcome column</dt><dd>${esc(r.target)}</dd><dt>Input columns</dt><dd>${num(r.features.length)}</dd></dl>
   <p class="hint">Connect External evaluation to score this model on a separate labelled table.</p>`;
 if(r.kind==='analysis')return `<h3>Output · ${num(r.rows)} input records</h3>${r.metrics?`<p>${Object.entries(r.metrics).map(([k,v])=>esc(k.replaceAll('_',' '))+': '+(typeof v==='number'?v.toLocaleString(undefined,{maximumFractionDigits:3}):esc(v))).join(' · ')}</p>`:''}<p class="hint">${esc(r.note)}</p><div class="table-scroll">${table(r.table,[],100)}</div>`;
 if(r.kind==='chart')return `<h3>${esc(r.title)}</h3><img class="wf-output-chart" src="${r.chart}" alt="${esc(r.title)}"><p class="hint">${esc(r.note)}</p><details><summary>Chart numbers</summary><div class="table-scroll">${table(r.table,[],40)}</div></details>`;
 if(r.kind==='model')return `<div class="wf-model-metrics"><b>${esc(r.model.metadata.algorithm)}</b><p>Predicts ${esc(r.model.metadata.target)} · ${r.model.metadata.training_rows} learn / ${r.model.metadata.test_rows} test</p>${Object.entries(r.model.metrics).filter(([,v])=>typeof v==='number').slice(0,6).map(([k,v])=>`<div><span>${esc(k)}</span><strong>${v.toFixed(3)}</strong></div>`).join('')}</div><button class="button primary" data-flow-activate="${id}">Use this model & inspect results</button><p class="hint">${esc(r.model.metadata.warnings[0])}</p>`;
 if(r.kind==='comparison')return `<h3>Shared-split comparison</h3><div class="table-scroll"><table><thead><tr><th>Method</th><th>Score</th></tr></thead><tbody>${r.runs.map(run=>{const k='RMSE' in run.metrics?'RMSE':'Macro F1';return `<tr><td>${esc(run.metadata.algorithm)}</td><td>${k}: ${Number(run.metrics[k]).toFixed(3)}</td></tr>`;}).join('')}</tbody></table></div><p class="hint">Same split and preparation. Scores are exploratory; use independent final data after model selection.</p>`;
 return `${r.kind==='prepared'?`<h3>Prepared training values</h3><p>${r.training_rows} training / ${r.test_rows} test · ${r.output_columns} encoded inputs</p>`:`<h3>${num(r.rows)} records · ${r.columns} columns</h3>`}<div class="wf-output-table table-scroll">${table(r.table,[],40)}</div>${r.note?`<details><summary>About this output</summary><p>${esc(r.note)}</p></details>`:''}${r.preparation?`<details><summary>Preparation plan</summary><p>Missing numbers: ${esc(r.preparation.imputation)} · scale: ${esc(r.preparation.scaling)}. Original values remain unchanged until training fits this plan.</p></details>`:''}`;
}
function flowPreprocessorCard(key,title,enabled,controls='') {
  return `<section class="wf-preprocessor ${enabled?'enabled':''}"><label class="wf-preprocessor-choice">
    <input type="checkbox" data-flow-preprocessor="${key}" ${enabled?'checked':''}><b>${title}</b></label>
    ${enabled && controls?`<div class="wf-preprocessor-controls">${controls}</div>`:''}</section>`;
}
function flowSettings(id){const node=flowGraph().nodes[id];if(!node)return '';const kind=node.type,p=node.params||{},parent=flowGraph().edges.find(([,b])=>b===id)?.[0],up=state.flow?.outputs[parent],fields=up?.fields||state.dataset?.fields.map(f=>f.name)||[],numeric=up?.numeric||state.dataset?.fields.filter(f=>f.kind==='Numeric').map(f=>f.name)||[];
 const select=(key,label,items,value)=>`<label class="wf-field">${label}<select data-flow-param="${key}">${items.map(item=>{const [v,l]=Array.isArray(item)?item:[item,item];return `<option value="${esc(v)}" ${String(v)===String(value)?'selected':''}>${esc(l)}</option>`;}).join('')}</select></label>`;
 if(kind==='Dataset')return '';
 if(kind==='Prediction')return '<p class="hint">Connect a fitted model to Model and a table with the fitted input columns to Data. Extra fields are kept in the output.</p>';
 if(kind==='Fit model')return select('target','Outcome column',[['','Use workspace outcome'],...fields],p.target||'')
   +select('algorithm','Learning method',[['','Use workspace method'],...state.algorithms],p.algorithm||'')
   +'<p class="hint">Fits on all connected rows. Send the model to Prediction or External evaluation.</p>';
 if(kind==='External evaluation'){
   const dataSource=flowGraph().edges.find(([,dest,,port])=>dest===id&&port==='data')?.[0];
   const dataFields=state.flow?.outputs[dataSource]?.fields||[];
   return select('target','Actual outcome column',[['','Use the model outcome'],...dataFields],p.target||'')
     +'<p class="hint">Connect a fitted model and a separate labelled test table. Use fresh test data for decisions made after reviewing these scores.</p>';
 }
 if(kind==='Split data'){
   const protocol=p.protocol||'random';
   const stratify=p.stratify??Boolean(state.target&&!state.regression_algorithms.includes(state.algorithm));
   const field=protocol==='random'?
     `<label class="prep-check"><input type="checkbox" data-flow-param="stratify" ${stratify?'checked':''}>Keep class proportions</label>`:
     select('split_column',protocol==='group'?'Group identifier':'Date or time column',[['','Choose a column'],...fields],p.split_column||'');
   return select('protocol','Partition design',[['random','Random'],['group','Keep groups together'],['time','Hold out later dates']],protocol)
     +select('target','Outcome column',[['','Use workspace outcome'],...fields],p.target||'')+field
     +`<label class="wf-field">Test share (0.10–0.40)<input class="input" type="number" required min=".1" max=".4" step=".05"
     data-flow-param="test_size" value="${esc(p.test_size??.25)}"></label>`
     +'<p class="hint">Connect Tr to Fit model. Connect Te to External evaluation or open a Data table to review it.</p>';
 }
 if(kind==='Association rules'){
   const choices=fields.map(column=>`<label><input type="checkbox" data-flow-column="${esc(column)}" ${(p.columns||[]).includes(column)?'checked':''}>${esc(column)}</label>`).join('');
   return select('algorithm','Mining method',[['apriori','Apriori'],['fp_growth','FP-Growth']],p.algorithm||'apriori')
     +`<div class="feature-choices">${choices}</div><label class="wf-field">Minimum support<input class="input" data-flow-param="min_support" type="number" min=".01" max="1" step=".01" value="${esc(p.min_support??.1)}"></label>
     <label><input type="checkbox" data-flow-param="numeric_as_categories" ${p.numeric_as_categories?'checked':''}> Treat exact numbers as categories</label>`;
 }
 if(kind==='Impute missing'){const parent=flowGraph().edges.find(([,b])=>b===id)?.[0],ready=state.flow?.outputs[parent]?.status==='ready';return select('imputation','Fill numeric gaps',[['median','Median'],['mean','Mean'],['most_frequent','Most frequent'],['constant','Constant from saved plan'],['knn','KNN filling']],p.imputation||'median')+`<p class="hint">Selecting a step or method leaves missing cells unchanged. Click Impute to apply. Category gaps use the saved category-filling plan.</p><button class="button primary" data-flow-impute="${id}" ${state.busy||state.flow?.stale||!ready?'disabled':''}>${icon('check')}Impute</button>`;}
 if(['Merge data','Concatenate'].includes(kind)){const parents=flowGraph().edges.filter(([,b])=>b===id).map(([a])=>a),left=state.flow?.outputs[parents[0]],right=state.flow?.outputs[parents[1]];return `<p class="hint">Connect two table outputs. First connection: Input 1. Second: Input 2. ${parents.map((a,i)=>`Input ${i+1}: step ${a}`).join(' · ')}</p>`+(kind==='Concatenate'?select('columns','Columns to keep',[['union','All columns (missing where absent)'],['intersection','Shared columns only']],p.columns||'union'):`${select('left_key','Input 1 matching column',[['','Choose a column'],...(left?.fields||[])],p.left_key||'')}${select('right_key','Input 2 matching column',[['','Choose a column'],...(right?.fields||[])],p.right_key||'')}${select('how','Rows to keep',[['left','All Input 1 rows'],['inner','Matching rows'],['outer','Rows from either table']],p.how||'left')}<p class="hint">Input 2 keys must be unique. Missing keys are rejected. Duplicate column names receive _extra.</p>`);}
 if(['Group by','Pivot table'].includes(kind))return select('group','Group rows by',[['','Choose a column'],...fields],p.group||'')+(kind==='Pivot table'?select('column','Column headings',[['','Choose a column'],...fields],p.column||''):'')+select('statistic','Summary',['count','mean','median','sum','min','max','std'],p.statistic||'count')+select('value','Measurement (not required for count)',[['','Choose a measurement'],...numeric],p.value||'');
if(kind==='Normalize')return select('scaling','Scaling and distribution',prepScaleMethods,p.scaling||'standard');
 if(kind==='Prepare training'){
   const prep={...flowPreprocessDefault,...p.preparation};
   const choose=(key,label,items)=>`<label class="wf-field">${label}<select data-flow-prep-param="${key}">${prepOptions(items,prep[key])}</select></label>`;
   const input=(key,label,type,attrs)=>`<label class="wf-field">${label}<input class="input" type="${type}" data-flow-prep-param="${key}" ${attrs} value="${esc(prep[key])}"></label>`;
   const categoryFields=fields.filter(column=>!numeric.includes(column)&&column!==state.target&&!prep.excluded.includes(column));
   const modes=prep.categorical_encodings||{};
   const encodings=categoryFields.length?`<details class="prep-encoding-options" ${Object.keys(modes).length?'open':''}>
     <summary>Encoding by column</summary>${prepEncodingFields(categoryFields,prep,'data-flow-encoding')}
     ${Object.values(modes).includes('tfidf')?input('text_max_features','Maximum TF-IDF terms per column','number','min="10" max="500" required'):''}
     </details>`:'';
   const fill = choose('imputation','Numeric fill',[['none','Keep missing'],['median','Median'],['mean','Mean'],['most_frequent','Mode'],['constant','Constant'],['knn','K-nearest neighbors']])
      +(prep.imputation==='constant'?input('constant_value','Replacement number','number','step="any"'):'')
      +(prep.imputation==='knn'?input('knn_neighbors','Neighbors','number','min="1" max="15"'):'')
      +choose('categorical_imputation','Categorical fill',[['none','Keep missing'],['most_frequent','Mode'],['constant','Constant label']])
      +(prep.categorical_imputation==='constant'?input('categorical_constant','Replacement label','text','maxlength="100" required'):'');
   const cards = [
     flowPreprocessorCard('imputation','Impute missing values',prep.imputation!=='none'||prep.categorical_imputation!=='none',fill),
     flowPreprocessorCard('scaling','Normalize features',prep.scaling!=='none',choose('scaling','Method',prepScaleMethods.filter(([v])=>v!=='none'))),
     flowPreprocessorCard('rare','Group rare categories',prep.category_min_count>1,input('category_min_count','Minimum training rows per category','number','min="2" max="20000"')),
     flowPreprocessorCard('outliers','Cap IQR outliers',prep.outliers==='cap_iqr'),
     flowPreprocessorCard('remove_constant','Remove constant features',prep.remove_constant),
     flowPreprocessorCard('missing_indicators','Add missing-value indicators',prep.missing_indicators),
     flowPreprocessorCard('discretization','Discretize numeric features',prep.discretization!=='none',choose('discretization','Rule',[['quantile','Equal frequency'],['uniform','Equal width']])+input('bins','Bins','number','min="2" max="20"')),
     flowPreprocessorCard('f_test','Select features by F-test',prep.feature_selection==='f_test',input('selection_k','Maximum features','number','min="1" max="100"')),
     flowPreprocessorCard('pca','Principal component analysis',prep.feature_selection==='pca',input('pca_components','Components','number','min="1" max="50"')),
   ];
   return `<p class="hint">Selected filters fit on training rows.</p><div class="wf-preprocessor-list">${cards.join('')}</div>${encodings}`;
 }
 if(kind==='Select columns')return `<p class="hint">Keep the outcome column if this branch will train a model.</p><div class="wf-column-checks">${fields.map(c=>`<label><input type="checkbox" data-flow-column="${esc(c)}" ${(p.columns||fields).includes(c)?'checked':''}>${esc(c)}</label>`).join('')}</div>`;
 if(state.algorithms.includes(kind))return select('target','Column to predict',[['','Use workspace outcome'],...fields],p.target||'')+'<p class="hint">This step uses '+esc(kind)+'. Preparation fits on training records only.</p>';
 if(kind==='Cross-validation'){
   const primary=p.algorithm||state.algorithm,protocol=p.protocol||'random';
   const regression=state.regression_algorithms.includes(primary);
   const competitors=state.algorithms.filter(name=>name!==primary&&state.regression_algorithms.includes(name)===regression);
   const integer=(key,label,value,min,max)=>`<label class="wf-field">${label}<input class="input" data-flow-param="${key}" type="number" min="${min}" max="${max}" value="${esc(p[key]??value)}" required></label>`;
   const designField=protocol==='group'?select('group','Group identifier',[['','Choose a column'],...fields],p.group||''):
     protocol==='time'?select('time_column','Date or time column',[['','Choose a column'],...fields],p.time_column||''):'';
   return select('target','Outcome column',[['','Use workspace outcome'],...fields],p.target||'')
     +select('algorithm','Learning method',[['','Use workspace method'],...state.algorithms],p.algorithm||'')
     +select('compare_algorithm','Compare with',[['','Baseline only'],...competitors],p.compare_algorithm||'')
     +select('protocol','Validation design',[['random','Random folds'],['group','Keep groups together'],['time','Train on earlier timestamps']],protocol)
     +designField+integer('folds','Folds',3,2,5)+(protocol==='time'?'':integer('repeats','Repeats',2,1,3))
     +'<p class="hint">Methods use the same development folds. A separate final partition stays unscored.</p>';
 }
 if(['Train model','Compare models','Prepared output'].includes(kind))return select('target',kind==='Prepared output'?'Optional outcome to exclude':'Column to predict',[['','Use workspace outcome'],...fields],p.target||'')+select('algorithm',kind==='Prepared output'?'Task reference for supervised feature selection':'Learning method',[['','Use workspace method'],...state.algorithms],p.algorithm||'')+`<p class="hint">${kind==='Prepared output'?'No predictor is trained here. Without an outcome, selected columns are inputs. Statistics fit on a separate training partition.':kind==='Compare models'?'Compares three starting methods for this task. Category outcomes need a classifier; numbers need regression.':'Uses a repeatable 75% training / 25% holdout split. Choose classification for categories or regression for numbers.'}</p>`;
 if(state.clustering_algorithms.includes(kind))return flowClusterSettings(kind,p,numeric);
 if(['Histogram','Scatter plot','Box plot','Correlation','Outlier review'].includes(kind)){const defaults=numeric.slice(0,['Scatter plot','Correlation'].includes(kind)?2:1);return `<p class="hint">${kind==='Scatter plot'?'Choose exactly two axes in column order.':'Choose numeric measurements.'}</p><div class="wf-column-checks">${numeric.map(c=>`<label><input type="checkbox" data-flow-column="${esc(c)}" ${(p.columns||defaults).includes(c)?'checked':''}>${esc(c)}</label>`).join('')}</div>`;}
 const extra=flowExtraSettings(kind,p,fields,numeric,select);if(extra!==null)return extra;
 if(kind==='Bar chart')return select('group','Count records by',fields,p.group||fields.find(c=>!numeric.includes(c))||fields[0]);
 return '';
}
function flowInspector(id) {
  const node = flowGraph().nodes[id], result = state.flow?.outputs[id];
  const settings = flowSettings(id);
  const defaultTab = node.type === 'Prepare training' || result?.status !== 'ready' ? 'settings' : 'output';
  const active = settings ? flowUI.inspectorTab || defaultTab : 'output';
  const tabs = settings ? `<div class="wf-inspector-tabs" role="group" aria-label="Step view">
    ${[['settings','Settings'],['output','Output']].map(([key,label])=>`<button type="button" data-inspector-tab="${key}" aria-pressed="${key===active}">${label}</button>`).join('')}</div>` : '';
  const error = result?.status==='error' ? result.message : result?.preview_error;
  const status = error ? `<p class="wf-error" role="alert">${esc(error)}</p>` : '';
  const exportDisabled = result?.status !== 'ready'||state.busy;
  const exports = node.type==='Fit model'?'':node.type==='Split data'?
    `<div class="actions">${[['train','Training'],['test','Test']].map(([port,label])=>
      `<button class="button small" data-flow-export="${id}" data-flow-export-port="${port}" ${exportDisabled?'disabled':''}>Export ${label} CSV</button>`).join('')}</div>`:
    `<button class="button small" data-flow-export="${id}" ${exportDisabled?'disabled':''}>Export output CSV</button>`;
  const hasInput = flowGraph().edges.some(([,to])=>to===id);
  return `<aside class="wf-inspector" aria-label="Step settings and output"><header><div><h2>${esc(flowNodeLabel(node.type))}</h2></div>
    <button data-flow-action="close" aria-label="Close step inspector">${icon('close')}</button></header>${tabs}
    <div class="wf-inspector-body">${active==='settings'?`<div class="wf-settings">${settings}</div>${status}`:`<section class="wf-output" aria-live="polite">${flowOutputMarkup(id)}</section>
    ${exports}`}
    <details class="wf-step-actions"><summary>Step actions</summary><div class="actions">
    ${hasInput?`<button class="text-link" data-flow-action="disconnect" ${state.busy?'disabled':''}>Disconnect input</button>`:''}
    <button class="text-link" data-flow-action="delete" ${state.busy?'disabled':''}>Delete step</button></div></details></div></aside>`;
}
document.addEventListener('click',event=>{
  const tab=event.target.closest('[data-inspector-tab]');
  if(!tab) return;
  flowUI.inspectorTab=tab.dataset.inspectorTab;
  render();
  document.querySelector(`[data-inspector-tab="${flowUI.inspectorTab}"]`)?.focus({preventScroll:true});
});
renderWorkflow=function(){const g=flowGraph(),flow=state.flow,selected=g.nodes[flowUI.selected],width=Math.max(1500,...Object.values(g.nodes).map(n=>n.position[0]+260)),height=Math.max(950,...Object.values(g.nodes).map(n=>n.position[1]+240));
 const catalog=flow?.catalog||[],groups=[...new Set(catalog.map(step => step.group))];
 return `<div class="wf-page"><header class="wf-heading"><div><h1>Workflow</h1><p>Add and connect steps to build a pipeline.</p></div><div class="actions"><button class="button primary" data-flow-action="run" ${state.busy?'disabled':''}>${icon('play')}${state.busy?'Working…':'Run workflow'}</button></div></header>
 <div class="wf-toolbar"><label><input type="checkbox" id="wf-auto" ${flowUI.auto?'checked':''}>Auto update on connection</label><span class="wf-status">${flow?.active_node?'Computing step '+flow.active_node+'…':state.busy?'Another operation is running':`${flow?.ready||0} ready · ${flow?.errors||0} need attention`}</span><div class="wf-tools"><button data-flow-action="undo" title="Undo canvas edit" ${!view.graphHistory.length||state.busy?'disabled':''}>${icon('undo')}</button><button type="button" data-flow-action="redo" title="Redo canvas edit" aria-label="Redo canvas edit" ${!workflowRedo.length||state.busy?'disabled':''}>↪</button><button data-flow-action="layout" title="Arrange nodes" ${state.busy?'disabled':''}>${icon('grid')}</button><button data-flow-action="zoomout" title="Zoom out">−</button><span>${Math.round(flowUI.zoom*100)}%</span><button data-flow-action="zoomin" title="Zoom in">+</button><button data-flow-action="fit" title="Reset zoom">${icon('fit')}</button></div></div>
 ${renderWorkflowAudit(g, flow)}<div class="wf-workspace"><aside class="wf-library"><h2>Steps · ${catalog.length}</h2><p>Drag to canvas or click to add</p><input class="input" id="wf-search" type="search" placeholder="Find a step…" aria-label="Find a workflow step" value="${esc(flowUI.search)}">${groups.map(group=>`<section class="wf-library-group" data-flow-group="${esc(group)}"><button class="wf-category" data-flow-category="${esc(group)}" aria-expanded="${!flowUI.collapsed.has(group)}">${esc(group)}<span>${flowUI.collapsed.has(group)?'+':'−'}</span></button><div class="wf-library-items" ${flowUI.collapsed.has(group)?'hidden':''}>${catalog.filter(n=>n.group===group).map(n=>`<button class="wf-library-item" draggable="true" data-flow-kind="${esc(n.type)}" ${state.busy?'disabled':''}>${icon(n.icon)}<span>${esc(n.label)}</span><small>+</small></button>`).join('')}</div></section>`).join('')}<p class="wf-library-search-status" role="status"></p><p class="wf-library-note">Data → prepare → visualize or learn. Your original CSV stays safe.</p></aside>
 <div class="wf-stage"><div class="wf-canvas" tabindex="0" aria-label="Workflow canvas. Drag steps here."><div class="wf-surface" style="width:${width}px;height:${height}px;transform:scale(${flowUI.zoom});transform-origin:0 0"><svg class="wf-wires" width="${width}" height="${height}"><defs><marker id="wf-arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0L8 4L0 8" fill="var(--purple)"/></marker></defs>${g.edges.map(edge=>{const [a,b,output,input]=edge;const key=flowEdgeKey(edge);return `<path class="wf-wire ${flowUI.newEdge===key&&performance.now()-flowUI.newEdgeAt<350?'arrived':''} ${flow?.active_node===b?'running':''}" data-flow-edge="${key}" d="${flowWire(g.nodes[a],g.nodes[b],output,input)}" marker-end="url(#wf-arrow)"/>`;}).join('')}<path id="wf-temp-wire" class="wf-wire draft"/></svg>${Object.entries(g.nodes).map(([id,node])=>{const r=flow?.outputs[id],status=flow?.active_node===id?'running':r?.status||'waiting',label=flowNodeLabel(node.type);return `<div class="wf-node ${flowUI.justAdded===id&&performance.now()-flowUI.justAddedAt<350?'fresh':''} ${flowUI.selected===id?'selected':''} ${status}" data-flow-node="${id}" style="left:${node.position[0]}px;top:${node.position[1]}px" role="button" tabindex="0" aria-label="${label} · ${status}">${flowPorts(node.type,id,'input')}<span class="wf-node-icon">${icon(flowNodeIcon(node.type))}</span><span class="wf-node-status" title="${status}">${status==='ready'?'✓':status==='error'?'!':status==='blocked'?'!':status==='running'?'':'○'}</span><button type="button" class="wf-node-remove" data-flow-remove="${id}" title="Remove ${esc(label)}" aria-label="Remove ${esc(label)}" ${state.busy?'disabled':''}>×</button><b>${esc(label)}</b><small>${r?.kind==='data'?r.rows+' rows':status==='pending'?'Click Impute to continue':status==='ready'?'Click to see output':status==='error'?'Click to review':status==='running'?'Updating…':node.type==='Dataset'?'Choose a CSV':'Connect an input'}</small>${flowPorts(node.type,id,'output')}</div>`;}).join('')}${!Object.keys(g.nodes).length?`<div class="wf-empty"><span>${icon('flow')}</span><h2>Start a workflow</h2><p>Add an import step, then connect other steps to its output.</p><button type="button" class="button primary" data-flow-kind="Dataset" ${state.busy?'disabled':''}>${icon('plus')}Add Import CSV</button></div>`:''}</div></div>
 ${flowUI.inspector&&selected?flowInspector(flowUI.selected):''}</div></div><footer class="wf-help">${flowUI.connect?'Connect to an input, or release in empty space for suggestions.':'Drag steps from the left. Pull an output arrow into empty space for suggestions. Click a step for results.'}<span>${state.busy?'Working locally':flow?.stale?'Changes waiting to update':`${flow?.computed||0} computed · ${flow?.cached||0} reused`}</span></footer></div>`;
};
function flowCanvasPoint(e){const canvas=document.querySelector('.wf-canvas'),r=canvas.getBoundingClientRect();return {x:(e.clientX-r.left+canvas.scrollLeft)/flowUI.zoom,y:(e.clientY-r.top+canvas.scrollTop)/flowUI.zoom};}
function flowSelect(id){flowUI.selected=id;flowUI.inspector=true;flowUI.inspectorTab=null;render();}
function flowDeleteNode(id){if(!id||!flowGraph().nodes[id])return;flowChange(g=>{delete g.nodes[id];g.edges=g.edges.filter(([x,y])=>x!==id&&y!==id);});if(flowUI.selected===id){flowUI.selected=null;flowUI.inspector=false;}render();}
document.addEventListener('click',e=>{const tab=e.target.closest('[data-visuals-tab]');if(tab){visualsHub.tab=tab.dataset.visualsTab;if(visualsHub.tab==='table')view.dataTab='preview';if(tab.dataset.page){navigate(tab.dataset.page);return;}render();return;}if(view.page!=='workflow')return;const removeNode=e.target.closest('[data-flow-remove]');if(removeNode&&!removeNode.disabled){e.stopPropagation();flowDeleteNode(removeNode.dataset.flowRemove);return;}const item=e.target.closest('[data-flow-kind]'),action=e.target.closest('[data-flow-action]'),category=e.target.closest('[data-flow-category]'),activate=e.target.closest('[data-flow-activate]'),output=e.target.closest('[data-flow-export]');
 if(item&&!item.disabled){const n=Object.values(flowGraph().nodes).length;flowAdd(item.dataset.flowKind,70+(n%5)*210,90+Math.floor(n/5)*230);}
 if(category){const g=category.dataset.flowCategory;flowUI.collapsed.has(g)?flowUI.collapsed.delete(g):flowUI.collapsed.add(g);render();}
 if(activate){cmd('flow_activate',{id:activate.dataset.flowActivate});setTimeout(()=>navigate('models'),100);}
 if(output&&!output.disabled)cmd('flow_export',{id:output.dataset.flowExport,port:output.dataset.flowExportPort});
 if(!action||action.disabled)return;const a=action.dataset.flowAction;
 if(a==='close'){flowUI.inspector=false;render();}if(a==='run')cmd('flow_run',{force:true});
 if(a==='delete')flowDeleteNode(flowUI.selected);
 if(a==='disconnect')flowChange(g=>g.edges=g.edges.filter(([,b])=>b!==flowUI.selected));
 if(a==='undo'||a==='redo'){
   const [from,to]=a==='undo'?[view.graphHistory,workflowRedo]:[workflowRedo,view.graphHistory];
   const previous=from.pop();
   if(previous){to.push(structuredClone(flowGraph()));state.workflow=previous;flowSave();render();}
 }
 if(a==='new'){flowUI.selected=null;flowUI.inspector=false;flowUI.connect=null;flowUI.drag=null;flowUI.suggestion=null;flowChange(g=>{g.nodes={};g.edges=[];});}
 if(a==='layout')flowChange(g=>Object.entries(g.nodes).forEach(([id,n],i)=>n.position=[60+(i%5)*170,70+Math.floor(i/5)*155]));
 if(['zoomout','zoomin','fit'].includes(a)){flowUI.zoom=a==='fit'?1:Math.max(.5,Math.min(1.5,flowUI.zoom+(a==='zoomin'?.1:-.1)));render();}
});
document.addEventListener('change',e=>{
  const el=e.target;
  if(el.id==='wf-auto'){flowUI.auto=el.checked;cmd('flow_auto',{enabled:el.checked});if(el.checked&&!state.busy)cmd('flow_run');return;}
  if(el.hasAttribute('data-flow-preprocessor')){
    const key=el.dataset.flowPreprocessor, on=el.checked;
    flowChange(g=>{
      const node=g.nodes[flowUI.selected];node.params??={};
      const p=node.params.preparation={...flowPreprocessDefault,...node.params.preparation};
      switch(key){
        case 'imputation': p.imputation=on?'median':'none';p.categorical_imputation=on?'most_frequent':'none';if(!on)p.missing_indicators=false;break;
        case 'scaling': p.scaling=on?'standard':'none';break;
        case 'rare': p.category_min_count=on?5:1;break;
        case 'outliers': p.outliers=on?'cap_iqr':'keep';break;
        case 'remove_constant': p.remove_constant=on;break;
        case 'missing_indicators': p.missing_indicators=on;if(on&&p.imputation==='none')p.imputation='median';break;
        case 'discretization': p.discretization=on?'quantile':'none';break;
        case 'f_test': case 'pca': p.feature_selection=on?key:'none';break;
      }
    });
    return;
  }
  if(el.hasAttribute('data-flow-encoding')){
    flowChange(g=>{
      const node=g.nodes[flowUI.selected];node.params??={};
      const prep=node.params.preparation={...flowPreprocessDefault,...node.params.preparation};
      prepSetEncoding(prep,el.dataset.flowEncoding,el.value);
    });
    return;
  }
  if(el.hasAttribute('data-flow-prep-param')){
    const key=el.dataset.flowPrepParam;
    if(!el.checkValidity() || (el.type==='number'&&!el.value)){render();return toast('Enter a valid preparation setting.','error');}
    const value=el.type==='number'?el.valueAsNumber:el.value;
    flowChange(g=>{
      const node=g.nodes[flowUI.selected];node.params??={};
      const prep=node.params.preparation={...flowPreprocessDefault,...node.params.preparation,[key]:value};
      if(key==='imputation'&&value==='none')prep.missing_indicators=false;
    });
    return;
  }
  if(el.hasAttribute('data-flow-param')){
    if(['Cross-validation','Split data'].includes(flowGraph().nodes[flowUI.selected]?.type)&&!el.checkValidity()){
      render();return toast('Enter a valid validation setting.','error');
    }
    const key=el.dataset.flowParam,value=el.type==='checkbox'?el.checked:el.type==='number'?Number(el.value):el.value;
    flowChange(g=>{
      const node=g.nodes[flowUI.selected];node.params??={};node.params[key]=value;
      if(key==='imputation')delete node.params.imputation_approval;
      if(key==='mode'&&node.type==='Filter rows')delete node.params.column;
      if(key==='algorithm'&&node.type==='Cross-validation')delete node.params.compare_algorithm;
    });
  }
  if(el.hasAttribute('data-flow-column')){
    const columns=Array.from(document.querySelectorAll('[data-flow-column]:checked'),el=>el.dataset.flowColumn);
    flowChange(g=>{const node=g.nodes[flowUI.selected];node.params??={};node.params.columns=columns;});
  }
});
document.addEventListener('dragstart',e=>{const item=e.target.closest('[data-flow-kind]');if(item&&!state.busy){const kind=item.dataset.flowKind;e.dataTransfer.setData('application/x-mlstudio-node',kind);e.dataTransfer.effectAllowed='copy';const preview=flowDragImage(kind);e.dataTransfer.setDragImage(preview,28,28);}});
document.addEventListener('dragend',()=>{flowUI.dragPreview?.remove();flowUI.dragPreview=null;});
document.addEventListener('dragover',e=>{if(e.target.closest('.wf-canvas')){e.preventDefault();e.dataTransfer.dropEffect='copy';}});
document.addEventListener('drop',e=>{if(!e.target.closest('.wf-canvas'))return;e.preventDefault();const kind=e.dataTransfer.getData('application/x-mlstudio-node');if(state.flow.catalog.some(n=>n.type===kind)){const p=flowCanvasPoint(e);flowAdd(kind,p.x-28,p.y-28);}});
document.addEventListener('pointerdown',e=>{if(view.page!=='workflow'||state.busy)return;const out=e.target.closest('[data-flow-out]'),input=e.target.closest('[data-flow-in]'),node=e.target.closest('[data-flow-node]');if(out){e.preventDefault();flowUI.connect={id:out.dataset.flowOut,port:out.dataset.flowPort,x:e.clientX,y:e.clientY};out.setPointerCapture(e.pointerId);return;}if(input&&flowUI.connect){e.preventDefault();flowConnect(flowUI.connect.id,input.dataset.flowIn,flowUI.connect.port,input.dataset.flowPort);return;}if(node&&!e.target.closest('.wf-port,.wf-node-remove')){e.preventDefault();const id=node.dataset.flowNode;flowUI.drag={id,x:e.clientX,y:e.clientY,position:[...flowGraph().nodes[id].position],moved:false};node.setPointerCapture(e.pointerId);}});
document.addEventListener('pointermove',e=>{if(view.page!=='workflow')return;if(flowUI.drag){const d=flowUI.drag,dx=(e.clientX-d.x)/flowUI.zoom,dy=(e.clientY-d.y)/flowUI.zoom;d.moved=d.moved||Math.abs(dx)+Math.abs(dy)>4;if(d.moved){const pos=[Math.max(10,d.position[0]+dx),Math.max(10,d.position[1]+dy)];flowGraph().nodes[d.id].position=pos;const el=document.querySelector('[data-flow-node="'+d.id+'"]');if(el){el.style.left=pos[0]+'px';el.style.top=pos[1]+'px';}flowDrawWires();}}else if(flowUI.connect){const p=flowCanvasPoint(e),n=flowGraph().nodes[flowUI.connect.id],a={position:[p.x,p.y-28]};document.getElementById('wf-temp-wire')?.setAttribute('d',flowWire(n,a,flowUI.connect.port));}});
document.addEventListener('pointerup',e=>{if(view.page!=='workflow')return;if(flowUI.drag){const d=flowUI.drag;flowUI.drag=null;if(d.moved){const previous=structuredClone(flowGraph());previous.nodes[d.id].position=d.position;view.graphHistory.push(previous);flowSave();}else flowSelect(d.id);}else if(flowUI.connect){const dest=document.elementFromPoint(e.clientX,e.clientY)?.closest('[data-flow-in]');if(dest)flowConnect(flowUI.connect.id,dest.dataset.flowIn,flowUI.connect.port,dest.dataset.flowPort);else if(Math.abs(e.clientX-flowUI.connect.x)+Math.abs(e.clientY-flowUI.connect.y)>5){const {id:source,port}=flowUI.connect;flowUI.connect=null;document.getElementById('wf-temp-wire')?.setAttribute('d','');if(document.elementFromPoint(e.clientX,e.clientY)?.closest('.wf-canvas')&&!document.elementFromPoint(e.clientX,e.clientY)?.closest('[data-flow-node]'))flowShowSuggestions(source,e,port);}}});
document.addEventListener('pointercancel',()=>{flowUI.drag=null;flowUI.connect=null;});
document.addEventListener('keydown',e=>{if(view.page!=='workflow')return;if(e.key==='Escape'){flowUI.suggestion=null;flowUI.connect=null;flowUI.inspector=false;render();}if((e.key==='Enter'||e.key===' ')&&e.target.matches('[data-flow-node]')){e.preventDefault();flowSelect(e.target.dataset.flowNode);}if(e.key==='Delete'&&!['INPUT','SELECT','TEXTAREA'].includes(e.target.tagName))(!e.target.closest('.wf-inspector') && document.querySelector('[data-flow-action=delete]')?.click());});
const reactiveFlowRender=render;render=function(){const old=document.querySelector('.wf-canvas');if(old)flowUI.scroll=[old.scrollLeft,old.scrollTop];reactiveFlowRender();const canvas=document.querySelector('.wf-canvas');if(canvas){canvas.scrollLeft=flowUI.scroll[0];canvas.scrollTop=flowUI.scroll[1];document.querySelectorAll('.wf-settings select,.wf-settings input,.wf-port,#wf-auto').forEach(el=>el.disabled=state.busy);}document.body.classList.toggle('wf-open',view.page==='workflow');if(view.page==='workflow')document.getElementById('breadcrumb-current').textContent='Workflow';if(view.page==='dataset_visuals')document.getElementById('breadcrumb-current').textContent='Visuals';
 if(view.page==='workflow'&&state.flow?.auto&&state.flow?.stale&&!state.flow?.cancelled&&!state.busy&&Object.keys(flowGraph().nodes).length){clearTimeout(flowUI.timer);flowUI.timer=setTimeout(()=>{if(view.page==='workflow'&&!state.busy&&state.flow?.auto&&state.flow?.stale&&!state.flow?.cancelled)cmd('flow_run');},350);}};

// Explainable, local next-step suggestions. Opening this menu never edits the graph.
function flowNextSteps(source, port='output'){
 const g=flowGraph(),node=g.nodes[source];if(!node)return [];
 const output=flowPortMap(node.type,'output')[port];if(!output)return [];
 const r=state.flow.outputs[source]||{},numeric=r.numeric||[],ancestors=new Set(),seen=new Set();let cursor=source;
 while(cursor&&!seen.has(cursor)){seen.add(cursor);ancestors.add(g.nodes[cursor]?.type);cursor=g.edges.find(([,b])=>b===cursor)?.[0];}
 const counts={missing:r.missing_cells||0,duplicates:r.duplicate_rows||0};
 const recommendations={
  'Data info':[node.type==='Dataset'?110:68,'Review row and column counts, types, missing values, duplicates, ranges and memory before preparing data.'],
  'Data table':[node.type==='Dataset'?85:40,'Inspect the rows and columns from this step.'],
  'Select columns':[45,'Choose the inputs you want to keep.'],
  'Remove duplicates':[counts.duplicates&&!ancestors.has('Remove duplicates')?100:15,counts.duplicates?`${counts.duplicates} repeated rows found; review whether they should be removed.`:'Optionally review repeated records.'],
  'Impute missing':[counts.missing&&!ancestors.has('Impute missing')?105:20,counts.missing?`${counts.missing} missing cells found; choose how training should fill numeric gaps.`:'Choose numeric missing-value filling for training.'],
  'Normalize':[numeric.length&&!ancestors.has('Normalize')?60:15,'Put numeric inputs on comparable scales for distance and linear methods.'],
  'Prepare training':[35,'Configure the full training-only preparation plan.'],
  'Prepared output':[ancestors.has('Normalize')||ancestors.has('Impute missing')||ancestors.has('Prepare training')?98:30,'See actual before/after values before fitting a model.'],
  'Histogram':[numeric.length?70:5,'See how one numeric measurement is distributed.'],
  'Scatter plot':[numeric.length>=2?72:5,'Explore the relationship between two numeric measurements.'],
  'Box plot':[numeric.length?75:5,'Inspect numeric spread and possible outliers before changing values.'],
  'Bar chart':[r.fields?.some(c=>!numeric.includes(c))?70:25,'Compare the number of records in each category.'],
  'Correlation':[numeric.length>=2?65:5,'Check associations between numeric inputs.'],
  'Train model':[ancestors.has('Normalize')||ancestors.has('Prepare training')?80:50,'Choose an outcome and train/test a model on a held-out split.'],
  'Fit model':[node.type==='Split data'?100:35,'Fit on every supplied training row for prediction or external evaluation.'],
  'Compare models':[55,'Compare starting methods using the same split and preparation.'],
  'Split data':[45,'Send training and test rows to separate branches.'],
  'Prediction':[85,'Score a table with a fitted model.'],
  'External evaluation':[88,'Measure a fitted model on a separate labelled table.'],
  'Results':[110,'Inspect the connected model’s scores and predictions.']
 };
 return (state.flow.catalog||[]).flatMap(n=>{
  if(node.type==='Split data'&&port==='test'&&
     (state.algorithms.includes(n.type)||['Train model','Fit model','Compare models','Cross-validation','Split data',
       'Impute missing','Normalize','Prepare training','Prepared output'].includes(n.type)))return [];
  const inputs=flowPortMap(n.type,'input');
  const input=Object.keys(inputs).find(name=>flowPortAccepts(output,inputs[name]));
  if(!input)return [];
  const [score,reason]=recommendations[n.type]||[0,'Use this compatible step.'];return [{...n,score,reason,input}];
 }).sort((a,b)=>b.score-a.score||a.label.localeCompare(b.label));
}
function flowShowSuggestions(source,event,port='output'){
 const steps=flowNextSteps(source,port);if(!steps.length)return toast('This is a final output. Click its node to inspect the result.');
 const point=flowCanvasPoint(event),stage=document.querySelector('.wf-stage'),rect=stage.getBoundingClientRect();
 const height=Math.max(180,Math.min(370,rect.height-16,window.innerHeight-rect.top-38));
 flowUI.inspector=false;flowUI.suggestion={source,port,point,height,opened:performance.now(),left:Math.max(8,Math.min(event.clientX-rect.left,rect.width-300)),top:Math.max(8,Math.min(event.clientY-rect.top,window.innerHeight-rect.top-height-38,rect.height-height-8))};render();
 document.querySelector('#wf-suggest-search')?.focus();
}
function flowSuggestionMarkup(){
 const s=flowUI.suggestion;if(!s||!flowGraph().nodes[s.source])return '';
 const query = s.search || '';
 return `<aside class="wf-suggestions" style="left:${s.left}px;top:${s.top}px;max-height:${s.height}px" aria-label="Choose next workflow step"><header><div><b>What comes next?</b><small>After ${esc(flowNodeLabel(flowGraph().nodes[s.source].type))}</small></div><button data-suggest-close aria-label="Close suggestions">×</button></header><p>Choose a step to add and connect here.</p><input class="input" id="wf-suggest-search" type="search" placeholder="Find a compatible step…" aria-label="Search next steps" value="${esc(query)}"><div class="wf-suggest-list">${flowSuggestionResults(s.source, query)}</div></aside>`;
}
function flowSuggestionResults(source, query, port=flowUI.suggestion?.port) {
  const available = flowNextSteps(source,port);
  const row = (step, recommended) => `<button class="wf-suggestion-item" data-flow-suggest="${esc(step.type)}">
    ${icon(step.icon)}<span><b>${esc(step.label)}</b>${step.score ? `<small>${esc(step.reason)}</small>` : ''}</span>
    ${recommended ? '<em>Suggested</em>' : ''}</button>`;
  if (query.trim()) {
    const matches = available.filter(step => flowSearchMatches(step, query));
    if (!matches.length) return '<p role="status">No compatible step matches this search.</p>';
    return matches.map(step => row(step, false)).join('');
  }
  const top = available.slice(0, 4).map(step => row(step, step.score > 0)).join('');
  const rest = available.slice(4);
  if (!rest.length) return top;
  return top + `<details class="wf-suggest-more"><summary>More compatible steps (${rest.length})</summary>
    ${rest.map(step => row(step, false)).join('')}</details>`;
}

const suggestedWorkflow=renderWorkflow;
renderWorkflow=function(){const t=document.createElement('template');t.innerHTML=suggestedWorkflow();if(flowUI.suggestion){t.content.querySelector('.wf-stage')?.insertAdjacentHTML('beforeend',flowSuggestionMarkup());const s=flowUI.suggestion,source=flowGraph().nodes[s.source];if(source){const draft=t.content.querySelector('#wf-temp-wire');draft?.setAttribute('d',flowWire(source,{position:[s.point.x,s.point.y-28]},s.port));draft?.setAttribute('marker-end','url(#wf-arrow)');}}return t.innerHTML;};
document.addEventListener('click',e=>{
 if(view.page!=='workflow')return;const choice=e.target.closest('[data-flow-suggest]');
 if(choice){
  const s=flowUI.suggestion;if(!s||state.busy)return;
  const step=flowNextSteps(s.source,s.port).find(n=>n.type===choice.dataset.flowSuggest);if(!step)return;
  const id=String(Math.max(0,...Object.keys(flowGraph().nodes).map(Number))+1),kind=choice.dataset.flowSuggest;
  let x=Math.max(15,Math.min(9800,s.point.x)),y=Math.max(15,Math.min(9800,s.point.y-28));
  while(Object.values(flowGraph().nodes).some(n=>Math.abs(n.position[0]-x)<100&&Math.abs(n.position[1]-y)<115)&&y<9650)y+=130;
  flowUI.suggestion=null;flowUI.selected=id;flowUI.inspector=false;flowUI.justAdded=id;flowUI.justAddedAt=performance.now();const link=flowEdge(s.source,id,s.port,step.input);flowUI.newEdge=flowEdgeKey(link);flowUI.newEdgeAt=performance.now();
  flowChange(g=>{g.nodes[id]={type:kind,position:[x,y],params:{}};g.edges.push(link);});return;
 }
 if(flowUI.suggestion&&performance.now()-flowUI.suggestion.opened>100&&(e.target.closest('[data-suggest-close]')||!e.target.closest('.wf-suggestions'))){flowUI.suggestion=null;render();}
});
document.addEventListener('input', event => {
  if (event.target.id !== 'wf-suggest-search' || !flowUI.suggestion) return;
  const suggestion = flowUI.suggestion;
  suggestion.search = event.target.value;
  document.querySelector('.wf-suggest-list').innerHTML = flowSuggestionResults(suggestion.source, suggestion.search);
});

function flowImportOutput(id,r){
 const p=flowGraph().nodes[id].params||{},file=p.source==='file'?String(p.path||'').split(/[\\/]/).pop():p.source==='workspace'?'Linked workspace dataset':'No CSV chosen';
 return `<h3>${esc(file)}</h3><div class="actions"><button class="button primary" data-flow-source="file" data-flow-source-id="${id}" ${state.busy?'disabled':''}>${p.source?'Choose another CSV':'Choose CSV'}</button>${state.dataset?`<button class="button" data-flow-source="workspace" data-flow-source-id="${id}" ${state.busy?'disabled':''}>Use current dataset</button>`:''}</div>${r?.status==='ready'?`<p>${num(r.rows)} records · ${r.columns} columns</p><div class="table-scroll">${table(r.table,[],40)}</div>`:`<p class="hint">${esc(r?.message||'Choose a CSV for this node. Other loaded data is not linked automatically.')}</p>`}`;
}
function flowExtraSettings(kind,p,fields,numeric,select){
 const number=(key,label,value,min=1,max=20000)=>`<label class="wf-field">${label}<input class="input" type="number" min="${min}" max="${max}" data-flow-param="${key}" value="${p[key]??value}"></label>`;
if(kind==='Filter rows'){
   const byRange=p.mode==='range',choices=byRange?numeric:fields;
   return select('mode','Filter by',[['text','Text contains'],['range','Numeric range']],p.mode||'text')
     +select('column','Column',choices,p.column||choices[0])
     +(byRange?`<label class="wf-field">At least<input class="input" inputmode="decimal" data-flow-param="lower" placeholder="No lower bound" value="${esc(p.lower)}"></label>
       <label class="wf-field">At most<input class="input" inputmode="decimal" data-flow-param="upper" placeholder="No upper bound" value="${esc(p.upper)}"></label>
       <label class="prep-check"><input type="checkbox" data-flow-param="keep_missing" ${p.keep_missing?'checked':''}>Keep rows with missing values</label>`
       :`<label class="wf-field">Keep rows containing<input class="input" data-flow-param="value" value="${esc(p.value)}"></label>`);
 }
 if(['Drop missing rows','Rename column','Convert numeric','Trim whitespace'].includes(kind))return select('column','Column',fields,p.column||fields[0])+(kind==='Rename column'?`<label class="wf-field">New column name<input class="input" data-flow-param="value" value="${esc(p.value)}"></label>`:'');
 if(kind==='Sample rows')return number('rows','Number of records (seed 42)',100);
 if(kind==='PCA')return number('components','Number of PCA inputs',2,1,50);
 if(kind==='Select features')return number('k','Maximum inputs · training-only F-test',10,1,100);
 if(kind==='Discretize')return select('strategy','Training-only binning',[['quantile','Quantile'],['uniform','Uniform']],p.strategy||'quantile')+number('bins','Number of bins',5,2,20);
 return null;
}
function flowClusterSettings(kind,p,numeric){
 const number=(key,label,value,step='1')=>`<label class="wf-field">${label}<input class="input" type="number" step="${step}" data-flow-param="${key}" value="${p[key]??value}"></label>`;
 return `<p class="hint">Exploratory numeric clustering. Missing values are median-filled and inputs scaled. The workspace outcome is excluded by default; choose inputs below.</p>`+(['DBSCAN','OPTICS'].includes(kind)?number('eps','Neighbourhood radius',.5,'.05')+number('min_samples','Minimum nearby records',5):kind==='Mean Shift'?'':number('clusters','Number of groups',3))+`<div class="wf-column-checks">${numeric.map(c=>`<label><input type="checkbox" data-flow-column="${esc(c)}" ${(p.columns||numeric.filter(c=>c!==state.target)).includes(c)?'checked':''}>${esc(c)}</label>`).join('')}</div>`;
}
document.addEventListener('click',e=>{const button=e.target.closest('[data-flow-source]');if(!button||button.disabled)return;cmd(button.dataset.flowSource==='file'?'flow_import':'flow_use_workspace',{id:button.dataset.flowSourceId});});

function flowFilterLibrary() {
  const library = document.querySelector('.wf-library');
  if (!library) return;
  const query = flowUI.search.trim();
  const steps = new Map(state.flow.catalog.map(step => [step.type, step]));
  let total = 0;
  for (const group of library.querySelectorAll('.wf-library-group')) {
    let matches = 0;
    for (const item of group.querySelectorAll('[data-flow-kind]')) {
      item.hidden = !flowSearchMatches(steps.get(item.dataset.flowKind), query);
      if (!item.hidden) matches++;
    }
    group.hidden = matches === 0;
    total += matches;
    const collapsed = !query && flowUI.collapsed.has(group.dataset.flowGroup);
    group.querySelector('.wf-library-items').hidden = collapsed;
    const header = group.querySelector('.wf-category');
    header.setAttribute('aria-expanded', String(!collapsed));
    header.querySelector('span').textContent = collapsed ? '+' : '−';
  }
  const status = library.querySelector('.wf-library-search-status');
  status.textContent = !query ? '' : total ? `${total} matching ${total === 1 ? 'step' : 'steps'}` : 'No matching steps in ML Studio. ';
  if (query && !total) {
    const link = document.createElement('button');
    link.type = 'button';
    link.className = 'text-link';
    link.dataset.page = 'toolkits';
    link.textContent = 'Browse Weka & Orange';
    status.append(link);
  }
}

document.addEventListener('input', event => {
  if (event.target.id !== 'wf-search') return;
  flowUI.search = event.target.value;
  flowFilterLibrary();
});
const libraryFlowRender=render;render=function(){libraryFlowRender();if(view.page==='workflow')flowFilterLibrary();};

document.addEventListener('keydown', event => {
 if (view.page!=='workflow' || state.busy || !(event.ctrlKey||event.metaKey) || !event.target.closest('.wf-canvas')) return;
 const key=event.key.toLowerCase();
 if (key==='c' && flowGraph().nodes[flowUI.selected]) {
   const node=structuredClone(flowGraph().nodes[flowUI.selected]);
   if(node.type==='Dataset') node.params={};
   workflowClipboard=node;
   event.preventDefault();
 }
 if (key==='v' && workflowClipboard && Object.keys(flowGraph().nodes).length<60) {
   event.preventDefault();
   flowChange(graph=>{
     const id=String(Math.max(0,...Object.keys(graph.nodes).map(Number))+1);
     const node=structuredClone(workflowClipboard);
     node.position=node.position.map(value=>Math.min(10000,value+35));
     graph.nodes[id]=node;
     flowUI.selected=id;
     flowUI.inspector=true;
   });
   document.querySelector('.wf-canvas')?.focus();
 }
});

// Missing-value filling is an explicit action, even when auto-update is enabled.
document.addEventListener('click',e=>{const button=e.target.closest('[data-flow-impute]');if(!button||button.disabled||state.busy)return;view.graphHistory.push(structuredClone(flowGraph()));if(view.graphHistory.length>30)view.graphHistory.shift();cmd('flow_impute',{id:button.dataset.flowImpute});});
