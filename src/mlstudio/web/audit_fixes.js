// All task selectors consult the backend registry. Extra controls stay optional.
researchAlgorithms=function(){return state.algorithms.filter(a=>state.regression_algorithms.includes(a)===(state.research.config.task==='regression'));};
Object.assign(researchVariants,{baseline:'Saved preparation plan',mean:'Saved plan + mean filling',unscaled:'Saved plan without scaling',indicator:'Saved plan + missing flags'});
const auditUI={pending:null,parameters:{},tune:'',compare:null,predict:{encoding:'utf-8-sig',decimal:'.',delimiter:null,header:true}};
function preparationDirty(){return !!state.dataset&&prepUI.source===state.dataset.source&&!!prepUI.draft&&JSON.stringify(prepUI.draft)!==JSON.stringify(state.preprocessing.preparation);}
const auditNavigate=navigate;
navigate=function(page){if(view.page==='preprocessing'&&page!=='preprocessing'&&preparationDirty()){auditUI.pending={page,plan:structuredClone(prepUI.draft)};toast('Saving preparation before continuing…');return cmd('training_preparation',prepUI.draft);}return auditNavigate(page);};
studioUI.navigate=navigate;
const auditRender=render;
render=function(){auditRender();if(auditUI.pending&&JSON.stringify(state.preprocessing.preparation)===JSON.stringify(auditUI.pending.plan)){const page=auditUI.pending.page;auditUI.pending=null;auditNavigate(page);}};
document.addEventListener('change',e=>{
 if(!e.target.closest('.prep-training')) return;
 const label=document.getElementById('prep-save-state');
 if(label)label.textContent=preparationDirty()?'Unsaved changes':'Saved';
});
const auditModels=renderModels;
renderModels=function(){const t=document.createElement('template');t.innerHTML=auditModels();if(!state.dataset||minimalModel.task==='clustering')return t.innerHTML;const a=minimalChosenAlgorithm(),spec=state.parameter_specs[a]||{},chosen=auditUI.parameters[a]||{};
 const host=t.content.querySelector('#minimal-advanced .help-body');if(host)host.insertAdjacentHTML('beforeend',`<details class="help-details"><summary>Model settings & small parameter search</summary><div class="help-body"><div class="prep-settings-grid">${Object.entries(spec).map(([key,s])=>`<div class="form-field"><label for="model-param-${key}">${esc(s.label || key)}</label><input class="input" id="model-param-${key}" data-model-param="${key}" data-model-algorithm="${esc(a)}" type="number" min="${s.min}" max="${s.max}" step="${s.integer?'1':'any'}" value="${chosen[key]??s.default??''}" placeholder="${s.default===null?'Unlimited':'Default'}"></div>`).join('')||'<p>No editable settings for this method.</p>'}</div><label>Parameter search <select id="model-tune" ${state.searchable_algorithms.includes(a)?'':'disabled'}>${[['','Off'],['grid','Grid search'],['random','Randomized search']].map(([mode,label])=>`<option value="${mode}" ${auditUI.tune===mode?'selected':''}>${label}</option>`).join('')}</select></label><p class="hint">Search tests one parameter using three folds within the training split.</p></div></details>`);
 const compare=t.content.querySelector('[data-action=simple_compare]');if(compare){const methods=minimalAlgorithms(minimalModel.task);if(!auditUI.compare||auditUI.compare.some(x=>!methods.includes(x)))auditUI.compare=minimalModel.task==='regression'?['Ridge','Decision Tree Regressor','Random Forest Regressor']:['Logistic Regression','Decision Tree','Random Forest'];compare.textContent='Compare selected methods';compare.insertAdjacentHTML('beforebegin',`<div class="feature-choices">${methods.map(a=>`<label><input type="checkbox" data-compare-method="${esc(a)}" ${auditUI.compare.includes(a)?'checked':''}>${esc(a)}</label>`).join('')}</div><p class="hint">Choose 1–6 methods. Same saved preparation and split; each method uses its default parameters. Single-model settings/search apply only to Train.</p>`);}
 return t.innerHTML;
};
const auditPredictions=renderPredictions;
renderPredictions=function(){let html=auditPredictions();html=html.replace('Models currently remain available for this application session only.','Save the complete fitted pipeline, then reopen it for predictions.');return html+`<section class="panel"><div class="panel-body"><div class="actions">${button('Save trained model','download','save_model',true,!state.model||state.busy)}${button('Open trained model','folder','load_model',false,state.busy)}</div>${state.model?`<details class="help-details"><summary>Prediction CSV import settings</summary><div class="help-body"><div class="prep-settings-grid">${dvField('Encoding','prediction-encoding',`<select id="prediction-encoding">${options(['utf-8-sig','cp1252','latin-1','utf-16'],auditUI.predict.encoding)}</select>`)}<div class="form-field"><label>Decimal separator</label><select id="prediction-decimal">${options(['.',','],auditUI.predict.decimal)}</select></div><div class="form-field"><label>Delimiter</label><select id="prediction-delimiter">${[['','Auto'],[',','Comma'],[';','Semicolon'],['\t','Tab'],['|','Pipe']].map(([v,l])=>`<option value="${esc(v)}" ${(auditUI.predict.delimiter||'')===v?'selected':''}>${l}</option>`).join('')}</select></div></div><p class="hint">Prediction CSV needs a header and the model’s expected input columns. These settings affect the new CSV only.</p>${button('Choose CSV & predict with these settings','play','predict_configured',true,state.busy)}</div></details>`:''}</div></section>`;};
const auditLast=minimalLastModel;minimalLastModel=function(){const result=state.model;return auditLast()+`<div class="actions">${button('Save trained model','download','save_model',false,state.busy)}${pageButton('Open model / predict','arrow','predictions')}</div>`+(result?.metadata?.tuning?`<p class="hint">Training-only 3-fold search: ${esc(JSON.stringify(result.metadata.tuning.best_parameters))}. Holdout was not used to select parameters.</p>`:'');};
const auditAction=doAction;
doAction=function(action){
 if(['simple_train','simple_compare'].includes(action)){
  const {kept,problem}=modelInputSelection();
  if (problem) return toast(problem,'error');
  const allow_exploratory_cleaning=Boolean(state.dataset.exploratory_preprocessing);
  if(allow_exploratory_cleaning&&!confirm('You applied preprocessing to the full dataset before the train/test split. Training can continue for exploration, but the holdout score may be optimistic because test rows influenced the preprocessing. Continue?'))return;
  const algorithm=minimalChosenAlgorithm();
  return cmd(action,{target:minimalModel.target,task:minimalModel.task,algorithm,test_size:easy.testSize,
   features:kept.map(field=>field.name),parameters:auditUI.parameters[algorithm]||{},
   tune:state.searchable_algorithms.includes(algorithm)?(auditUI.tune||false):false,
   algorithms:auditUI.compare,allow_exploratory_cleaning});
 }
 if(action==='predict_configured')return cmd(action,{import:auditUI.predict});
 return auditAction(action);
};
document.addEventListener('change',e=>{const p=e.target.dataset.modelParam,a=e.target.dataset.modelAlgorithm;if(p){auditUI.parameters[a]??={};if(e.target.value==='')delete auditUI.parameters[a][p];else auditUI.parameters[a][p]=Number(e.target.value);}if(e.target.id==='model-tune')auditUI.tune=e.target.value;if(e.target.hasAttribute('data-compare-method'))auditUI.compare=Array.from(document.querySelectorAll('[data-compare-method]:checked')).map(x=>x.dataset.compareMethod);if(e.target.id.startsWith('prediction-'))auditUI.predict[e.target.id.slice(11)]=e.target.value||null;});
const auditVisuals=renderDatasetVisuals;
function scatterCoordinate(value,low,high) {
 return Number.isFinite(high-low)?(value-low)/(high-low):(value/2-low/2)/(high/2-low/2);
}
function scatterAt(low,high,fraction) {
 return low*(1-fraction)+high*fraction;
}
function linkedScatterGraphic(result) {
 const plot=result.interactive, config=result.config;
 const [xmin,xmax]=plot.axes.x.limits, [ymin,ymax]=plot.axes.y.limits;
 const selected=new Set(result.selection?.positions||[]), flagged=new Set(plot.flagged_positions);
 const colors={purple:'#8966dc',blue:'#5b91d6',teal:'#299e91',orange:'#d79445'};
 const grid=path=>config.grid===false?'':`<path d="${path}"/>`;
 const xTicks=plot.axes.x.ticks.map(([value,label])=>{
   const x=50+scatterCoordinate(value,xmin,xmax)*620;
   return `${grid(`M${x} 20V350`)}<text x="${x}" y="371" text-anchor="middle">${esc(label)}</text>`;
 }).join('');
 const yTicks=plot.axes.y.ticks.map(([value,label])=>{
   const y=350-scatterCoordinate(value,ymin,ymax)*330;
   return `${grid(`M50 ${y}H670`)}<text x="40" y="${y+4}" text-anchor="end">${esc(label)}</text>`;
 }).join('');
 const dots=plot.points.map(([pos,x,y])=>{
   const mark=selected.has(pos)?'selected':flagged.has(pos)?'flagged':'';
   return `<circle class="${mark}" cx="${50+scatterCoordinate(x,xmin,xmax)*620}" cy="${350-scatterCoordinate(y,ymin,ymax)*330}"
     r="${Math.max(2,Math.sqrt(config.point_size??22)/2)}" fill="${colors[config.color]||colors.purple}" fill-opacity="${config.opacity??.65}">
     <title>${flagged.has(pos)?'Flagged · ':''}Row ${pos+1} · ${esc(plot.columns[0])} = ${x}, ${esc(plot.columns[1])} = ${y}</title></circle>`;
 }).join('');
 const axisLabel=(label,limit)=>`<title>${esc(label)}</title>${esc(label.length>limit?label.slice(0,limit-1)+'…':label)}`;
 return `<svg id="linked-scatter" viewBox="-48 0 748 406" role="img" aria-label="${esc(result.title)}. Drag a rectangle to select rows."
   data-xmin="${xmin}" data-xmax="${xmax}" data-ymin="${ymin}" data-ymax="${ymax}">
   <rect class="dv-scatter-paper" x="49" y="19" width="622" height="332" rx="6"/>
   <g class="dv-scatter-tick">${xTicks}${yTicks}
     <text x="50" y="13">${esc(plot.axes.y.offset)}</text>
     <text x="670" y="395" text-anchor="end">${esc(plot.axes.x.offset)}</text></g>
   <path class="dv-scatter-axis" d="M50 20V350H670"/>${dots}
   <g class="dv-scatter-label"><text x="360" y="398" text-anchor="middle">${axisLabel(config.xlabel||plot.columns[0],70)}</text>
   <text transform="translate(-31 185) rotate(-90)" text-anchor="middle">${axisLabel(config.ylabel||plot.columns[1],42)}</text></g>
   <rect id="scatter-brush" fill="var(--purple)" fill-opacity=".14" stroke="var(--accent)" stroke-width="1.5" pointer-events="none"/></svg>`;
}
renderDatasetVisuals=function(){
 const t=document.createElement('template');
 t.innerHTML=auditVisuals();
 const r=state.dataset_visuals,plot=r?.interactive;
 if(!plot?.axes||!plot.points.length)return t.innerHTML;
 const host=t.content.querySelector('.dv-plot');
 host.innerHTML=linkedScatterGraphic(r)+`<p class="hint">Drag over points to select records. ${esc(plot.note)}</p>`;
 const panel=document.createElement('section');
 panel.className='panel';
 panel.innerHTML=`<div class="panel-body"><h2>Selected records · ${r.selection?.count||0}</h2>${r.selection?`<div class="table-scroll">${table(r.selection.preview,[],100)}</div><div class="actions">${button('Export selected CSV','download','dataset_visual_selection_export',false,!r.selection.count)}${button('Use selected records · reversible','filter','dataset_visual_selection_apply',false,!r.selection.count)}</div>`:'<p>Select a region on the scatterplot to inspect its rows.</p>'}</div>`;
 host.closest('.dv-stage').after(panel);
 return t.innerHTML;
};
window.studioPages.dataset_visuals=renderDatasetVisuals;
let brushStart=null;
function brushPoint(e,svg){const p=new DOMPoint(e.clientX,e.clientY).matrixTransform(svg.getScreenCTM().inverse());return {x:Math.max(50,Math.min(670,p.x)),y:Math.max(20,Math.min(350,p.y))};}
document.addEventListener('pointerdown',e=>{const svg=e.target.closest('#linked-scatter');if(!svg)return;e.preventDefault();brushStart=brushPoint(e,svg);svg.setPointerCapture(e.pointerId);});
document.addEventListener('pointermove',e=>{const svg=e.target.closest('#linked-scatter');if(!svg||!brushStart)return;const p=brushPoint(e,svg),rect=svg.querySelector('#scatter-brush');for(const [k,v] of Object.entries({x:Math.min(p.x,brushStart.x),y:Math.min(p.y,brushStart.y),width:Math.abs(p.x-brushStart.x),height:Math.abs(p.y-brushStart.y)}))rect.setAttribute(k,v);});
document.addEventListener('pointerup',e=>{const svg=e.target.closest('#linked-scatter');if(!svg||!brushStart)return;const p=brushPoint(e,svg),s=brushStart;brushStart=null;const d=svg.dataset,xx=v=>scatterAt(Number(d.xmin),Number(d.xmax),(v-50)/620),yy=v=>scatterAt(Number(d.ymin),Number(d.ymax),(350-v)/330);cmd('dataset_visual_select',{xmin:xx(Math.min(s.x,p.x)),xmax:xx(Math.max(s.x,p.x)),ymin:yy(Math.max(s.y,p.y)),ymax:yy(Math.min(s.y,p.y))});});
document.addEventListener('pointercancel',()=>brushStart=null);
const auditWorkflow=renderWorkflow;
renderWorkflow=function(){const t=document.createElement('template');t.innerHTML=auditWorkflow();const library=t.content.querySelector('.node-library');if(library){library.insertAdjacentHTML('beforeend',`<div class="library-category">PREPARE & EVALUATE</div>${['Prepare training','Compare models'].map(kind=>`<div class="library-node" draggable="true" role="button" tabindex="0" data-kind="${kind}">${icon(kind==='Prepare training'?'filter':'layers')}${kind}</div>`).join('')}<p class="hint">Prepare training validates your saved plan. Statistics are fitted later inside each model’s training split. Compare models runs three starting methods on the same split.</p>`);}t.content.querySelectorAll('.workflow-node').forEach(node=>{const kind=state.workflow.nodes[node.dataset.node]?.type;if(['Prepare training','Compare models'].includes(kind)){const small=node.querySelector('small');if(small)small.textContent=kind==='Prepare training'?'Saved training-only plan':'Three shared-split methods';}});return t.innerHTML;};
document.addEventListener('click',e=>{const n=e.target.closest('.library-node');if(n&&['Prepare training','Compare models'].includes(n.dataset.kind)){e.stopImmediatePropagation();easyAddNode(n.dataset.kind);}},true);
const auditAddNode=easyAddNode;easyAddNode=function(kind){const selected=state.workflow.nodes[view.selectedNode];if(!selected||['Train model','Compare models'].includes(selected.type))view.selectedNode=Object.entries(state.workflow.nodes).filter(([,n])=>!['Train model','Compare models'].includes(n.type)).at(-1)?.[0]||null;return auditAddNode(kind);};
const auditConnect=easyConnectNode;easyConnectNode=function(id){if(!view.connecting&&state.workflow.nodes[id]?.type==='Compare models')return toast('Comparison is a result step. Start a connection from data or preparation.','error');return auditConnect(id);};
