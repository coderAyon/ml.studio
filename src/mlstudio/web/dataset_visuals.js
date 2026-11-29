// Direct chart exploration below My dataset. Question-driven charts remain available separately.
const datasetVisual={key:'',autoKey:'',kind:'scatter',x:'',y:'',group:'',columns:[],statistic:'count',bins:20,
 correlation:'pearson',outlier_method:'iqr',box_scale:'independent',show_outliers:true,color:'purple',opacity:.65,point_size:22,grid:true,
 title:'',xlabel:'',ylabel:'',orientation:'vertical',top_n:20,order:'descending',expanded:false,rowsOpen:false,moreCharts:false,settingsOpen:false};
const dvKinds=[['scatter','Scatterplot','Two measurements together'],['histogram','Histogram','How values are distributed'],['box','Boxplot','Spread and unusual values'],['bar','Bar chart','Compare categories'],['missing','Missing values','See where blanks occur'],['correlation','Correlation','How measurements vary together'],['line','Line chart','Track a measurement in row order'],['area','Area chart','Fill the series to zero'],['density','Density plot','See the estimated density'],['violin','Violin plot','See mirrored density and median'],['pca','PCA projection','Project measurements to two components']];
minimalNavigation.splice(minimalNavigation.findIndex(([id])=>id==='data')+1,0,['dataset_visuals','chart','Dataset visuals']);
studentPages.dataset_visuals=['See your dataset visually','Choose a chart, select your columns and explore the patterns.'];
studentGuide.dataset_visuals={goal:'Explore patterns without changing the data',steps:['Choose a chart and the measurements you want to compare.','Use Missingness map to see blank cells; its summary counts every active row.','Click Update chart after changing a setting, then save the chart or table.'],tip:'Flagged values are unusual under a rule, not proven errors. Correlation describes association; it does not prove cause and effect.'};
function dvSync() {
 const d=state.dataset;
 if (!d) return;
 const key=d.revision_id||d.source+'|'+d.version;
 if (datasetVisual.key===key) return;
 const numeric=d.fields.filter(f=>f.kind==='Numeric').map(f=>f.name);
 Object.assign(datasetVisual,{key,autoKey:'',kind:numeric.length>1?'scatter':numeric.length?'histogram':'bar',
   x:numeric[0]||'',y:numeric[1]||numeric[0]||'',group:d.fields.find(f=>f.kind!=='Numeric')?.name||d.fields[0]?.name||'',
   columns:numeric.slice(0,5),statistic:'count',title:'',xlabel:'',ylabel:'',expanded:false,rowsOpen:false});
}
function dvConfig(){const v=datasetVisual;return {kind:v.kind,columns:v.kind==='scatter'?[v.x,v.y]:['histogram','line','area','density','violin'].includes(v.kind)?[v.x]:v.kind==='bar'?(v.statistic==='count'?[]:[v.x]):v.columns,group:v.group,statistic:v.statistic,bins:v.bins,correlation:v.correlation,box_scale:v.box_scale,outlier_method:v.kind==='box'?'iqr':v.outlier_method,show_outliers:v.show_outliers,color:v.color,opacity:v.opacity,point_size:v.point_size,grid:v.grid,title:v.title,xlabel:v.xlabel,ylabel:v.ylabel,orientation:v.orientation,top_n:v.top_n,order:v.order};}
function dvField(label,id,control){return `<div class="form-field"><label for="dv-${id}">${label}</label>${control}</div>`;}
function dvSelect(id,items,value){return `<select id="dv-${id}">${items.map(item=>{const [key,label]=Array.isArray(item)?item:[item,item];return `<option value="${esc(key)}" ${key===value?'selected':''}>${esc(label)}</option>`;}).join('')}</select>`;}
function dvDraw(){datasetVisual.autoKey=datasetVisual.key;cmd('dataset_visual_chart',dvConfig());}
function dvKindIcon(kind) {
 return `<svg class="dv-kind-icon" viewBox="0 0 24 24" aria-hidden="true"><use href="chart-glyphs.svg#${kind}"></use></svg>`;
}
function dvSettingsMatch(applied) {
 return Object.entries(dvConfig()).every(([key,value]) => JSON.stringify(applied[key]) === JSON.stringify(value));
}
function dvChartChoices(numericCount){
 const common=dvKinds.slice(0,5),extra=dvKinds.slice(5);
 const renderChoice=([kind,label,help])=>{
   const active=datasetVisual.kind===kind;
   const required=['scatter','correlation','pca'].includes(kind)?2:['bar','missing'].includes(kind)?0:1;
   const unavailable=numericCount<required;
   return `<button type="button" class="${active?'active':''}" data-dv-kind="${kind}" aria-pressed="${active}" title="${unavailable?`Requires ${required} numeric column${required===1?'':'s'}`:help}" ${unavailable?'disabled':''}>${dvKindIcon(kind)}<b>${label}</b></button>`;
 };
 const selected=extra.find(([kind])=>kind===datasetVisual.kind);
 return `<div class="dv-chart-tabs" role="group" aria-label="Dataset chart types"><div class="dv-chart-choices">${common.map(renderChoice).join('')}</div>
   <details class="dv-more-charts" ${datasetVisual.moreCharts?'open':''}><summary>More charts${selected?` · ${selected[1]}`:''}</summary>
   <div class="dv-chart-choices">${extra.map(renderChoice).join('')}</div></details></div>`;
}
function renderDatasetVisuals(){let html=title('See your dataset visually','Choose a chart, select your columns and explore the patterns.');if(!state.dataset)return html+noData();dvSync();const d=state.dataset,v=datasetVisual,result=state.dataset_visuals,numeric=d.fields.filter(f=>f.kind==='Numeric').map(f=>f.name),names=d.fields.map(f=>f.name),multi=['box','correlation','missing','pca'].includes(v.kind),disabled=state.busy||(v.kind!=='bar'&&v.kind!=='missing'&&!numeric.length)||(v.kind==='missing'&&!names.length);
 html+=`<section class="dv-library" aria-label="Chart gallery">${dvChartChoices(numeric.length)}</section>
 <div class="dv-stage"><section class="panel dv-workspace" aria-label="Chart settings">
 <h2 class="dv-settings-heading">${icon('settings')}Chart settings</h2>
 <button type="button" class="dv-settings-toggle" aria-controls="dv-options" aria-expanded="${v.settingsOpen}">${icon('settings')}Chart settings ${icon('chevron')}</button>
 <div class="panel-body" id="dv-options"><div class="dv-controls">
 ${v.kind==='scatter'?dvField('Horizontal axis (X)','x',dvSelect('x',numeric,v.x))+dvField('Vertical axis (Y)','y',dvSelect('y',numeric,v.y)):['histogram','line','area','density','violin'].includes(v.kind)?dvField('Numeric measurement','x',dvSelect('x',numeric,v.x)):v.kind==='bar'?dvField('Group / category','group',dvSelect('group',names,v.group))+dvField('What to compare','statistic',dvSelect('statistic',[['count','Number of records'],['mean','Average measurement'],['median','Median measurement'],['sum','Total measurement'],['min','Minimum'],['max','Maximum']],v.statistic))+(v.statistic!=='count'?dvField('Numeric measurement','x',dvSelect('x',numeric.filter(c=>c!==v.group),v.x)):''):v.kind==='missing'?dvField('Columns to inspect','multi','<p class="dv-field-help">Choose 1–40 columns. The map samples up to 300 evenly spaced rows; the counts below use every active row.</p>'):dvField('Measurements','multi','<p class="dv-field-help">Choose '+(v.kind==='correlation'?'2–20':'1–20')+' numeric columns below.</p>')}
 ${v.kind==='histogram'?dvField('Number of bins','bins',`<input id="dv-bins" class="input" type="number" min="2" max="100" value="${v.bins}">`):''}
 ${v.kind==='correlation'?dvField('Correlation method','correlation',dvSelect('correlation',[['pearson','Pearson · linear relationship'],['spearman','Spearman · ranked relationship'],['kendall','Kendall · rank agreement']],v.correlation)):''}
 ${v.kind!=='bar'&&v.kind!=='missing'?dvField('Flag unusual values with','outlier_method',dvSelect('outlier_method',v.kind==='box'?[['iqr','IQR · boxplot rule']]:[['iqr','IQR · outside typical spread'],['zscore','Z-score · more than 3 standard deviations']],v.kind==='box'?'iqr':v.outlier_method)):''}
 ${v.kind==='box'?dvField('Value scale','box_scale',dvSelect('box_scale',[['independent','Independent per measurement · clearer distributions'],['shared','Shared scale · compare absolute values']],v.box_scale)):''}
 </div>${multi?`<div class="dv-measurements">${(v.kind==='missing'?names:numeric).map(c=>`<label><input type="checkbox" data-dv-column="${esc(c)}" ${v.columns.includes(c)?'checked':''} ${v.kind==='missing'&&!v.columns.includes(c)&&v.columns.length>=40?'disabled':''}>${esc(c)}</label>`).join('')}</div>${v.kind==='missing'?`<p class="hint">${v.columns.length} of 40 columns selected. Uncheck a column before choosing another.</p>`:''}`:''}
 <div class="dv-primary-actions">${v.kind==='missing'?'<span class="hint">Rose marks missing cells. Lavender marks present cells.</span>':v.kind==='correlation'?'<span class="hint">Correlations use every finite pair.</span>':v.kind!=='bar'?`<label><input type="checkbox" id="dv-show_outliers" ${v.show_outliers?'checked':''}>${v.kind==='box'?'Show unusual-value points':'Show outlier markings'}</label>`:''}</div>
 ${v.kind==='missing'?`<details class="help-details dv-customize"><summary>Map title</summary><div class="help-body">${dvField('Chart title','title',`<input id="dv-title" class="input" maxlength="160" value="${esc(v.title)}" placeholder="Missing-value map">`)}<p class="hint">The map uses a fixed present/missing color key so the meaning stays consistent.</p></div></details>`:`<details class="help-details dv-customize"><summary>Appearance & labels</summary><div class="help-body"><div class="dv-custom-grid">${[['title','Chart title'],['xlabel','X axis label'],['ylabel','Y axis label']].map(([id,label])=>dvField(label,id,`<input id="dv-${id}" class="input" maxlength="160" value="${esc(v[id])}" placeholder="Automatic">`)).join('')}${dvField('Color','color',dvSelect('color',[['purple','Soft purple'],['blue','Blue'],['teal','Teal'],['orange','Orange']],v.color))}${dvField('Point size (scatter)','point_size',`<input class="input" id="dv-point_size" type="number" min="5" max="100" value="${v.point_size}">`)}${dvField('Opacity','opacity',`<input class="input" id="dv-opacity" type="number" min="0.1" max="1" step="0.05" value="${v.opacity}">`)}${v.kind==='bar'?dvField('Bar direction','orientation',dvSelect('orientation',[['vertical','Vertical'],['horizontal','Horizontal']],v.orientation))+dvField('Category order','order',dvSelect('order',[['descending','Largest first'],['ascending','Smallest first'],['original','Observed order']],v.order))+dvField('Maximum categories shown','top_n',`<input id="dv-top_n" class="input" type="number" min="1" max="30" value="${v.top_n}">`):''}</div><label><input type="checkbox" id="dv-grid" ${v.grid?'checked':''}>Show grid lines (except heatmap)</label><p class="hint">Scatter/histogram/bar use the selected color and opacity. Correlation uses a fixed −1 to +1 diverging color scale so signs remain comparable. Boxplot geometry uses the 1.5 × IQR rule. Click Update chart to apply settings.</p></div></details>`}${button('Update chart','chart','dv_draw',true,disabled||(v.kind==='missing'&&v.columns.length>40))}</div></section>`;
 if(!result)return html+`<section class="panel dv-placeholder">${dvKindIcon(v.kind)}<h2>${state.busy?'Drawing chart…':'Chart preview'}</h2><p>${state.busy?'':'Choose your measurements in Chart settings and click Update chart.'}</p></section></div>`;
 const current=dvSettingsMatch(result.config);
 html+=`<section class="panel dv-result ${v.expanded?'dv-expanded':''}"><div class="panel-head"><div><h2>${esc(result.title)}</h2><p>${current?'Current chart settings':'Settings changed · Update chart'}</p></div><div class="actions">${result.outliers.count?button('Inspect flagged rows','search','dv_rows'):''}${button(v.expanded?'Close expanded view':'Expand chart',v.expanded?'close':'fit','dv_expand')}</div></div><div class="dv-plot"><img src="${result.chart}" alt="${esc(result.title)} calculated from the active dataset"></div>${result.kind==='box'&&result.config.box_scale!=='shared'?'<p class="hint dv-scale-note">Each measurement has its own scale for readability. Red edge markers count off-scale outliers; open Outlier detection below for exact rows and values.</p>':''}<div class="dv-result-bottom"><div class="dv-observations">${result.insights.slice(0,4).map(i=>`<p>${esc(i)}</p>`).join('')}</div><div class="actions">${button('Save PNG','download','dv_png')}${button('Save SVG','download','dv_svg')}${button('Table CSV','download','dv_csv')}</div></div></section>`;
 html+='</div>';
 if(result.kind!=='bar'&&result.kind!=='missing')html+=`<details class="panel dv-outlier-rows" ${v.rowsOpen?'open':''}><summary><span>${icon('search')}Outlier detection · ${num(result.outliers.count)} flagged rows</span><span>${result.outliers.method==='iqr'?'1.5 × IQR':'Absolute Z-score > 3'}</span></summary><div class="panel-body"><p>${esc(result.outliers.note)}</p><p class="hint">Flagging does not remove records. Correlations still use all finite pairs. ${result.kind==='scatter'?'Scatter flags a row if either axis is unusual; it is not a multivariate anomaly model.':''}</p><div class="table-scroll">${table(result.outliers.preview,[],50)}</div><div class="dv-rule-cards">${result.outliers.fields.map(f=>`<div><b>${esc(f.column)}</b><p>${num(f.outlier_count)} flagged · ${num(f.finite_count)} finite values</p><small>Below ${insightNumber(f.lower)} or above ${insightNumber(f.upper)}</small></div>`).join('')}</div><div class="actions">${button('Export all flagged rows CSV','download','dv_outliers')}</div></div></details>`;
 if(result.pairs)html+=`<section class="panel dv-correlation-pairs"><div class="panel-head"><div><h2>Compare measurement relationships</h2><p>Sorted by absolute coefficient. A negative sign means values tend to move in opposite directions.</p></div>${button('Export pairs CSV','download','dv_correlation_pairs')}</div><div class="table-scroll">${table(result.pairs,[],190)}</div></section>`;
 html+=`<details class="panel dv-calculations" ${result.kind==='missing'?'open':''}><summary>${result.kind==='missing'?'Exact missing-value count by column':'Chart numbers, pair counts & calculation details'}</summary><div class="panel-body"><p>${esc(result.protocol)}</p><div class="table-scroll">${table(result.table,[],100)}</div>${result.support?`<h3>${result.kind==='correlation'?'Finite row count behind each coefficient':'Group sizes and values used'}</h3><div class="table-scroll">${table(result.support,[],100)}</div>`:''}</div></details>`;
 return html;
}
window.studioPages={...window.studioPages,dataset_visuals:renderDatasetVisuals};
const dvAction=doAction;doAction=function(action){if(action==='dv_draw')return dvDraw();if(action==='dv_expand'){datasetVisual.expanded=!datasetVisual.expanded;render();return;}if(action==='dv_rows'){datasetVisual.rowsOpen=true;render();document.querySelector('.dv-outlier-rows')?.scrollIntoView({block:'start'});return;}if(action.startsWith('dv_')&&['png','svg','csv','outliers','correlation_pairs'].includes(action.slice(3)))return cmd('dataset_visual_export',{format:action.slice(3)});return dvAction(action);};
document.addEventListener('click',e=>{
 const settings=e.target.closest('.dv-settings-toggle');
 if (settings) {
   datasetVisual.settingsOpen=!datasetVisual.settingsOpen;
   settings.setAttribute('aria-expanded',String(datasetVisual.settingsOpen));
   return;
 }
 const tab=e.target.closest('[data-dv-kind]');if(!tab||tab.disabled||state.busy)return;
 const v=datasetVisual,kind=tab.dataset.dvKind;
 const fields=state.dataset.fields,numeric=fields.filter(f=>f.kind==='Numeric').map(f=>f.name);
 if(kind==='missing'&&v.kind!=='missing')v.columns=fields.map(f=>f.name).slice(0,24);
 if(['box','correlation','pca'].includes(kind)){
   const eligible=v.columns.filter(c=>numeric.includes(c)).slice(0,20);
   v.columns=eligible.length>=(kind==='box'?1:2)?eligible:numeric.slice(0,5);
 }
 if(kind==='bar'&&v.statistic!=='count'){
   const measurements=numeric.filter(c=>c!==v.group);
   if(!measurements.length)v.statistic='count';
   else if(!measurements.includes(v.x))v.x=measurements[0];
 }else if(!numeric.includes(v.x))v.x=numeric[0]||'';
 if(kind==='scatter'&&(!numeric.includes(v.y)||v.y===v.x))v.y=numeric.find(c=>c!==v.x)||'';
 v.kind=kind;
 if(kind==='box')v.outlier_method='iqr';
 v.expanded=false;
 v.title=v.xlabel=v.ylabel='';
 render();dvDraw();
});
document.addEventListener('change',e=>{const v=datasetVisual;if(e.target.hasAttribute('data-dv-column')){v.columns=Array.from(document.querySelectorAll('[data-dv-column]:checked')).map(el=>el.dataset.dvColumn);render();return;}if(!e.target.id.startsWith('dv-'))return;const key=e.target.id.slice(3);if(['x','y','group','correlation','box_scale','outlier_method','color','orientation','order'].includes(key))v[key]=e.target.value;if(key==='statistic'){v.statistic=e.target.value;render();}if(['show_outliers','grid'].includes(key))v[key]=e.target.checked;});
document.addEventListener('input',e=>{if(!e.target.id.startsWith('dv-'))return;const key=e.target.id.slice(3);if(['title','xlabel','ylabel'].includes(key))datasetVisual[key]=e.target.value;if(['bins','point_size','top_n'].includes(key))datasetVisual[key]=Number(e.target.value);if(key==='opacity')datasetVisual.opacity=Number(e.target.value);});
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&datasetVisual.expanded){datasetVisual.expanded=false;render();}});
const dvRenderData=renderData;renderData=function(){const t=document.createElement('template');t.innerHTML=dvRenderData();if(state.dataset)t.content.querySelector('.page-title .actions')?.insertAdjacentHTML('afterbegin',pageButton('View dataset charts','chart','dataset_visuals'));return t.innerHTML;};
const dvRender=render;
let dvDrawScheduled=false;
function dvChartsActive() {
 return view.page==='dataset_visuals' && visualsHub.tab==='charts' && state?.dataset;
}
render=function(){
 dvRender();
 document.body.classList.toggle('dv-chart-expanded',Boolean(dvChartsActive()&&datasetVisual.expanded));
 if (!dvChartsActive()) return;
 dvSync();
 if (state.busy || dvDrawScheduled || datasetVisual.autoKey===datasetVisual.key) return;
 dvDrawScheduled=true;
 setTimeout(()=>{
   dvDrawScheduled=false;
   if (dvChartsActive() && !state.busy && datasetVisual.autoKey!==datasetVisual.key) dvDraw();
 },0);
};
document.addEventListener('change',e=>{if(!['dv-group','dv-statistic'].includes(e.target.id))return;const v=datasetVisual;if(e.target.id==='dv-group')v.group=e.target.value;else v.statistic=e.target.value;if(v.kind==='bar'&&v.statistic!=='count'){const numeric=state.dataset.fields.filter(f=>f.kind==='Numeric'&&f.name!==v.group).map(f=>f.name);if(!numeric.includes(v.x))v.x=numeric[0]||'';}if(e.target.id==='dv-group'&&v.kind==='bar')render();},true);
const dvRowsAction=doAction;doAction=function(action){if(action==='dv_rows'){datasetVisual.rowsOpen=true;render();const details=document.querySelector('.dv-outlier-rows');if(details){details.open=true;details.scrollIntoView({block:'start'});}return;}return dvRowsAction(action);};
document.addEventListener('toggle',e=>{if(e.target.matches?.('.dv-outlier-rows')&&e.target.isConnected)datasetVisual.rowsOpen=e.target.open;},true);
document.addEventListener('toggle',e=>{if(e.target.matches?.('.dv-more-charts')&&e.target.isConnected)datasetVisual.moreCharts=e.target.open;},true);
function dvMarkEdited() {
 if (view.page!=='dataset_visuals'||!state.dataset_visuals) return;
 const status=document.querySelector('.dv-result>.panel-head p');
 if (status) status.textContent=dvSettingsMatch(state.dataset_visuals.config)?'Current chart settings':'Settings changed · Update chart';
}
document.addEventListener('input',e=>{if(e.target.id.startsWith('dv-'))dvMarkEdited();});
document.addEventListener('change',e=>{if(e.target.id.startsWith('dv-')||e.target.hasAttribute('data-dv-column'))dvMarkEdited();});

// Interactive matrix reads exactly the same coefficient/pair tables as export.
const evidenceCharts=renderDatasetVisuals;
renderDatasetVisuals=function(){
 const t=document.createElement('template');t.innerHTML=evidenceCharts();const r=state.dataset_visuals;
 const host=t.content.querySelector('.dv-result');if(!r||!host)return t.innerHTML;
 const metrics=r.kind==='missing'?`<span><b>${num(r.missingness.total_missing)}</b> missing cells</span><span><b>${num(r.missingness.total_cells)}</b> cells checked</span><span><b>${num(r.missingness.sampled_rows)}</b> rows in map</span>`:
   `<span><b>${num(r.rows)}</b> active records</span>${r.kind==='bar'?'':`<span><b>${num(r.config.columns.length)}</b> measurement${r.config.columns.length===1?'':'s'}</span><span class="dv-flag-key"><i></i><b>${num(r.outliers.count)}</b> flagged rows</span>`}`;
 host.querySelector('.dv-plot').insertAdjacentHTML('beforebegin',`<div class="dv-evidence-strip">${metrics}</div>`);
 if(r.kind==='correlation'){
  const names=r.table.columns.slice(1),n=names.length,size=52,left=150,top=110;
  const cells=r.table.data.map((row,i)=>row.slice(1).map((v,j)=>{
   const strength=v===null?0:Math.abs(v),base=v<0?[40,124,168]:[150,68,180];
   const color=v===null?'#e8e3ef':`rgb(${base.map(c=>Math.round(250+(c-250)*strength)).join(',')})`;
   const count=r.support.data[i][j+1];
   return `<g role="img" aria-label="${esc(names[i])} and ${esc(names[j])}: ${v===null?'undefined':v.toFixed(3)}, ${count} finite pairs"><title>${esc(names[i])} × ${esc(names[j])}\n${v===null?'Undefined coefficient':r.config.correlation+': '+v.toFixed(4)}\n${num(count)} finite pairs · correlation is not causation</title><rect x="${left+j*size}" y="${top+i*size}" width="${size-2}" height="${size-2}" rx="6" fill="${color}"/>${n<=12?`<text x="${left+j*size+25}" y="${top+i*size+29}" text-anchor="middle" fill="${strength>.6?'white':'#49385e'}" font-size="12">${v===null?'—':v.toFixed(2)}</text>`:''}</g>`;
  }).join('')).join('');
  const labels=names.map((name,i)=>`<text x="${left-12}" y="${top+i*size+29}" text-anchor="end" fill="currentColor" font-size="11">${esc(name.length>22?name.slice(0,20)+'…':name)}</text><text transform="translate(${left+i*size+26},${top-12}) rotate(-35)" fill="currentColor" font-size="11">${esc(name.length>22?name.slice(0,20)+'…':name)}</text>`).join('');
  host.querySelector('.dv-plot').innerHTML=`<div class="dv-matrix-scroll"><svg style="max-width:${Math.min(860,left+n*size+20)}px" viewBox="0 0 ${left+n*size+20} ${top+n*size+24}" role="img" aria-label="${esc(r.title)}. Hover a cell for exact coefficient and pair count.">${labels}${cells}</svg></div><p class="dv-legend"><span style="color:#287ca8">● Negative</span><span>Near zero</span><span style="color:#9644b4">● Positive</span><small>Hover a cell for its finite pair count. — means undefined.</small></p>`;
 }
 return t.innerHTML;
};window.studioPages.dataset_visuals=renderDatasetVisuals;
