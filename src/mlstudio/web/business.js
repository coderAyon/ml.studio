// Separate descriptive BI workspace; the ML workspace and its state stay available.
const businessUI={revision:null,edits:{},tabMode:null,returnPage:'data',trendPage:0,pendingMode:null,modeTimeout:null};
const businessNav=[['business','grid','Overview'],['business_setup','settings','Report setup'],['business_segments','layers','Segments & Pareto'],['business_trends','chart','Time trends'],['business_drivers','layers','Change drivers'],['business_pivot','table','Pivot table'],['business_scenario','brain','Targets & what-if'],['business_data','database','Drill-down'],['business_report','report','Reports & exports']];
const businessNavGroups=[['OVERVIEW',['business']],['ANALYZE',['business_setup','business_segments','business_trends','business_drivers','business_pivot','business_scenario']],['REPORTS',['business_data','business_report']]];
function bn(value){return value===null||value===undefined?'—':Number(value).toLocaleString(undefined,{maximumFractionDigits:3});}
function bfield(label,id,values,value,optional=true) {
  const options=values.map(item=>{
    const [key,text]=Array.isArray(item)?item:[item,item];
    return `<option value="${esc(key)}" ${key===value?'selected':''}>${esc(text)}</option>`;
  });
  return `<div class="form-field"><label for="biz-${id}">${esc(label)}</label><select id="biz-${id}" data-business-field="${id}">
    ${optional?'<option value="">Select a field</option>':''}${options.join('')}</select></div>`;
}
const businessSections = {
  business: {purpose:'Track the report metric and its main breakdowns.', action:'Calculate overview', keys:[]},
  business_setup: {purpose:'Choose the metric used throughout this report.', action:'Apply report settings', keys:['title','measure','aggregate','cost','customer']},
  business_segments: {purpose:'Rank groups and see their share of the total.', action:'Rank segments', keys:['dimension','top_n']},
  business_trends: {purpose:'Compare observed calendar periods.', action:'Calculate trend', keys:['date','grain','date_from','date_to']},
  business_drivers: {purpose:'Find which groups contributed to the change between two periods.', action:'Compare periods', keys:['driver_dimension','driver_date','driver_grain']},
  business_pivot: {purpose:'Cross-tabulate the report metric by two fields.', action:'Build pivot', keys:['pivot_row','pivot']},
  business_scenario: {purpose:'Compare the current metric with a target or a percentage change.', action:'Calculate scenario', keys:['target','scenario_percent']},
  business_data: {purpose:'Filter the report and inspect the matching source records.', action:'Apply filters', keys:['filters']},
  business_report: {purpose:'Save the report definition or export calculated results.', action:'Build report for export', keys:[]},
};
const businessDefaults = {title:'Business overview',aggregate:'count',measure:'',dimension:'',date:'',grain:'month',
  cost:'',customer:'',top_n:12,pivot:'',pivot_row:'',driver_dimension:'',driver_date:'',driver_grain:'month',
  date_from:'',date_to:'',target:null,scenario_percent:0,filters:[]};

function businessApplied() {
  const saved = state.business?.config || {};
  const c = {...businessDefaults,...saved};
  c.pivot_row = saved.pivot_row ?? (c.pivot ? c.dimension : '');
  c.driver_dimension = saved.driver_dimension ?? c.dimension;
  c.driver_date = saved.driver_date ?? c.date;
  c.driver_grain = saved.driver_grain ?? c.grain;
  // Cleaning can remove a configured field or change its type between report runs.
  const fields=new Map((state.dataset?.fields||[]).map(f=>[f.name,f.kind]));
  for (const key of ['measure','cost','customer','dimension','pivot_row','pivot','date','driver_date','driver_dimension']) {
    if (!fields.has(c[key])) c[key]='';
  }
  if (!c.measure || (c.aggregate!=='distinct' && fields.get(c.measure)!=='Numeric')) {
    c.aggregate='count'; c.measure='';
  }
  if (c.aggregate!=='sum' || fields.get(c.cost)!=='Numeric') c.cost='';
  for (const key of ['date','driver_date']) {
    if (!['Text / category','Date / time'].includes(fields.get(c[key]))) c[key]='';
  }
  if (!c.pivot_row) c.pivot='';
  c.filters=Array.isArray(c.filters)?c.filters:[];
  return c;
}

function incompatibleBusinessFilters(filters,fields) {
  const kinds=new Map(fields.map(f=>[f.name,f.kind]));
  return filters.filter(f=>!kinds.has(f.column)
    || (['gt','ge','lt','le'].includes(f.op)&&kinds.get(f.column)!=='Numeric'));
}

function businessDraft() {
  const applied = businessApplied(), revision = state.dataset?.revision_id;
  const savedKey = JSON.stringify(applied);
  const ownCommit = savedKey === businessUI.submitted;
  if (revision !== businessUI.revision || (savedKey !== businessUI.savedKey && !ownCommit)) {
    businessUI.filterEntry = {};
    businessUI.edits = {};
    businessUI.submitted = null;
  } else if (ownCommit) {
    for (const key of Object.keys(businessUI.edits)) {
      if (JSON.stringify(businessUI.edits[key]) === JSON.stringify(applied[key])) delete businessUI.edits[key];
    }
    businessUI.submitted = null;
  }
  businessUI.savedKey=savedKey;
  businessUI.revision=revision;
  return {...applied,...businessUI.edits};
}

function bbuild(keys=businessSections[view.page].keys) {
  if(state.busy||!state.dataset)return;
  const draft=businessDraft(),config=businessApplied();
  const required={
    business_setup:draft.aggregate==='count'?[]:['measure'],
    business_segments:(draft.dimension||!config.dimension)?['dimension']:[],
    business_trends:(draft.date||draft.date_from||draft.date_to||(!config.date&&!config.date_from&&!config.date_to))?['date']:[],
    business_drivers:(draft.driver_dimension||draft.driver_date||!config.driver_date)?['driver_dimension','driver_date']:[],
    business_pivot:(draft.pivot_row||draft.pivot||!config.pivot)?['pivot_row','pivot']:[],
  }[view.page]||[];
  const missing=required.find(key=>!draft[key]);
  if(missing){
    const field=document.getElementById('biz-'+missing);
    field.setCustomValidity('Choose a field to run this analysis.');
    field.reportValidity();field.setCustomValidity('');return;
  }
  for(const key of keys) config[key]=draft[key];
  if(incompatibleBusinessFilters(config.filters,state.dataset.fields).length) {
    toast('Review the unavailable filter fields in Drill-down.','error');return;
  }
  if(!config.date&&(config.date_from||config.date_to)) {
    toast('Choose a replacement date field or clear the date bounds in Time trends.','error');return;
  }
  const invalid=document.querySelector('.business-form input:invalid');
  if(invalid){invalid.reportValidity();return;}
  businessUI.submitted=JSON.stringify(config);
  businessUI.trendPage=0;
  cmd('business_run',{config});
}
function btable(value){return value?`<div class="table-scroll">${table({...value,index:value.data.map((_,i)=>i)},[],200)}</div>`:'';}
function btrendTable(trend){const rows=[...trend.table.data].reverse(),size=100,pages=Math.max(1,Math.ceil(rows.length/size));businessUI.trendPage=Math.max(0,Math.min(pages-1,businessUI.trendPage));const page=businessUI.trendPage,shown=rows.slice(page*size,(page+1)*size),value={columns:trend.table.columns,data:shown,index:shown.map((_,i)=>page*size+i)};return `${btable(value)}<div class="table-footer"><span>Newest periods first · page ${page+1} of ${pages}</span><div class="actions"><button class="button small" data-business-trend-page="newer" ${page===0?'disabled':''}>Newer</button><button class="button small" data-business-trend-page="older" ${page>=pages-1?'disabled':''}>Older</button></div></div>`;}
function bmetric(label,value,help=''){return `<div class="business-kpi"><span>${esc(label)}</span><strong>${bn(value)}</strong><small>${esc(help)}</small></div>`;}
function bbar(rows){
 const max=Math.max(...rows.map(r=>Math.abs(r[1]||0)),1),negative=rows.some(r=>r[1]<0);
 return `<div class="business-bars">${rows.map((r,i)=>`<button data-business-segment="${i}" class="business-bar" title="${esc(r[0])}: ${bn(r[1])}; ${r[2]} records. Click to filter the dashboard."><span>${esc(r[0])}</span><i style="${negative?'background-image:linear-gradient(90deg,transparent calc(50% - 1px),var(--border) 50%,transparent calc(50% + 1px))':''}"><em style="position:absolute;left:${negative?(r[1]<0?50-Math.abs(r[1]||0)/max*50:50):0}%;width:${Math.max(0,Math.abs(r[1]||0)/max*(negative?50:100))}%;${r[1]<0?'background:var(--red)':''}"></em></i><b>${bn(r[1])}</b></button>`).join('')}</div>`;
}
function btrend(trend){
 const rows=trend.table.data,valid=rows.map((r,i)=>[i,r[1]]).filter(r=>r[1]!==null);
 if(!valid.length)return '<p class="hint">No defined period values. Review date parsing and missing measurements.</p>';
 const values=valid.map(r=>r[1]),lo=trend.percent?0:Math.min(...values),hi=trend.percent?100:Math.max(...values),span=hi-lo||1;
 const positions=trend.positions||rows.map((_,i)=>i),start=positions[0],duration=positions.at(-1)-start||1;const x=i=>45+(positions[i]-start)/duration*660,y=v=>225-(v-lo)/span*185;
 // Separate segments at undefined periods; never interpolate missing measures as zero.
 const paths=[];let path='';rows.forEach((r,i)=>{if(r[1]===null){if(path)paths.push(path);path='';}else path+=(path?'L':'M')+x(i)+','+y(r[1])+' ';});if(path)paths.push(path);
 return `<svg class="business-trend" viewBox="0 0 750 290" role="img" aria-label="${esc(trend.note)}"><defs><linearGradient id="business-line-fill" x1="0" y1="0" x2="0" y2="1"><stop stop-color="#8256df" stop-opacity=".22"/><stop offset="1" stop-color="#8256df" stop-opacity="0"/></linearGradient></defs>${[0,.5,1].map(t=>`<line x1="45" x2="710" y1="${225-t*185}" y2="${225-t*185}" stroke="var(--border)"/><text x="40" y="${229-t*185}" text-anchor="end" fill="currentColor" font-size="10">${bn(lo+t*span)}</text>`).join('')}${paths.map(p=>`<path d="${p}" fill="none" stroke="var(--purple)" stroke-width="3"/>`).join('')}${valid.length<=120?valid.map(([i,v])=>`<circle cx="${x(i)}" cy="${y(v)}" r="4" fill="var(--purple)"><title>${esc(rows[i][0])}: ${bn(v)} · ${rows[i][2]} records</title></circle>`).join(''):''}<text x="45" y="260" fill="currentColor" font-size="11">${esc(rows[0][0])}</text><text x="710" y="260" text-anchor="end" fill="currentColor" font-size="11">${esc(rows.at(-1)[0])}</text></svg>`;
}
function businessAction(label, primary=true) {
  return `<button type="button" class="button ${primary?'primary':''}" data-business-build ${state.busy?'disabled':''}>${esc(label)}</button>`;
}
function businessInput(key,label,value,type='text',attrs='') {
  return `<div class="form-field"><label for="biz-${key}">${label}</label>
    <input id="biz-${key}" data-business-field="${key}" type="${type}" ${attrs} value="${esc(value??'')}"></div>`;
}
function businessPanel(heading,content,actions='') {
  return `<section class="panel"><div class="panel-head"><h2>${heading}</h2>${actions}</div><div class="panel-body">${content}</div></section>`;
}
function businessFilterBuilder(c,fields) {
  const entry=businessUI.filterEntry||{},col=fields.find(f=>f.name===entry.column)||fields[0];
  const ops=[['eq','Equals'],['ne','Does not equal'],['contains','Contains text']];
  if(col?.kind==='Numeric')ops.push(['gt','Greater than'],['ge','At least'],['lt','Less than'],['le','At most']);
  ops.push(['missing','Is missing'],['present','Has a value']);
  const op=ops.some(([key])=>key===entry.op)?entry.op:'eq';
  const filters=c.filters||[];
  return `<div class="business-filter-builder">${bfield('Field','filter-column',fields.map(f=>f.name),col?.name,false)}
    ${bfield('Condition','filter-op',ops,op,false)}
    ${['missing','present'].includes(op)?'':`<div class="form-field"><label for="biz-filter-value">Value</label><input id="biz-filter-value" value="${esc(entry.value??'')}"></div>`}
    <button type="button" class="button" data-business-add-filter>Add condition</button></div>
    <div class="business-chips">${filters.map((f,i)=>`<button data-business-remove-filter="${i}" aria-label="Remove condition ${i+1}">${esc(f.column)} ${esc(f.op)} ${esc(f.value??'')} ×</button>`).join('')}
    ${filters.length?'<button class="text-link" data-business-clear-filters>Clear conditions</button>':''}</div>`;
}
function businessControls(page,c,fields) {
  const all=fields.map(f=>f.name),numeric=fields.filter(f=>f.kind==='Numeric').map(f=>f.name);
  const dates=fields.filter(f=>['Text / category','Date / time'].includes(f.kind)).map(f=>f.name);
  const grains=['day','week','month','quarter','year'];
  switch(page) {
    case 'business_setup': {
      const measureChoices=['count','distinct'].includes(c.aggregate)?all:numeric;
      return businessInput('title','Report title',c.title,'text','maxlength="160"')
        +bfield('Calculation','aggregate',[['count','Count records'],['sum','Sum'],['mean','Mean'],['median','Median'],['min','Minimum'],['max','Maximum'],['distinct','Count distinct values']],c.aggregate,false)
        +`<div ${c.aggregate==='count'?'hidden':''}>${bfield('Measure','measure',measureChoices,c.measure)}</div>`
        +`<div ${c.aggregate!=='sum'?'hidden':''}>${bfield('Cost for profit calculation','cost',numeric,c.cost)}</div>`
        +bfield('Customer or entity ID','customer',all,c.customer);
    }
    case 'business_segments':
      return bfield('Group by','dimension',all,c.dimension)
        +businessInput('top_n','Groups to show',c.top_n,'number','min="1" max="30"');
    case 'business_trends':
      return bfield('Date field','date',dates,c.date)+bfield('Time interval','grain',grains,c.grain,false)
        +businessInput('date_from','Report start date (UTC)',c.date_from,'date')
        +businessInput('date_to','Report end date (UTC)',c.date_to,'date');
    case 'business_drivers':
      return bfield('Compare groups by','driver_dimension',all,c.driver_dimension)
        +bfield('Comparison date','driver_date',dates,c.driver_date)
        +bfield('Comparison interval','driver_grain',grains,c.driver_grain,false);
    case 'business_pivot':
      return bfield('Rows','pivot_row',all,c.pivot_row)+bfield('Column headings','pivot',all,c.pivot);
    case 'business_scenario':
      return businessInput('target','Target value',c.target,'number','step="any"')
        +businessInput('scenario_percent','What-if change (%)',c.scenario_percent,'number','step="any" min="-100" max="1000"');
    case 'business_data': return businessFilterBuilder(c,fields);
    default: return '';
  }
}
function businessMetricCards(r) {
  const c=r.config;
  return bmetric(c.aggregate==='count'?'Record count':c.measure,r.metric.value,c.aggregate)
    +(c.aggregate!=='count'?bmetric('Matching records',r.filtered_rows):'')
    +(c.customer?bmetric('Distinct entities',r.distinct_customers,c.customer):'')
    +(r.finance?bmetric('Profit',r.finance.profit,`${num(r.finance.paired_rows)} paired rows`):'');
}
function businessOverview(r) {
  if(!r)return workspaceCover('Build your first report',businessAction('Calculate overview')+
    pageButton('Choose report metric','settings','business_setup'),
    {description:'Start with a record count or choose the measure you want to track.'});
  return `<div class="business-kpis overview-kpis">${businessMetricCards(r)}</div><div class="business-grid">`
    +businessPanel('Segment contribution',(r.segments?bbar(r.segments.table.data):'')+pageButton(r.segments?'Explore segments':'Choose a grouping field','layers','business_segments'))
    +businessPanel('Period trend',(r.trend?btrend(r.trend):'')+pageButton(r.trend?'Explore time periods':'Choose a date field','chart','business_trends'))
    +`</div><section class="business-health"><b>Data checks</b><span>${num(r.quality.missing_cells)} missing cells</span><span>${num(r.quality.duplicate_extras)} repeated rows</span><span>${num(r.metric.infinite_rows)} infinite measure values</span>${pageButton('Review data','filter','preprocessing')}</section>`;
}
function businessExports(r) {
  const choices=[['html','Offline HTML report',true],['summary','KPI CSV',true],['segments','Segment CSV',r?.segments],
    ['trend','Time trend CSV',r?.trend],['drivers','Change drivers CSV',r?.drivers?.status==='ready'],['pivot','Pivot CSV',r?.pivot],['data','Filtered records CSV',true]];
  const d=state.dataset;
  return businessPanel('Report files',`<div class="actions">${d?button('Open report definition','folder','business_definition_open',false,state.busy):button('Open project','folder','open',false,state.busy)}
    ${button('Save report definition','folder','business_definition_save',false,!r||state.busy)}${button('Save project','folder','save',false,!d||state.busy)}</div>`)
    +businessPanel('Export results',`${r||!d?'':`<div class="actions">${businessAction('Build report for export')}</div>`}<div class="business-export-grid">
      ${choices.map(([key,label,available])=>`<button class="button" data-business-export="${key}" ${r&&available&&!state.busy?'':'disabled'}>${icon('download')}${label}</button>`).join('')}</div>
      ${r?`<details><summary>Calculation notes</summary>${r.notes.map(n=>`<p>${esc(n)}</p>`).join('')}</details>`:''}`);
}
function businessOutput(page,r) {
  const c=r.config;
  switch(page) {
    case 'business_setup':
      return businessPanel('Calculated metric',`<div class="business-kpis">${businessMetricCards(r)}
        ${r.finance?bmetric('Profit margin',r.finance.margin_percent,'% on paired rows'):''}</div>`);
    case 'business_segments': {
      const groups=r.segments;if(!groups)return '';
      return businessPanel('Ranked segments',bbar(groups.table.data)+`<p class="hint">${num(groups.shown)} of ${num(groups.total_groups)} groups. Select a bar to filter the report.</p>`
        +(groups.pareto_available?`<h3>Cumulative contribution</h3>${btrend({table:{data:groups.table.data.map(row=>[row[0],row[4],row[2]])},percent:true,note:'Cumulative share of the total across all groups'})}`:'<p class="hint">Shares require a positive total across nonnegative groups, using Sum or Count.</p>')
        +btable(groups.table)+`<details><summary>Share calculation</summary><p>${esc(groups.note)}</p></details>`);
    }
    case 'business_trends': {
      const t=r.trend;if(!t)return '';
      return businessPanel('Observed periods', btrend(t)+bmetric('Change from previous observed period',t.change_percent,'%')
        +`<p class="hint">${num(t.invalid_dates)} missing or invalid dates excluded.</p>`+btrendTable(t)
        +`<details><summary>Calendar buckets</summary><p>${esc(t.note)}</p></details>`);
    }
    case 'business_drivers': {
      const v=r.drivers;
      if(v?.status!=='ready')return v?`<p class="business-section-note">${esc(v.note)}</p>`:'';
      return businessPanel(`${esc(v.previous_period)} → ${esc(v.current_period)}`,`<div class="business-driver-stats">${bmetric('Net change',v.net_change)}
        ${bmetric('Measure coverage',r.quality.measure_coverage_percent,'%')}</div>${btable(v.table)}
        <details><summary>Contribution calculation</summary><p>${esc(v.note)}</p></details>`,
        '<button class="button" data-business-export="drivers">Export drivers CSV</button>');
    }
    case 'business_pivot':
      return r.pivot?businessPanel(`${esc(c.pivot_row)} by ${esc(c.pivot)}`,btable(r.pivot)+`<details><summary>Reading empty cells</summary><p>Absent combinations have a count of zero. Other calculations show missing when the combination has no records.</p></details>`):'';
    case 'business_scenario':
      return businessPanel('Scenario results',`<div class="business-kpis">${bmetric('Current value',r.metric.value)}
        ${bmetric('Target gap',r.target.gap)}${bmetric('Target attainment',r.target.attainment_percent,'%')}
        ${bmetric('Scenario value',r.scenario.value,`${bn(r.scenario.percent)}% change`)}</div><p class="hint">Arithmetic projection at the entered rate.</p>`
        +(r.finance?bmetric('Profit margin',r.finance.margin_percent,'% on paired rows'):''));
    case 'business_data':
      return businessPanel('Matching source records',r.filtered_rows
        ? `<p class="hint">${num(r.detail.data.length)} of ${num(r.filtered_rows)} rows shown · first ${num(r.detail.columns.length-1)} source columns</p>`+btable(r.detail)
        : '<p class="hint">No records match the applied filters.</p>',
        '<button class="button" data-business-export="data">Export all matching rows</button>');
  }
  return '';
}
function renderBusiness() {
  const page=view.page,section=businessSections[page],d=state.dataset,r=state.business?.result;
  const name=businessNav.find(([id])=>id===page)?.[2]||'Business analysis';
  const importButton=button('Import dataset','upload','import',false,state.busy);
  const heading=page==='business'&&r?.config.title?r.config.title:name;
  const actions=(page==='business'&&r?businessAction('Refresh overview',false):'')+((page==='business'||!d)?importButton:'');
  const header=title(esc(heading),section.purpose,actions);
  if(!d&&page==='business')return title('Business overview','')+workspaceCover('Start a business report',
    button('Import dataset','upload','import',true,state.busy)+button('Open project','folder','open',false,state.busy),
    {description:'Open your sales, operations or customer data to calculate your first metric.'});
  if(!d&&page==='business_report')return header+businessExports(null);
  const draft=businessDraft(),applied=businessApplied();
  const metric=applied.aggregate==='count'?'Record count':`${applied.aggregate} · ${applied.measure}`;
  const relation={eq:'=',ne:'≠',gt:'>',ge:'≥',lt:'<',le:'≤',contains:'contains',missing:'is missing',present:'has a value'};
  const condition=f=>[f.column,relation[f.op],...(['missing','present'].includes(f.op)?[]:[f.value])].join(' ');
  const conditions=applied.filters.map(condition);
  const unavailable=d?incompatibleBusinessFilters(applied.filters,d.fields):[];
  const context=d?`<div class="business-context"><strong>${esc(d.name)}</strong><span>${num(r?.filtered_rows??d.rows)} ${r?'matching records':'records'}</span>
    ${page==='business_setup'||(page==='business'&&!r)?'':`<button class="text-link" data-page="business_setup">${esc(metric)} ${icon('settings')}</button>`}
    ${conditions.length===1?`<button class="text-link" data-page="business_data">${icon('filter')}${esc(conditions[0])}</button>`:
      conditions.length?`<details><summary>${num(conditions.length)} applied filters</summary><ul>${conditions.map(s=>'<li>'+esc(s)+'</li>').join('')}</ul></details>`:''}
    ${applied.date_from||applied.date_to?`<span>${esc(applied.date_from||'Start')} – ${esc(applied.date_to||'Present')} (UTC)</span>`:''}
    ${unavailable.length?`<span data-business-incompatible role="status">Review filter fields in Drill-down · ${[...new Set(unavailable.map(f=>f.column))].map(esc).join(', ')}</span>`:''}</div>`:'';
  if(page==='business')return header+context+businessOverview(r);
  if(page==='business_report')return header+context+businessExports(r);
  const headings={business_setup:'Report metric',business_segments:'Segment ranking',business_trends:'Time axis',
    business_drivers:'Change attribution',business_pivot:'Pivot axes',business_scenario:'Scenario assumptions',business_data:'Report row filters'};
  const help=page==='business_trends'?'<small>Date bounds filter the whole report.</small>':page==='business_data'?'<small>All conditions apply across the report.</small>':'';
  const dirty=section.keys.some(k=>JSON.stringify(draft[k])!==JSON.stringify(applied[k]));
  const controls=businessControls(page,draft,d?.fields||[]);
  const editor=businessPanel(headings[page],`<fieldset class="business-editor" aria-label="${headings[page]}" ${d?'':'disabled'}>
    <div class="${page==='business_data'?'business-drill-filters':'business-form'}">${controls}</div>
    <div class="business-apply">${businessAction(section.action)}${d?help:'<small>Import a dataset to use these fields.</small>'}<small data-business-dirty role="status">${dirty?'Unapplied changes':''}</small></div></fieldset>`);
  const output = r ? businessOutput(page,r) : '';
  return header+context+(output ? `<div class="business-analysis-layout">${editor}<div class="business-analysis-result">${output}</div></div>` : editor);
}
for(const [id] of businessNav)window.studioPages[id]=renderBusiness;
const mlRenderNav=renderNav;renderNav=function(){
 if(!state?.business?.enabled)return mlRenderNav();
 document.querySelector('#navigation').innerHTML=businessNavGroups.map(([heading,pages])=>{const items=businessNav.filter(([page])=>pages.includes(page));return `<section class="nav-group" aria-label="${heading}"><div class="nav-group-heading">${heading}</div>${items.map(([page,ic,label])=>`<button class="nav-item ${view.page===page?'active':''}" data-page="${page}" ${view.page===page?'aria-current="page"':''}>${icon(ic)}<span>${label}</span></button>`).join('')}</section>`;}).join('')+`<div class="business-shared-links"><div class="nav-group-heading">DATA TOOLS</div>${pageButton('Dataset','database','data')}${pageButton('Prepare data','filter','preprocessing')}${pageButton('Charts & questions','chart','dataset_visuals')}${pageButton('Workflow','flow','workflow')}</div>`;
};
const businessBaseRender=render;render=function(){
 if(state?.business){const enabled=state.business.enabled;if(businessUI.tabMode!==enabled){if(enabled){if(!view.page.startsWith('business'))businessUI.returnPage=view.page;view.page='business';}else if(view.page.startsWith('business'))view.page=businessUI.returnPage;businessUI.tabMode=enabled;}}
 if(businessUI.pendingMode!==null&&state?.business?.enabled===businessUI.pendingMode){businessUI.pendingMode=null;clearTimeout(businessUI.modeTimeout);}
 businessBaseRender();if(!state)return;
 const sidebar=document.querySelector('.sidebar'),brand=sidebar.querySelector('.brand');let mode=sidebar.querySelector('.workspace-mode');
 if(!mode){mode=document.createElement('section');mode.className='workspace-mode';}
 mode.innerHTML=`<div class="workspace-mode-heading"><strong>Choose a workspace</strong></div><div class="workspace-mode-options" role="group" aria-label="Choose workspace mode"><button data-workspace-mode="ml" aria-pressed="${!state.business.enabled}" aria-label="Machine learning workspace" title="Train and evaluate predictive models" ${businessUI.pendingMode!==null?'disabled':''}>${icon('brain')}<span class="workspace-mode-copy"><strong>Machine learning</strong></span></button><button data-workspace-mode="business" aria-pressed="${state.business.enabled}" aria-label="Business analysis workspace" title="Explore KPIs, segments, and trends" ${businessUI.pendingMode!==null?'disabled':''}>${icon('chart')}<span class="workspace-mode-copy"><strong>Business analysis</strong></span></button></div>`;
 mode.classList.toggle('is-switching',businessUI.pendingMode!==null);
 brand.after(mode);
 document.body.classList.toggle('business-mode',!!state.business.enabled);
 if(view.page.startsWith('business'))document.querySelector('#breadcrumb-current').textContent=businessNav.find(n=>n[0]===view.page)?.[2]||'Business analysis';
};
document.addEventListener('click',e=>{
 const mode=e.target.closest('[data-workspace-mode]');if(mode){const enabled=mode.dataset.workspaceMode==='business';if(enabled===!!state?.business?.enabled||businessUI.pendingMode!==null)return;clearTimeout(businessUI.modeTimeout);businessUI.pendingMode=enabled;render();businessUI.modeTimeout=setTimeout(()=>{if(businessUI.pendingMode===enabled){businessUI.pendingMode=null;render();toast('The workspace mode did not change. Please try again.','error');}},10000);cmd('business_mode',{enabled});return;}
 if(e.target.closest('[data-business-build]'))return bbuild();
 if(e.target.closest('[data-business-add-filter]')){
   const filters=businessDraft().filters||[];
   const column=document.getElementById('biz-filter-column').value,op=document.getElementById('biz-filter-op').value;
   const value=document.getElementById('biz-filter-value')?.value??'';
   if(filters.some(f=>f.column===column&&f.op===op&&(['missing','present'].includes(op)||String(f.value??'')===value))) {
     return toast('This condition is already in the report.','error');
   }
   if(filters.length>=8)return toast('Use at most eight filters.','error');
   businessUI.edits.filters=[...filters,{column,op,value}];
   businessUI.filterEntry={column,op};render();return;
 }
 const remove=e.target.closest('[data-business-remove-filter]');
 if(remove){businessUI.edits.filters=businessDraft().filters.filter((_,i)=>i!==Number(remove.dataset.businessRemoveFilter));render();return;}
 if(e.target.closest('[data-business-clear-filters]')){businessUI.edits.filters=[];render();return;}
 const trendPage=e.target.closest('[data-business-trend-page]');
 if(trendPage){businessUI.trendPage=Math.max(0,businessUI.trendPage+(trendPage.dataset.businessTrendPage==='older'?1:-1));render();return;}
 const segment=e.target.closest('[data-business-segment]');
 if(segment){
   const r=state.business.result,label=r.segments.table.data[Number(segment.dataset.businessSegment)][0];
   const filters=r.config.filters.filter(f=>f.column!==r.config.dimension);
   if(filters.length>=8)return toast('Remove a report filter before filtering by this segment.','error');
   // Cross-filter the displayed result. An unfinished Drill-down draft stays private to its editor.
   const config={...r.config,filters:[...filters,{column:r.config.dimension,op:label===r.segments.missing_label?'missing':'eq',value:label}]};
   businessUI.submitted=JSON.stringify({...businessApplied(),...config});
   cmd('business_run',{config});return;
 }
 const exp=e.target.closest('[data-business-export]');if(exp)cmd('business_export',{kind:exp.dataset.businessExport});
});
function businessEditField(event) {
  const el=event.target,key=el.dataset.businessField;
  if(el.id==='biz-filter-value'){
    businessUI.filterEntry={...businessUI.filterEntry,value:el.value};return;
  }
  if(!key)return;
  const draft=businessDraft();
  if(key.startsWith('filter-')){
    if(event.type!=='change')return;
    const entry=businessUI.filterEntry||{};
    if(key==='filter-column')businessUI.filterEntry={column:el.value,op:'eq',value:''};
    else businessUI.filterEntry={...entry,op:el.value};
    render();document.getElementById(el.id)?.focus({preventScroll:true});return;
  }
  const value=el.type==='number'?(el.value===''?null:el.valueAsNumber):el.value;
  businessUI.edits[key]=value;
  if(key==='aggregate'&&event.type==='change'){
    if(value!=='sum')businessUI.edits.cost='';
    const numeric=state.dataset.fields.some(f=>f.name===draft.measure&&f.kind==='Numeric');
    if(value==='count'||(value!=='distinct'&&!numeric))businessUI.edits.measure='';
    render();document.getElementById(el.id)?.focus({preventScroll:true});return;
  }
  const status=document.querySelector('[data-business-dirty]');
  if(status){const applied=businessApplied();status.textContent=businessSections[view.page].keys.some(k=>Object.hasOwn(businessUI.edits,k)&&JSON.stringify(businessUI.edits[k])!==JSON.stringify(applied[k]))?'Unapplied changes':'';}
}
document.addEventListener('input',businessEditField);
document.addEventListener('change',businessEditField);
