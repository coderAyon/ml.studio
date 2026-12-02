// One preparation workspace: select a finding, inspect evidence, then preview a change.
const defaultSmartCleanState = () => ({
  mixed_numeric_mode: 'extract',
  mixed_numeric_columns: null,
  text_case: 'title',
  text_columns: null,
  clear_missing_tokens: true,
  clear_stray_text_numbers: false,
  remove_duplicates: true,
  fill_numeric: 'median',
  fill_numeric_constant: '0',
  fill_category: 'most_frequent',
  fill_category_constant: 'Missing',
  cap_outliers: false,
  protect_target: false,
  compareLayout: 'side',
});
const prepUI={section:'issues',previewSection:'issues',filter:'all',findingsPage:0,source:'',operation:'Normalize feature',column:'',manual:{},bulkMethod:'median',draft:null,prepKey:'',smart:defaultSmartCleanState()};
function prepActiveNormalizations(){const stacks=new Map();for(const item of state.dataset?.transformations||[]){let settings={};try{settings=JSON.parse(item.value||'{}')}catch{}const columns=item.columns||[],col=columns[0];if(item.operation==='Normalize feature'&&col)stacks.set(col,[...(stacks.get(col)||[]),settings]);else if(item.operation==='De-normalize feature'&&col){const stack=stacks.get(col)||[];if(JSON.stringify(stack.at(-1))===JSON.stringify(settings))stack.pop();if(stack.length)stacks.set(col,stack);else stacks.delete(col);}else if(item.operation==='Rename column'&&col){const next=String(item.value||'').trim();if(stacks.has(col)&&next){const stack=stacks.get(col);stack.forEach(item=>item.column=next);stacks.set(next,stack);stacks.delete(col);}}else if(['Drop columns','Remove sparse feature','Remove constant feature','Discretize feature','One-hot encode','Convert to numeric','Clean mixed numeric','Standardize text case','Convert to text','Convert to datetime'].includes(item.operation))columns.forEach(name=>stacks.delete(name));}return [...stacks.entries()].map(([column,stack])=>({column,settings:stack.at(-1)}));}
const prepFilterGroups = {
  'Transform features': [
    ['Normalize feature', 'Normalize or standardize'], ['De-normalize feature', 'Reverse normalization'],
    ['Discretize feature', 'Discretize into bins'], ['One-hot encode', 'One-hot encode a category'],
    ['Clean mixed numeric', 'Clean mixed numbers & text'], ['Convert to numeric', 'Convert to number'],
    ['Convert to text', 'Convert to text'], ['Convert to datetime', 'Convert to date and time'],
  ],
  'Select rows and columns': [
    ['Filter numeric range', 'Filter rows by numeric range'], ['Filter rows', 'Filter rows by text'],
    ['Remove sparse feature', 'Remove sparse feature'], ['Remove constant feature', 'Remove constant feature'],
    ['Randomize rows', 'Shuffle rows'], ['Rename column', 'Rename a column'], ['Drop columns', 'Drop a column'],
  ],
  'Clean data': [
    ['Fill missing', 'Fill missing values'], ['Drop missing rows', 'Drop rows with missing values'],
    ['Remove duplicates', 'Remove duplicate rows'], ['Cap outliers (IQR)', 'Cap outliers by IQR'],
    ['Remove outlier rows (IQR)', 'Remove outlier rows by IQR'], ['Replace infinity with missing', 'Replace infinite values'],
    ['Standardize text case', 'Standardize text case & spaces'], ['Trim whitespace', 'Trim whitespace'], ['Lowercase labels', 'Lowercase labels'],
  ],
};

function prepOptions(items, selected) {
  return items.map(([key, label]) =>
    `<option value="${esc(key)}" ${String(key) === String(selected) ? 'selected' : ''}>${esc(label)}</option>`).join('');
}

function prepManualValueControls(field) {
  const op = prepUI.operation, draft = prepUI.manual;
  const select = (id, label, items, value) => `<label>${label}<select id="prep-${id}" data-manual-field="${id}">${prepOptions(items, draft[id] ?? value)}</select></label>`;
  const input = (id, label, type='text', attrs='', value='') => `<label>${label}<input class="input" id="prep-${id}" data-manual-field="${id}" type="${type}" ${attrs} value="${esc(draft[id] ?? value)}"></label>`;
  switch (op) {
    case 'Normalize feature':
      return select('normalize-method','Method',[['minmax','Min–Max (0–1)'],['standard','Standard (z-score)'],['robust','Robust (median and IQR)'],['maxabs','Maximum absolute value']],'minmax');
    case 'Discretize feature':
      return select('bin-method','Rule',[['quantile','Equal frequency'],['uniform','Equal width']],'quantile')
        + select('bin-count','Bins',[2,3,4,5,8,10,20].map(n=>[n,n]),5);
    case 'Remove sparse feature':
      return select('sparse-threshold','Minimum missing share',[[0.5,'50%'],[0.75,'75%'],[0.9,'90%'],[1,'100%']],0.5);
    case 'Randomize rows':
      return input('random-seed','Random seed','number','min="0" max="4294967295"',42);
    case 'Filter numeric range':
      return input('range-lower','At least','text','inputmode="decimal" placeholder="No lower bound"')
        + input('range-upper','At most','text','inputmode="decimal" placeholder="No upper bound"')
        + `<label class="prep-check"><input id="prep-range-missing" data-manual-field="range-missing" type="checkbox" ${draft['range-missing']?'checked':''}>Keep rows with missing values</label>`;
    case 'Fill missing': {
      const numeric = field?.kind === 'Numeric', boolean = field?.kind === 'Boolean';
      const methods = [...(numeric ? [['median','Median'],['mean','Mean']] : []), ['most_frequent','Most frequent (mode)'], ['constant','Constant']];
      const constant = boolean
        ? `<select id="prep-manual-fill-constant" data-manual-field="manual-fill-constant">${prepOptions([['true','True'],['false','False']],draft['manual-fill-constant'] ?? 'true')}</select>`
        : `<input id="prep-manual-fill-constant" data-manual-field="manual-fill-constant" class="input" type="${numeric?'number':'text'}" ${numeric?'step="any"':''} value="${esc(draft['manual-fill-constant'] ?? '')}">`;
      return select('manual-fill-method','Fill method',methods,methods[0][0])
        + `<label id="prep-manual-fill-constant-wrap" ${draft['manual-fill-method']==='constant'?'':'hidden'}>Replacement value${constant}</label>`;
    }
    case 'Clean mixed numeric':
      return select('mixed-mode','Mode',[['extract','Extract numbers & set text to Missing'],['coerce','Keep pure numbers only & clear stray text']],'extract');
    case 'Standardize text case':
      return select('case-mode','Letter case',[['title','Title Case (e.g. Rahim, Dhaka)'],['lower','lowercase (e.g. rahim, dhaka)'],['upper','UPPERCASE (e.g. RAHIM, DHAKA)'],['keep','Trim extra spaces only']],'title')
        + `<label class="prep-check"><input id="prep-case-placeholders" data-manual-field="case-placeholders" type="checkbox" ${draft['case-placeholders']?'checked':''}>Convert "N/A", "null", "?" to Missing</label>`;
    case 'Filter rows': return input('value','Text to keep');
    case 'Rename column': return input('value','New column name');
    default: return '';
  }
}

function renderPrepToolbox(d) {
  const normalized = prepActiveNormalizations();
  const numeric = d.fields.filter(f=>f.kind === 'Numeric');
  const text = d.fields.filter(f=>f.kind !== 'Numeric');
  const op = prepUI.operation;
  const protectedOps = ['Normalize feature','De-normalize feature','Discretize feature','One-hot encode','Remove sparse feature','Remove constant feature'];
  let fields = d.fields;
  if (op === 'De-normalize feature') fields = fields.filter(f=>normalized.some(n=>n.column===f.name));
  else if (['Normalize feature','Discretize feature','Filter numeric range','Cap outliers (IQR)','Remove outlier rows (IQR)'].includes(op)) fields = numeric;
  else if (op === 'One-hot encode') fields = text;
  if (protectedOps.includes(op)) fields = fields.filter(f=>f.name !== state.target);
  if (!fields.some(f=>f.name===prepUI.column)) prepUI.column = fields[0]?.name ?? '';
  const global = ['Randomize rows','Remove duplicates'].includes(op);
  const groups = Object.entries(prepFilterGroups).map(([name,items])=>`<optgroup label="${name}">${items.map(([key,label])=>
    `<option value="${esc(key)}" ${key===op?'selected':''} ${key==='De-normalize feature'&&!normalized.length?'disabled':''}>${esc(label)}</option>`).join('')}</optgroup>`).join('');
  const available = global || fields.length > 0;
  return `<section id="prep-filter-toolbox" class="panel prep-manual prep-toolbox"><div class="panel-head"><h2>Configure a filter</h2></div>
    <div class="panel-body"><div class="prep-settings-grid">
      <label>Filter<select id="prep-operation">${groups}</select></label>
      ${global?'':`<label>Column<select id="prep-column">${options(fields.map(f=>f.name),prepUI.column)}</select></label>`}
      ${prepManualValueControls(fields.find(f=>f.name===prepUI.column))}
    </div>${available?'':'<p class="hint">No eligible column for this filter.</p>'}
    ${button('Preview transformation','search','prep_manual_preview',true,state.busy||!available)}</div></section>`;
}
function prepTable(data,highlight=[],rowLabel='Active row',flaggedCells=null,changedCells=null,removedRows=null){
  if(!data)return '';
  const removed=new Set((removedRows||[]).map(Number));
  return `<div class="table-scroll prep-evidence-table"><table><thead><tr><th>${esc(rowLabel)}</th>${data.columns.map(c=>`<th>${esc(c)}</th>`).join('')}</tr></thead><tbody>${data.data.map((row,i)=>{
    const position=data.positions?.[i]??i+1;
    const isRemoved=removed.has(Number(position));
    const changedCols=changedCells?.[String(position)]||changedCells?.[position]||[];
    return `<tr class="${isRemoved?'prep-row-removed':''}"><td class="index" title="Retained index ${esc(data.index[i])}">${position}${isRemoved?'<span class="prep-removed-pill">Removed</span>':''}</td>${row.map((v,j)=>{
      const col=data.columns[j];
      const cellChanged=changedCols.includes(col);
      const cls=cellChanged?'prep-cell-changed':(highlight.includes(col)||flaggedCells?.[position]?.includes(col)?'prep-highlight':'');
      return `<td class="${cls}">${v===null?'<span class="null">Missing</span>':esc(v)}</td>`;
    }).join('')}</tr>`;
  }).join('')}</tbody></table></div>`;
}
function prepBounds(bounds){return bounds?.length?`<div class="prep-fences">${bounds.map(b=>`<div><b>${esc(b.column)} · IQR rule</b><p>Flagged below <strong>${insightNumber(b.lower)}</strong> or above <strong>${insightNumber(b.upper)}</strong></p><small>Q1 ${insightNumber(b.q1)} · Q3 ${insightNumber(b.q3)} · ${num(b.finite_count)} finite values · ${num(b.outlier_count)} flagged</small></div>`).join('')}</div>`:'';}
const prepFixedLabels={'Fill missing':'Filled missing values','Drop missing rows':'Removed rows with missing values','Cap outliers (IQR)':'Capped with IQR limits','Remove outlier rows (IQR)':'Removed IQR outliers','Remove duplicates':'Removed repeated rows','Trim whitespace':'Trimmed whitespace','Lowercase labels':'Standardized label case','Standardize text case':'Standardized text case & spaces','Clean mixed numeric':'Cleaned mixed numeric values','Replace infinity with missing':'Replaced infinite values','Convert to numeric':'Converted to numeric','Drop columns':'Removed empty or constant column','Transform measurement':'Normalized skewed distribution'};
function prepColumnScope(columns) {
  return columns.length > 1 ? `${num(columns.length)} columns` : columns[0] || 'Dataset-wide';
}
function prepFindingDisclosure(expanded) {
  return `aria-expanded="${expanded}"${expanded?' aria-controls="prep-issue-details"':''}`;
}
function prepFindingCard(issue, detail) {
  const expanded = detail?.id === issue.id;
  const summary = issue.title === 'Repeated rows' ? 'Exact matches across the full row' : prepColumnScope(issue.columns);
  const tone = {High:'red', Medium:'orange'}[issue.severity] || 'purple';
  return `<button type="button" class="prep-finding ${expanded?'active':''}" data-prep-issue="${esc(issue.id)}"
    ${prepFindingDisclosure(expanded)} ${state.busy?'disabled':''}><span><b>${esc(issue.title)}</b>
    <small>${esc(summary)}</small><small>${esc(issue.status)}</small></span><span class="tag ${tone}">${num(issue.count)}</span></button>`;
}
function prepCompletedCard(item){const title=item.title==='Potential outliers'?'Outliers':item.title;return `<div class="prep-finding prep-finding-complete" role="status"><span class="prep-finding-check" aria-label="Fixed">${icon('check')}</span><span><b>${esc(title)}</b><small>${esc(prepColumnScope(item.columns))}</small><small>Fixed · ${esc(prepFixedLabels[item.fixed_by]||item.fixed_by)}</small></span><span class="tag green">Done</span></div>`;}
function prepOutlierGroup(active,completed,detail,busy){
 const count=active.reduce((sum,item)=>sum+Number(item.count||0),0),first=active[0],selected=detail?.all_columns||active.some(item=>item.id===detail?.id);
 if(first)return `<button type="button" class="prep-finding prep-outlier-summary ${selected?'active':''}" data-prep-issue="${esc(first.id)}" data-prep-issue-scope="all-outliers" ${prepFindingDisclosure(Boolean(selected))} ${busy?'disabled':''}><span><b>Outliers</b><small>Flagged values across ${num(active.length)} ${active.length===1?'column':'columns'}</small>${completed.length?`<small>${completed.length} column fixes applied</small>`:''}</span><span class="tag purple">${num(count)}</span></button>`;
 if(completed.length)return `<div class="prep-finding prep-finding-complete prep-outlier-summary" role="status"><span class="prep-finding-check" aria-label="Fixed">${icon('check')}</span><span><b>Outliers</b><small>${completed.length} column fixes applied · ${esc(prepFixedLabels[completed[0].fixed_by]||completed[0].fixed_by)}</small></span><span class="tag green">Done</span></div>`;
 return '';
}
function prepMissingGroup(active,completed,detail,busy){
 const count=active.reduce((sum,item)=>sum+Number(item.count||0),0),first=active[0],selected=active.some(item=>item.id===detail?.id);
 if(first)return `<button type="button" class="prep-finding prep-missing-summary ${selected?'active':''}" data-prep-issue="${esc(first.id)}" ${prepFindingDisclosure(selected)} ${busy?'disabled':''}><span><b>Missing values</b><small>Empty cells across ${num(active.length)} ${active.length===1?'column':'columns'}</small>${completed.length?`<small>${completed.length} column fixes applied</small>`:''}</span><span class="tag orange">${num(count)}</span></button>`;
 if(completed.length)return `<div class="prep-finding prep-finding-complete prep-missing-summary" role="status"><span class="prep-finding-check" aria-label="Fixed">${icon('check')}</span><span><b>Missing values</b><small>${completed.length} column fixes applied</small></span><span class="tag green">Done</span></div>`;
 return '';
}
function openPrepareSection(section) {
  prepUI.section = section;
  if (view.page !== 'preprocessing') navigate('preprocessing');
  else render();
}
const prepSections = [['issues','Review issues','shield'],['clean','Smart clean','spark'],['filters','Transform data','filter'],['training','Training preparation','layers']];

function prepSmartOptionsPayload() {
  const sc = prepUI.smart;
  const payload = {
    mixed_numeric_mode: sc.mixed_numeric_mode,
    text_case: sc.text_case,
    clear_missing_tokens: Boolean(sc.clear_missing_tokens),
    clear_stray_text_numbers: Boolean(sc.clear_stray_text_numbers),
    remove_duplicates: Boolean(sc.remove_duplicates),
    fill_numeric: sc.fill_numeric,
    fill_numeric_constant: sc.fill_numeric_constant,
    fill_category: sc.fill_category,
    fill_category_constant: sc.fill_category_constant,
    cap_outliers: Boolean(sc.cap_outliers),
    protect_target: Boolean(sc.protect_target),
  };
  if (Array.isArray(sc.mixed_numeric_columns)) payload.mixed_numeric_columns = sc.mixed_numeric_columns;
  if (Array.isArray(sc.text_columns)) payload.text_columns = sc.text_columns;
  return payload;
}

function prepSmartColumns(d) {
  const sc = d.smart_clean || {};
  const detectedMixed = new Set((sc.mixed_numeric || []).map(item => item.column));
  const selectedMixed = Array.isArray(prepUI.smart.mixed_numeric_columns)
    ? prepUI.smart.mixed_numeric_columns.filter(c => d.fields.some(f => f.name === c))
    : [...detectedMixed];
  const mixedSet = prepUI.smart.mixed_numeric_mode !== 'skip' ? new Set(selectedMixed) : new Set();
  const candidateMixedCols = d.fields.filter(f => f.kind !== 'Numeric' && f.kind !== 'Boolean' && f.kind !== 'Date / time');
  const candidateTextCols = d.fields.filter(f => f.kind !== 'Numeric' && f.kind !== 'Boolean' && f.kind !== 'Date / time' && !mixedSet.has(f.name) && f.role_hint !== 'Likely date / time');
  const selectedText = Array.isArray(prepUI.smart.text_columns)
    ? prepUI.smart.text_columns.filter(c => candidateTextCols.some(f => f.name === c))
    : candidateTextCols.map(f => f.name);
  return { sc, detectedMixed, selectedMixed, candidateMixedCols, candidateTextCols, selectedText };
}

function renderSmartCleanPanel(d) {
  const s = prepUI.smart;
  const { sc, detectedMixed, selectedMixed, candidateMixedCols, candidateTextCols, selectedText } = prepSmartColumns(d);
  const detectedCaseMap = new Map((sc.text_case || []).map(item => [item.column, item]));
  const detectedMixedMap = new Map((sc.mixed_numeric || []).map(item => [item.column, item]));
  const totalMissing = Number(sc.missing_cells ?? d.missing_cells ?? 0) + Number(sc.placeholder_cells || 0);
  const mixedSample = (sc.mixed_numeric || [])[0];
  const caseSample = (sc.text_case || [])[0];

  const mixedPills = candidateMixedCols.length
    ? `<div class="prep-smart-col-list">${candidateMixedCols.map(f => {
        const meta = detectedMixedMap.get(f.name);
        const active = selectedMixed.includes(f.name);
        return `<label class="prep-smart-chip ${meta ? 'is-flagged' : ''}" title="${meta ? 'Samples: ' + esc((meta.samples || []).join(', ')) : esc(f.name)}">
          <input type="checkbox" data-prep-smart-col="mixed" value="${esc(f.name)}" ${active ? 'checked' : ''}>
          <span>${esc(f.name)}${meta ? `<small>${num(meta.numeric_count)} num · ${num(meta.text_count + meta.placeholder_count)} text</small>` : ''}</span>
        </label>`;
      }).join('')}</div>`
    : '<p class="hint">No text/mixed columns found for numeric conversion.</p>';

  const textPills = candidateTextCols.length
    ? `<div class="prep-smart-col-list">${candidateTextCols.map(f => {
        const meta = detectedCaseMap.get(f.name);
        const active = selectedText.includes(f.name);
        return `<label class="prep-smart-chip ${meta ? 'is-flagged' : ''}" title="${meta ? 'Samples: ' + esc((meta.samples || []).join(', ')) : esc(f.name)}">
          <input type="checkbox" data-prep-smart-col="text" value="${esc(f.name)}" ${active ? 'checked' : ''}>
          <span>${esc(f.name)}${meta ? `<small>${esc((meta.samples || []).slice(0, 2).join(', '))}</small>` : ''}</span>
        </label>`;
      }).join('')}</div>`
    : '<p class="hint">No text/name columns need formatting.</p>';

  return `<section class="panel prep-smart-panel">
    <div class="panel-head">
      <div><h2>Smart clean & Before/After</h2>
      <p>Clean mixed numbers & text, inconsistent upper/lower case, duplicate rows, and missing values in one step.</p></div>
    </div>
    <div class="panel-body">
      <div class="prep-smart-summary">
        <div class="${totalMissing ? 'is-warn' : ''}"><span>Missing / placeholders</span><b>${num(totalMissing)}</b></div>
        <div class="${sc.duplicate_rows ? 'is-warn' : ''}"><span>Duplicate rows</span><b>${num(sc.duplicate_rows || 0)}</b></div>
        <div class="${sc.mixed_numeric?.length ? 'is-warn' : ''}"><span>Mixed int & text cols</span><b>${num(sc.mixed_numeric?.length || 0)}</b><small>${mixedSample ? esc(mixedSample.column) : 'Clean'}</small></div>
        <div class="${sc.text_case?.length ? 'is-warn' : ''}"><span>Mixed case / spaces</span><b>${num(sc.text_case?.length || 0)}</b><small>${caseSample ? esc(caseSample.column) : 'Uniform'}</small></div>
      </div>

      <div class="prep-smart-section">
        <div class="prep-smart-section-head"><b>1. Mixed numbers & text (int + text)</b><span class="tag ${detectedMixed.size ? 'orange' : ''}">${num(selectedMixed.length)} selected</span></div>
        <label class="prep-smart-field">Action<select data-prep-smart-field="mixed_numeric_mode">${prepOptions([
          ['extract', 'Extract numbers (text → Missing)'],
          ['coerce', 'Keep pure numbers (text → Missing)'],
          ['skip', 'Skip mixed numeric conversion'],
        ], s.mixed_numeric_mode)}</select></label>
        ${s.mixed_numeric_mode === 'skip' ? '' : mixedPills}
        ${sc.stray_text_numbers?.length || s.clear_stray_text_numbers ? `<label class="prep-check prep-smart-check"><input type="checkbox" data-prep-smart-field="clear_stray_text_numbers" ${s.clear_stray_text_numbers ? 'checked' : ''}>Also clear stray pure numbers inside text/name columns (${esc((sc.stray_text_numbers || []).map(x => x.column).join(', ') || 'none')})</label>` : ''}
      </div>

      <div class="prep-smart-section">
        <div class="prep-smart-section-head"><b>2. Upper / lower case & whitespace</b><span class="tag ${sc.text_case?.length ? 'purple' : ''}">${num(selectedText.length)} selected</span></div>
        <label class="prep-smart-field">Text formatting<select data-prep-smart-field="text_case">${prepOptions([
          ['title', 'Title Case (Rahim, Dhaka)'],
          ['lower', 'lowercase (rahim, dhaka)'],
          ['upper', 'UPPERCASE (RAHIM, DHAKA)'],
          ['trim_only', 'Trim extra spaces only'],
          ['skip', 'Skip text formatting'],
        ], s.text_case)}</select></label>
        ${s.text_case === 'skip' ? '' : textPills}
        <label class="prep-check prep-smart-check"><input type="checkbox" data-prep-smart-field="clear_missing_tokens" ${s.clear_missing_tokens ? 'checked' : ''}>Convert "N/A", "null", "?", "-" and blank text into Missing</label>
      </div>

      <div class="prep-smart-section">
        <div class="prep-smart-section-head"><b>3. Duplicates & Missing values</b></div>
        <label class="prep-check prep-smart-check"><input type="checkbox" data-prep-smart-field="remove_duplicates" ${s.remove_duplicates ? 'checked' : ''}>Remove duplicate rows (runs after text & numeric normalization)</label>
        <div class="prep-smart-fill-grid">
          <label class="prep-smart-field">Numeric missing fill<select data-prep-smart-field="fill_numeric">${prepOptions([
            ['median', 'Median (recommended)'],
            ['mean', 'Mean (average)'],
            ['most_frequent', 'Most frequent'],
            ['constant', 'Constant value'],
            ['drop_rows', 'Drop rows with missing numbers'],
            ['skip', 'Leave numeric missing'],
          ], s.fill_numeric)}</select></label>
          <label class="prep-smart-field" ${s.fill_numeric === 'constant' ? '' : 'hidden'}>Numeric constant<input class="input" type="number" step="any" data-prep-smart-field="fill_numeric_constant" value="${esc(s.fill_numeric_constant)}"></label>
          <label class="prep-smart-field">Text / category missing fill<select data-prep-smart-field="fill_category">${prepOptions([
            ['most_frequent', 'Most frequent (or "Missing")'],
            ['constant', 'Constant label'],
            ['drop_rows', 'Drop rows with missing text'],
            ['skip', 'Leave text missing'],
          ], s.fill_category)}</select></label>
          <label class="prep-smart-field" ${s.fill_category === 'constant' ? '' : 'hidden'}>Category label<input class="input" type="text" data-prep-smart-field="fill_category_constant" value="${esc(s.fill_category_constant)}"></label>
        </div>
      </div>

      <div class="prep-smart-section prep-smart-extras">
        <label class="prep-check prep-smart-check"><input type="checkbox" data-prep-smart-field="cap_outliers" ${s.cap_outliers ? 'checked' : ''}>Cap extreme numeric outliers (1.5 × IQR)</label>
        ${state.target ? `<label class="prep-check prep-smart-check"><input type="checkbox" data-prep-smart-field="protect_target" ${s.protect_target ? 'checked' : ''}>Keep outcome column (${esc(state.target)}) unchanged</label>` : ''}
      </div>

      <div class="actions prep-smart-actions">
        <button type="button" class="button" data-prep-smart-preview ${state.busy ? 'disabled' : ''}>${icon('search')}Preview Before & After</button>
        <button type="button" class="button primary" data-prep-smart-apply ${state.busy ? 'disabled' : ''}>${icon('spark')}Clean & show Before/After</button>
      </div>
    </div>
  </section>`;
}

function renderSmartCleanBaseline(d) {
  const preview = d.preview ? {
    columns: d.preview.columns,
    index: d.preview.index.slice(0, 20),
    positions: d.preview.index.slice(0, 20).map((_, idx) => idx + 1),
    data: d.preview.data.slice(0, 20),
  } : null;
  const sc = d.smart_clean || {};
  const highlight = [...new Set([
    ...(sc.mixed_numeric || []).map(x => x.column),
    ...(sc.text_case || []).map(x => x.column),
  ])];
  return `<div class="prep-smart-baseline">
    <p class="hint">Showing up to 20 active rows (${num(d.rows)} total rows · ${num(d.columns)} columns). Columns with mixed numeric/text or inconsistent casing are tinted below. Click <strong>Clean & show Before/After</strong> to preprocess and compare side-by-side.</p>
    ${prepTable(preview, highlight, 'Row')}
  </div>`;
}

function renderPreprocessing() {
  const d = state.dataset;
  if (!d) return `<div class="preprocessing-page">${title('Prepare data','')}${noData()}</div>`;
  const p = state.preprocessing;
  if (prepUI.source !== d.source) {
    prepUI.source = d.source;
    prepUI.filter = 'all';
    prepUI.findingsPage = 0;
    prepUI.bulkMethod = 'median';
    prepUI.column = d.fields[0]?.name ?? '';
    prepUI.manual = {};
    prepUI.draft = null;
    prepUI.previewSection = 'issues';
    prepUI.smart = defaultSmartCleanState();
  }
  const key = JSON.stringify(p.preparation);
  if (!prepUI.draft || key !== prepUI.prepKey) {
    prepUI.draft = structuredClone(p.preparation);
    prepUI.prepKey = key;
  }
  const section = prepUI.section, preview = prepUI.previewSection === section && p.preview;
  const nav = `<div class="prep-sections" role="group" aria-label="Preparation tools">${prepSections.map(([key,label,glyph])=>
    `<button type="button" data-prep-section="${key}" aria-pressed="${key===section}">${icon(glyph)}${label}</button>`).join('')}</div>`;
  let controls, review = '', heading = '', dismissResult = false;
  if (section === 'training') {
    controls = renderTrainingPrep();
    if (p.training_preview) {
      heading = 'Transformed values';
      review = valueComparison(p.training_preview);
    }
  } else if (section === 'clean') {
    controls = renderSmartCleanPanel(d);
    if (preview) {
      heading = 'Review Before & After';
      review = renderBeforeAfterView(preview, 'preview');
    } else if (p.last_result) {
      heading = 'Preprocessed Result · Before & After';
      review = renderBeforeAfterView(p.last_result, 'applied');
      dismissResult = true;
    } else {
      heading = 'Current table (Before cleaning)';
      review = renderSmartCleanBaseline(d);
    }
  } else {
    controls = section === 'filters' ? renderPrepToolbox(d) : renderIssueList(p);
    if (preview) {
      heading = 'Review before & after';
      review = renderBeforeAfterView(preview, 'preview');
    } else if (section === 'issues' && p.detail) {
      heading = p.detail.title === 'Potential outliers' ? 'Outliers' : p.detail.title;
      review = renderPrepFinding(p.detail);
    } else if (p.last_result) {
      heading = 'Preprocessed Result · Before & After';
      review = renderBeforeAfterView(p.last_result, 'applied');
      dismissResult = true;
    }
  }
  const actions = button('Undo','undo','undo',false,state.busy||!d.can_undo)
    + button('Redo','redo','redo',false,state.busy||!d.can_redo)
    + button('Export CSV','download','export_csv',false,state.busy)
    + pageButton('Train a model','brain','models');
  const headAction = section === 'issues' && p.detail && !preview
    ? button('Collapse details','close','preprocess_close',false,state.busy)
    : dismissResult ? button('Dismiss','close','preprocess_result_dismiss',false,state.busy) : '';
  const inspector = review ? `<section class="panel prep-review" ${section==='issues'?'id="prep-issue-details"':''} aria-live="polite">
    <div class="panel-head"><h2>${esc(heading)}</h2>${headAction}</div>
    <div class="panel-body">${review}</div></section>` : '';
  return `<div class="preprocessing-page">${title('Prepare data',`${esc(d.name)} · version ${num(d.version)}`,actions)}
    ${nav}<div class="prep-workspace ${review?'prep-workspace-evidence':'prep-workspace-list'}" data-prep-area="${section}">
    <div class="prep-main-column">${controls}</div>${inspector}</div></div>`;
}

document.addEventListener('click', event => {
  const choice = event.target.closest('[data-prep-section]');
  if (!choice || choice.getAttribute('aria-pressed') === 'true') return;
  openPrepareSection(choice.dataset.prepSection);
  document.querySelector(`[data-prep-section="${choice.dataset.prepSection}"]`)?.focus({preventScroll:true});
});

function renderIssueList(p) {
 const detail=p.detail;
 const activeOutliers=state.issues.filter(i=>i.title==='Potential outliers'),completed=(p.completed||[]).filter(item=>!state.issues.some(i=>i.title===item.title&&(!item.columns.length||item.columns.some(c=>i.columns.includes(c)))));
 const matchesFilter=i=>prepUI.filter==='all'||(prepUI.filter==='outliers'?i.title==='Potential outliers':prepUI.filter==='missing'?i.title==='Missing values':i.status==='Confirmed Issue');
 const active=state.issues.filter(matchesFilter),done=completed.filter(matchesFilter),visibleOutliers=active.filter(i=>i.title==='Potential outliers'),visibleDoneOutliers=done.filter(i=>i.title==='Potential outliers');
 const activeMissing=active.filter(i=>i.title==='Missing values'),doneMissing=done.filter(i=>i.title==='Missing values');const entries=[];let outlierGroupAdded=false,missingGroupAdded=false;for(const issue of active){if(issue.title==='Potential outliers'){if(!outlierGroupAdded){entries.push({type:'outliers'});outlierGroupAdded=true;}}else if(issue.title==='Missing values'){if(!missingGroupAdded){entries.push({type:'missing'});missingGroupAdded=true;}}else entries.push({type:'issue',issue});}for(const item of done){if(item.title==='Potential outliers'){if(!outlierGroupAdded){entries.push({type:'outliers'});outlierGroupAdded=true;}}else if(item.title==='Missing values'){if(!missingGroupAdded){entries.push({type:'missing'});missingGroupAdded=true;}}else entries.push({type:'done',item});}
 const issueCounts={all:state.issues.length,outliers:activeOutliers.length,missing:state.issues.filter(i=>i.title==='Missing values').length,confirmed:state.issues.filter(i=>i.status==='Confirmed Issue').length};
 const pageSize = 48;
 const lastPage = Math.max(0, Math.ceil(entries.length / pageSize) - 1);
 const page = prepUI.findingsPage = Math.max(0, Math.min(prepUI.findingsPage, lastPage));
 const start = page * pageSize;
 const cards = entries.slice(start, start + pageSize).map(entry => {
   if (entry.type === 'outliers') return prepOutlierGroup(visibleOutliers,visibleDoneOutliers,detail,state.busy);
   if (entry.type === 'missing') return prepMissingGroup(activeMissing,doneMissing,detail,state.busy);
   if (entry.type === 'done') return prepCompletedCard(entry.item);
   return prepFindingCard(entry.issue,detail);
 }).join('');
 const pager = lastPage ? `<div class="table-footer prep-findings-pager">
   <span>Page ${num(page + 1)} of ${num(lastPage + 1)}</span>
   <div class="actions">
     <button type="button" class="button small" data-prep-findings-page="-1" ${page===0?'disabled':''}>Previous</button>
     <button type="button" class="button small" data-prep-findings-page="1" ${page===lastPage?'disabled':''}>Next</button>
   </div>
 </div>` : '';
 const fixableTitles = new Set([
   'Repeated rows', 'Missing values', 'Potential outliers', 'Infinite numeric values',
   'Surrounding whitespace', 'Equivalent category labels', 'Empty or constant column',
   'Skewed numeric distribution'
 ]);
 const targetGuardedTitles = new Set(['Potential outliers', 'Empty or constant column', 'Skewed numeric distribution']);
 const fixableCount = state.issues.filter(issue =>
   fixableTitles.has(issue.title)
   && !(targetGuardedTitles.has(issue.title) && issue.columns?.length === 1 && issue.columns[0] === state.target)
 ).length;
 const fixAllButton = state.issues.length
   ? `<button type="button" class="button small primary" data-prep-fix-all ${state.busy || !fixableCount ? 'disabled' : ''}
       title="${fixableCount ? `Apply safe automatic fixes to ${fixableCount} open ${fixableCount === 1 ? 'finding' : 'findings'} together (undoable)` : 'Only advisory findings remain for manual review'}">${icon('spark')}Fix all</button>`
   : '';
 return `<section class="panel prep-findings">
   <div class="panel-head"><div><h2>Review data issues</h2><p>${num(issueCounts.all)} open findings</p></div>
     <div class="actions prep-issues-head-actions">${fixAllButton}<button class="text-link" data-page="analyzer">Full quality report</button></div></div>
   <div class="panel-body">
     <div class="prep-filters" aria-label="Filter data findings">${[['all','All'],['outliers','Outliers'],['missing','Missing values'],['confirmed','Confirmed']].map(([key,label])=>
       `<button class="tab prep-filter ${prepUI.filter===key?'active':''}" data-prep-filter="${key}"
         title="${key==='confirmed'?'Show issues verified directly from the dataset.':'Show '+label.toLowerCase()+' findings'}"
         aria-pressed="${prepUI.filter===key}"><span>${label}</span><b>${num(issueCounts[key])}</b></button>`).join('')}</div>
     <div class="prep-issue-list">${cards || '<p class="hint">No findings match this filter.</p>'}</div>
     ${pager}
   </div>
 </section>`;
}

document.addEventListener('click', event => {
  const page = event.target.closest('[data-prep-findings-page]');
  if (!page || page.disabled) return;
  prepUI.findingsPage += Number(page.dataset.prepFindingsPage);
  render();
});
const prepFixes={
 'Fill missing':['Fill missing values','Choose how to fill this column, then inspect the proposed values'],
 'Drop missing rows':['Remove rows with missing values','Only rows missing in this column are removed'],
 'Cap outliers (IQR)':['Cap unusual values','Keep the rows and limit values to the IQR range'],
 'Remove outlier rows (IQR)':['Remove unusual rows','Remove rows beyond the IQR range'],
 'Remove duplicates':['Remove repeated rows','Keep the first copy of each exact duplicate'],
 'Trim whitespace':['Trim extra spaces','Clean spaces around text values'],
 'Lowercase labels':['Make labels lowercase','Review the preview for categories that will merge'],
 'Standardize text case':['Standardize text case & trim spaces','Normalize inconsistent upper/lower case and spacing'],
 'Replace infinity with missing':['Replace infinite values','Then fill or review the resulting missing values'],
 'Drop columns':['Remove this column','Removes the selected column from this dataset version'],
 'Clean mixed numeric':['Clean mixed numbers & text','Extract numbers and turn stray text values into Missing'],
 'Convert to numeric':['Convert to numbers','Preview first; invalid text will be reported']
};
function renderPrepFix(op,col){const [label,note]=prepFixes[op]||[op,'Preview the change before applying it'];if(op==='Fill missing'){const kind=state.dataset?.fields.find(f=>f.name===col)?.kind||'',numeric=kind==='Numeric',datetime=kind==='Date / time',boolean=kind==='Boolean',methods=numeric?[['median','Median'],['mean','Mean'],['most_frequent','Most frequent'],['constant','Constant']]:[['most_frequent','Most frequent'],['constant','Constant']],fallback=numeric?'median':'most_frequent',constantControl=boolean?'<select data-prep-fill-constant><option value="false">False</option><option value="true">True</option></select>':`<input data-prep-fill-constant class="input" type="${numeric?'number':datetime?'date':'text'}" ${numeric?'step="any"':''} placeholder="${datetime?'Choose a date':'Enter replacement value'}">`;return `<div class="prep-fix-option prep-fill-option"><span><b>${esc(label)}</b><small>${esc(note)}</small></span><div class="prep-fill-controls"><label>Method<select data-prep-fill-method>${methods.map(([v,l])=>`<option value="${v}" ${v===fallback?'selected':''}>${l}</option>`).join('')}</select></label><label data-prep-fill-constant-wrap hidden>Constant value${constantControl}</label><div class="prep-fill-actions"><button class="button small" data-prep-apply-now="${esc(op)}" data-prep-column="${esc(col)}" ${state.busy?'disabled':''}>Apply fill</button><button class="button small primary" data-prep-operation="${esc(op)}" data-prep-column="${esc(col)}" ${state.busy?'disabled':''}>Preview fill</button></div></div></div>`;}return `<button class="prep-fix-option" data-prep-operation="${esc(op)}" data-prep-column="${esc(col)}" ${state.busy?'disabled':''}><span><b>${esc(label)}</b><small>${esc(note)}</small></span>${icon('arrow')}</button>`;}
function renderPrepBulkActions(detail) {
  const disabled = state.busy ? 'disabled' : '';
  const buttons = (kind,operation,applyLabel,confirmKind='') => `<button class="button" data-prep-bulk-preview="${kind}" data-prep-bulk-operation="${operation}" ${disabled}>Preview</button>
    <button class="button primary" data-prep-bulk-apply="${kind}" data-prep-bulk-operation="${operation}" data-prep-bulk-confirm="${confirmKind}" ${disabled}>${applyLabel}</button>`;
  let heading, note, controls;
  switch (detail.title) {
    case 'Missing values': {
      const missingTarget = state.target && state.issues.some(i=>i.title==='Missing values' && i.columns.includes(state.target));
      heading = 'Fix all missing values';
      note = `Categories use their most frequent value.${missingTarget?' Rows with a missing outcome will be removed.':''}`;
      controls = `<label>Numeric fill<select data-prep-bulk-method>${prepOptions([['median','Median'],['mean','Mean'],['most_frequent','Most frequent (mode)']],prepUI.bulkMethod)}</select></label>`
        + buttons('missing','','Apply to all missing values');
      break;
    }
    case 'Potential outliers':
      heading = 'Handle all flagged outliers';
      note = 'IQR fences are calculated separately for each column.';
      controls = buttons('outliers','Cap outliers (IQR)','Apply caps to all outliers')
        + `<details class="prep-other-action"><summary>Remove flagged rows instead</summary><div class="actions">${buttons('outliers','Remove outlier rows (IQR)','Remove all flagged rows','delete')}</div></details>`;
      break;
    case 'Repeated rows':
      heading='Remove all repeated rows'; note='Keep the first copy of each identical row.';
      controls=buttons('duplicates','Remove duplicates','Remove all repeated rows','delete'); break;
    case 'Surrounding whitespace':
      heading='Trim whitespace'; note='Remove leading and trailing spaces in all flagged columns.';
      controls=buttons('whitespace','Trim whitespace','Trim all affected columns'); break;
    case 'Equivalent category labels':
      heading='Standardize category labels'; note='Trim spaces and merge labels that differ only in case.';
      controls=buttons('equivalent_labels','Standardize category labels','Standardize all flagged columns','merge'); break;
    case 'Infinite numeric values':
      heading='Replace infinite values'; note='Replace positive and negative infinity with missing values.';
      controls=buttons('infinity','Replace infinity with missing','Replace all infinities'); break;
    default: return '';
  }
  return `<section class="prep-bulk-fix"><div><h3>${heading}</h3><p>${note}</p></div><div class="prep-bulk-controls">${controls}</div></section>`;
}

function renderPrepFinding(detail) {
  const outliers = detail.title === 'Potential outliers', missing = detail.title === 'Missing values';
  const related = (outliers || missing) ? state.issues.filter(item=>item.title===detail.title) : [];
  const picker = related.length>1 && !detail.all_columns ? `<label class="prep-outlier-picker">Inspect column<select data-prep-outlier-issue>
    ${prepOptions(related.map(i=>[i.id,`${i.columns.join(', ')} (${num(i.count)})`]),detail.id)}</select></label>` : '';
  const count = detail.affected_count, shown = detail.preview.shown_rows;
  const label = count == null ? `${num(shown)} sample rows` : `${num(count)} matching ${count===1?'row':'rows'}`;
  const badge = count != null && shown<count ? `<span class="tag">${num(shown)} shown</span>` : '';
  const bulk = renderPrepBulkActions(detail);
  const column = detail.columns[0] || '';
  const operations = detail.all_columns || detail.title==='Repeated rows' ? [] : detail.actions.filter(op=>op!=='Fill missing');
  const choices = operations.map(op=>renderPrepFix(op,column)).join('');
  const alternatives = choices ? (bulk ? `<details class="prep-other-action"><summary>Only change ${esc(column)}</summary>
    <div class="prep-fix-options">${choices}</div></details>` : `<div class="prep-fix-options">${choices}</div>`) : '';
  const checkedColumns = !outliers && detail.columns.length > 1
    ? `<details class="prep-other-action"><summary>Columns checked · ${num(detail.columns.length)}</summary>
       <ul class="prep-inspected-columns">${detail.columns.map(name=>`<li>${esc(name)}</li>`).join('')}</ul></details>` : '';
  return `${bulk}${picker}<div class="prep-evidence-heading"><b>${label}</b>${badge}</div>
    ${prepTable(detail.preview,outliers?[]:detail.columns,'Active row',detail.flagged_cells)}
    ${outliers && detail.bounds?.length ? `<details class="prep-other-action"><summary>IQR limits by column</summary>${prepBounds(detail.bounds)}</details>` : ''}
    ${checkedColumns}${alternatives}${!choices&&!bulk ? `<p class="prep-no-fix">${esc(detail.recommendation)}</p>` : ''}`;
}

function renderBeforeAfterView(p, mode = 'preview') {
  const s = p.summary || {};
  const op = p.operation || {};
  const applied = mode === 'applied';
  const label = applied ? (p.label || 'Preprocessing applied') : (op.label || (s.fill_method ? `${op.operation} · ${s.fill_method}` : op.operation));
  const summaryParts = [];
  if (s.affected_rows != null) summaryParts.push(`${num(s.affected_rows)} affected rows`);
  if (s.removed_rows) summaryParts.push(`${num(s.removed_rows)} removed`);
  if (s.before_missing !== s.after_missing) summaryParts.push(`Missing cells ${num(s.before_missing)} → ${num(s.after_missing)}`);
  else if (s.changed_cells) summaryParts.push(`${num(s.changed_cells)} changed cells`);
  const applyLabel = p.bulk ? (p.bulk.title === 'Missing values' ? 'Apply all missing fixes' : 'Apply all fixes') : 'Apply change';
  const removal = (s.removed_rows || 0) > 0;
  const diff = p.diff || {};
  const steps = p.steps_applied || [];
  const typeChanges = p.type_changes || [];
  const colComparison = p.column_comparison || [];
  const layout = prepUI.smart?.compareLayout || 'side';
  const badge = applied
    ? `<span class="tag green">Applied · Version ${num(p.version_before)} → Version ${num(p.version_after)}</span>`
    : `<span class="tag purple">Preview only</span>`;
  const banner = `<div class="prep-result-banner">${badge}<div><b>${esc(label)}</b><span>${esc(summaryParts.join(' · '))}</span></div></div>`;
  const dupRemovedNote = (s.removed_rows || 0) > 0 && (s.before_duplicates || 0) === 0
    ? `${num(s.removed_rows)} after normalizing`
    : (s.before_duplicates > s.after_duplicates ? `${num(s.before_duplicates - s.after_duplicates)} removed` : 'None left');
  const kpis = `<div class="prep-ba-kpis">
    <div><span>Rows</span><b>${num(s.before_rows)} → ${num(s.after_rows)}</b><small>${s.removed_rows ? `${num(s.removed_rows)} removed` : 'All rows kept'}</small></div>
    <div><span>Missing cells</span><b>${num(s.before_missing)} → ${num(s.after_missing)}</b><small>${s.before_missing > s.after_missing ? `${num(s.before_missing - s.after_missing)} filled` : 'Unchanged'}</small></div>
    <div><span>Duplicates</span><b>${num(s.before_duplicates)} → ${num(s.after_duplicates)}</b><small>${dupRemovedNote}</small></div>
    <div><span>Updated cells</span><b>${num(s.changed_cells ?? 0)}</b><small>${typeChanges.length ? `${num(typeChanges.length)} type fixes` : `${num(s.affected_rows ?? 0)} rows changed`}</small></div>
  </div>`;
  const stepsHtml = steps.length
    ? `<div class="prep-steps-summary"><b>Changes ${applied ? 'applied' : 'planned'}</b><ul>${steps.map(item => `<li>${esc(item)}</li>`).join('')}</ul></div>`
    : '';
  const typeHtml = typeChanges.length
    ? `<div class="prep-type-chips">${typeChanges.map(t => `<span class="tag purple">${esc(t.column)}: ${esc(t.before)} → ${esc(t.after)}</span>`).join('')}</div>`
    : '';
  const colSummaryHtml = colComparison.length
    ? `<details class="prep-other-action"><summary>Column-by-column Before vs After (${num(colComparison.length)})</summary>
        <div class="table-scroll prep-evidence-table"><table><thead><tr><th>Column</th><th>Status</th><th>Type (Before → After)</th><th>Missing</th><th>Distinct</th></tr></thead><tbody>
          ${colComparison.map(c => `<tr><td><strong>${esc(c.column)}</strong></td><td>${esc(c.status)}</td><td>${esc(c.dtype_before)} → ${esc(c.dtype_after)}</td><td>${num(c.missing_before)} → ${num(c.missing_after)}</td><td>${num(c.unique_before)} → ${num(c.unique_after)}</td></tr>`).join('')}
        </tbody></table></div></details>`
    : '';
  const layoutToggle = `<div class="prep-compare-bar">
    <div class="prep-compare-legend"><span class="prep-legend-chip changed">Changed value</span>${removal ? '<span class="prep-legend-chip removed">Removed row</span>' : ''}</div>
    <div class="prep-compare-switch" role="group" aria-label="Comparison view">
      <button type="button" class="button small" data-prep-compare-layout="side" aria-pressed="${layout === 'side'}">Side-by-side</button>
      <button type="button" class="button small" data-prep-compare-layout="stacked" aria-pressed="${layout === 'stacked'}">Stacked</button>
    </div>
  </div>`;
  const cols = op.columns || [];
  const beforeTitle = applied ? 'Before preprocessing (Original)' : (removal && !diff.before_changed ? 'Rows to remove' : 'Before');
  const afterTitle = applied ? 'After preprocessing (Cleaned)' : (removal && !diff.after_changed ? 'Retained rows' : p.aligned_rows ? 'After · same rows' : 'After · cleaned order');
  const tables = `<div class="prep-side-by-side ${layout === 'stacked' ? 'is-stacked' : ''}">
    <section><h4>${beforeTitle}</h4>${prepTable(p.before, cols, 'Original row', null, diff.before_changed, diff.removed_positions)}</section>
    <section><h4>${afterTitle}</h4>${prepTable(p.after, cols, p.aligned_rows ? 'Original row' : 'Cleaned row', null, diff.after_changed, null)}</section>
  </div>`;
  const footer = applied
    ? `<div class="actions prep-actions">${button('Undo cleaning', 'undo', 'undo', false, state.busy)}${pageButton('Open full cleaned table', 'table', 'data', true)}${button('Dismiss', 'close', 'preprocess_result_dismiss', false, state.busy)}</div>`
    : `<div class="actions prep-actions">${button(prepUI.section === 'filters' ? 'Back to filter' : (prepUI.section === 'clean' ? 'Cancel preview' : 'Back to issue'), '', 'preprocess_cancel')}${button(applyLabel, 'check', 'preprocess_apply', true, state.busy || !(s.affected_rows || s.changed_cells || s.removed_rows))}</div>`;
  return `${banner}${kpis}${!applied && p.exploratory ? '<p class="hint">Whole-data cleaning updates the active table; for unbiased model evaluation, fit imputation/scaling inside training folds.</p>' : ''}${layoutToggle}${tables}${stepsHtml}${typeHtml}${colSummaryHtml}${footer}`;
}

function renderPrepPreview(p) {
  return renderBeforeAfterView(p, 'preview');
}
function renderFeaturePicker(plan) {
  const fields = state.dataset.fields.filter(field => field.name !== state.target);
  const excluded = new Set(plan.excluded);
  const selected = fields.filter(field => !excluded.has(field.name)).length;
  return `<section class="feature-picker" id="model-features">
    <label>Find a column <input type="search" data-feature-search></label>
    <div class="actions">
      <button type="button" class="button small" data-feature-select="all">Select all shown</button>
      <button type="button" class="button small" data-feature-select="none">Clear shown</button>
      <span data-feature-count aria-live="polite">${selected} of ${fields.length} selected</span>
    </div>
    <div class="feature-choices">${fields.map(field => `<label><input type="checkbox"
      data-prep-exclude="${esc(field.name)}" ${excluded.has(field.name) ? '' : 'checked'}>${esc(field.name)}</label>`).join('')}</div>
    ${excluded.has(state.target) ? `<p class="warning">The saved plan excludes the current outcome.
      <button type="button" class="text-link" data-restore-outcome>Keep ${esc(state.target)} as the outcome</button></p>` : ''}
  </section>`;
}

document.addEventListener('input', event => {
  if (!event.target.matches('[data-feature-search]')) return;
  const query = event.target.value.trim().toLowerCase();
  for (const input of document.querySelectorAll('[data-prep-exclude]')) {
    input.closest('label').hidden = !input.dataset.prepExclude.toLowerCase().includes(query);
  }
});

document.addEventListener('click', event => {
  if (event.target.closest('[data-restore-outcome]')) {
    prepUI.draft.excluded = prepUI.draft.excluded.filter(name => name !== state.target);
    render();
    return;
  }
  const action = event.target.closest('[data-feature-select]');
  if (!action) return;
  const visible = [...document.querySelectorAll('[data-prep-exclude]')]
    .filter(input => !input.closest('label').hidden);
  for (const input of visible) input.checked = action.dataset.featureSelect === 'all';
  visible[0]?.dispatchEvent(new Event('change', {bubbles: true}));
});

const prepScaleMethods = [
  ['none','Original scale'], ['standard','Standard (z-score)'], ['center','Center around the training mean'],
  ['minmax','Min–Max (0–1)'], ['minmax_symmetric','Min–Max (−1 to 1)'], ['robust','Robust (median and IQR)'],
  ['maxabs','Maximum absolute value'], ['l1','L1 row normalization'], ['l2','L2 row normalization'],
  ['quantile_uniform','Percentile rank (uniform)'], ['quantile_normal','Percentile rank (normal scores)'],
];
const prepEncodingMethods = [
  ['one_hot','One-hot'], ['drop_first','One-hot with a reference category'],
  ['ordinal','Ordinal (sorted labels)'], ['tfidf','Text TF-IDF'],
];
function prepEncodingFields(names, plan, attribute) {
  if (!names.length) return '';
  const modes = plan.categorical_encodings || {};
  return `<div class="prep-encoding-columns">${names.map(column=>`<label>${esc(column)}
    <select ${attribute}="${esc(column)}">${prepOptions(prepEncodingMethods,Object.hasOwn(modes,column)?modes[column]:'one_hot')}</select>
    </label>`).join('')}</div>`;
}
function prepSetEncoding(plan,column,mode) {
  const modes = Object.assign(Object.create(null),plan.categorical_encodings);
  if(mode==='one_hot') delete modes[column];
  else modes[column]=mode;
  plan.categorical_encodings=modes;
}
function renderTrainingPrep() {
  const p = prepUI.draft;
  const select = (key, label, items) => `<label>${label}<select id="prep-${key}" data-plan-key="${key}">${prepOptions(items,p[key])}</select></label>`;
  const field = (key,label,type,attrs,when) => `<label data-plan-when="${when}" ${prepFieldVisible(when,p)?'':'hidden'}>${label}<input class="input" id="prep-${key}" data-plan-key="${key}" type="${type}" ${attrs} value="${esc(p[key])}"></label>`;
  const check = (key,label) => `<label class="prep-check"><input id="prep-${key}" data-plan-key="${key}" type="checkbox" ${p[key]?'checked':''}>${label}</label>`;
  const group = (id,label,controls,open=false) => `<details class="prep-plan-group" id="prep-group-${id}" ${open?'open':''}>
    <summary>${label}</summary><div class="prep-plan-fields">${controls}</div></details>`;
  const numeric = select('imputation','Missing numbers',[['median','Median'],['mean','Mean'],['most_frequent','Most frequent (mode)'],['constant','Constant'],['knn','K-nearest neighbors']])
    + field('constant_value','Replacement number','number','step="any"','constant')
    + field('knn_neighbors','Neighbors','number','min="1" max="15" step="1"','knn')
    + select('scaling','Scaling and distribution',prepScaleMethods)
    + select('outliers','Outliers',[['keep','Keep values'],['cap_iqr','Cap at IQR fences']])
    + check('missing_indicators','Add missing-value indicators');
  const categoryFields = state.dataset.fields.filter(field=>field.kind!=='Numeric' && field.name!==state.target &&
    !p.excluded.includes(field.name)).map(field=>field.name);
  const categorical = select('categorical_imputation','Missing categories',[['most_frequent','Most frequent (mode)'],['constant','Constant label']])
    + field('categorical_constant','Replacement label','text','maxlength="100"','category-constant')
    + `<label class="prep-check"><input id="prep-group-rare" type="checkbox" ${p.category_min_count>1?'checked':''}>Group rare categories</label>`
    + field('category_min_count','Minimum training rows per category','number','min="2" max="20000" step="1"','rare')
    + (categoryFields.length ? `<details class="prep-encoding-options"><summary>Encoding by column</summary>
      ${prepEncodingFields(categoryFields,p,'data-plan-encoding')}
      ${field('text_max_features','Maximum TF-IDF terms per column','number','min="10" max="500" step="1"','tfidf')}
      <p class="hint">TF-IDF learns a vocabulary from training text. Ordinal codes follow sorted labels.</p></details>` : '');
  const reduction = select('discretization','Numeric bins',[['none','Keep continuous values'],['quantile','Equal frequency'],['uniform','Equal width'],['kmeans','K-means bins']])
    + field('bins','Number of bins','number','min="2" max="20"','bins')
    + select('feature_selection','Feature reduction',[['none','Keep inputs'],['f_test','Select by F-test'],['mutual_information','Select by mutual information'],['chi2','Select by chi-square'],['pca','Principal component analysis (PCA)'],['svd','Truncated SVD'],['random_projection','Gaussian random projection']])
    + field('selection_k','Maximum selected features','number','min="1" max="100"','f_test')
    + field('pca_components','Components','number','min="1" max="50"','pca')
    + check('remove_constant','Remove constant inputs');
  return `<section class="panel prep-training"><div class="panel-head"><div><h2>Training plan</h2>
    <p>Fit preprocessing on the training rows of each split.</p></div></div><div class="panel-body">
    ${group('numeric','Numeric features',numeric,true)}${group('categories','Categorical features',categorical)}
    ${group('reduction','Binning & feature reduction',reduction)}
    <details class="prep-plan-group" id="prep-group-inputs"><summary>Choose input columns</summary>${renderFeaturePicker(p)}</details>
    <div class="prep-plan-actions"><div class="actions">${button('Save training plan','check','prep_save_training',true,state.busy)}
    <button class="button" data-value-plan ${state.busy?'disabled':''}>Preview values</button>
    ${pageButton('Continue to Train','arrow','models')}</div><small id="prep-save-state" role="status">${preparationDirty()?'Unsaved changes':'Saved'}</small></div>
    </div></section>`;
}

function prepFieldVisible(condition, p) {
  switch (condition) {
    case 'constant': case 'knn': return p.imputation === condition;
    case 'category-constant': return p.categorical_imputation === 'constant';
    case 'rare': return p.category_min_count > 1;
    case 'bins': return p.discretization !== 'none';
    case 'tfidf': return Object.values(p.categorical_encodings||{}).includes('tfidf');
    default: return p.feature_selection === condition;
  }
}

document.addEventListener('change', event => {
  const control = event.target, key = control.dataset.planKey, plan = prepUI.draft;
  if (!plan || (!key && !control.hasAttribute('data-plan-encoding') && control.id !== 'prep-group-rare')) return;
  if(control.hasAttribute('data-plan-encoding')){
    prepSetEncoding(plan,control.dataset.planEncoding,control.value);
  } else if (control.id === 'prep-group-rare') {
    plan.category_min_count = control.checked ? 5 : 1;
    document.querySelector('#prep-category_min_count').value = plan.category_min_count;
  } else {
    if (!control.checkValidity() || (control.type === 'number' && control.value === '')) {
      control.value = plan[key];
      toast('Enter a value in the allowed range.','error');
      return;
    }
    plan[key] = control.type === 'checkbox' ? control.checked : control.type === 'number' ? control.valueAsNumber : control.value;
  }
  document.querySelectorAll('[data-plan-when]').forEach(label=>{label.hidden = !prepFieldVisible(label.dataset.planWhen,plan);});
  const saved=document.getElementById('prep-save-state');
  if(saved)saved.textContent=preparationDirty()?'Unsaved changes':'Saved';
});
window.studioPages={...window.studioPages,preprocessing:renderPreprocessing};
const preprocessingAction=doAction;
doAction=function(action){
 if(action==='preprocess_cancel'){
  cmd('preprocess_cancel');
  setTimeout(()=>{const target=document.querySelector('.prep-review')||document.querySelector('.prep-findings');target?.scrollIntoView({block:'start',behavior:'smooth'});},180);
  return;
 }
 if(action==='prep_manual_preview'){
  prepUI.previewSection='filters';
  const operation=prepUI.operation,column=['Randomize rows','Remove duplicates'].includes(operation)?'':document.getElementById('prep-column')?.value||prepUI.column;
  const read = id => document.getElementById('prep-'+id)?.value ?? '';
  let value=read('value');
  if(operation==='Filter numeric range')value=JSON.stringify({lower:read('range-lower'),upper:read('range-upper'),keep_missing:document.getElementById('prep-range-missing').checked});
  if(operation==='Normalize feature')value=JSON.stringify({method:document.getElementById('prep-normalize-method')?.value||'minmax'});
  if(operation==='Fill missing'){
   const method=document.getElementById('prep-manual-fill-method')?.value||'most_frequent';
   const constant=document.getElementById('prep-manual-fill-constant')?.value;
   value=JSON.stringify(method==='constant'?{method,constant}:{method});
  }
  if(operation==='Clean mixed numeric')value=JSON.stringify({mode:document.getElementById('prep-mixed-mode')?.value||'extract'});
  if(operation==='Standardize text case')value=JSON.stringify({case:document.getElementById('prep-case-mode')?.value||'title',trim:true,clear_missing_tokens:Boolean(document.getElementById('prep-case-placeholders')?.checked)});
  if(operation==='Discretize feature')value=JSON.stringify({method:document.getElementById('prep-bin-method')?.value||'quantile',bins:Number(document.getElementById('prep-bin-count')?.value||5)});
  if(operation==='Randomize rows')value=JSON.stringify({seed:Number(document.getElementById('prep-random-seed')?.value||42)});
  if(operation==='Remove sparse feature')value=JSON.stringify({minimum_missing_fraction:Number(document.getElementById('prep-sparse-threshold')?.value||.5)});
  if(operation==='De-normalize feature'){
   const saved=prepActiveNormalizations().find(item=>item.column===column);
   if(!saved)return toast('Normalize this feature first so ML Studio can restore its original scale.','error');
   value=JSON.stringify(saved.settings);
  }
  if(['One-hot encode','Remove constant feature'].includes(operation))value='{}';
  return cmd('preprocess_preview',{operation,column,value});
 }
 if(action==='prep_save_training')return cmd('training_preparation',prepUI.draft);
 if(action==='prep_train_cap'){prepUI.draft.outliers='cap_iqr';return cmd('training_preparation',prepUI.draft);}
 if(action==='preprocess_result_dismiss')return cmd('preprocess_result_dismiss');
 return preprocessingAction(action);
};
document.addEventListener('click',e=>{
 const smartPreview=e.target.closest('[data-prep-smart-preview]:not(:disabled)');
 const smartApply=e.target.closest('[data-prep-smart-apply]:not(:disabled)');
 const compareToggle=e.target.closest('[data-prep-compare-layout]');
 if(compareToggle){prepUI.smart.compareLayout=compareToggle.dataset.prepCompareLayout;render();return;}
 if((smartPreview||smartApply)&&!state.busy){prepUI.previewSection='clean';cmd('preprocess_smart_preview',{options:prepSmartOptionsPayload(),apply_now:Boolean(smartApply)});return;}
 const fixAll=e.target.closest('[data-prep-fix-all]:not(:disabled)');if(fixAll&&!state.busy){prepUI.previewSection='issues';cmd('preprocess_bulk_preview',{kind:'all',method:prepUI.bulkMethod||'median',apply_now:true});return;}const filter=e.target.closest('[data-prep-filter]'),finding=e.target.closest('[data-prep-issue]'),applyNow=e.target.closest('[data-prep-apply-now]'),bulkApply=e.target.closest('[data-prep-bulk-apply]'),bulk=e.target.closest('[data-prep-bulk-preview]'),op=e.target.closest('[data-prep-operation]');if(finding||applyNow||bulkApply||bulk||op)prepUI.previewSection='issues';if(filter){prepUI.filter=filter.dataset.prepFilter;prepUI.findingsPage=0;render();}if(finding&&!finding.disabled){
  if(finding.getAttribute('aria-expanded')==='true')cmd('preprocess_close');
  else cmd('preprocess_inspect',{id:finding.dataset.prepIssue,all_outliers:finding.dataset.prepIssueScope==='all-outliers'});
}if(bulkApply&&!bulkApply.disabled){const kind=bulkApply.dataset.prepBulkApply,operation=bulkApply.dataset.prepBulkOperation||'',method=document.querySelector('[data-prep-bulk-method]')?.value||'median',hasTargetMissing=kind==='missing'&&state.target&&state.issues.some(item=>item.title==='Missing values'&&item.columns.includes(state.target)),confirmKind=bulkApply.dataset.prepBulkConfirm,apply=()=>cmd('preprocess_bulk_preview',{kind,operation,method,apply_now:true});let warning='';if(hasTargetMissing)warning='Missing target labels will be removed rather than filled. ';if(confirmKind==='delete')warning='This removes rows from the active dataset (undo is available). ';if(confirmKind==='merge')warning='This may merge category labels (undo is available). ';if(warning){if(confirm(`${warning}Apply this fix to every currently flagged row/value?`))apply();}else apply();}if(bulk&&!bulk.disabled){const kind=bulk.dataset.prepBulkPreview,operation=bulk.dataset.prepBulkOperation||'',method=document.querySelector('[data-prep-bulk-method]')?.value||'median';cmd('preprocess_bulk_preview',{kind,operation,method});}if(applyNow&&!applyNow.disabled){const card=applyNow.closest('.prep-fill-option'),method=card?.querySelector('[data-prep-fill-method]')?.value||'auto',constant=card?.querySelector('[data-prep-fill-constant]')?.value,value=JSON.stringify(method==='constant'?{method,constant}:{method});const methodLabel=method==='constant'?`the constant value ${constant}`:method.replace('_',' ');if(confirm(`Apply ${methodLabel} filling to ${applyNow.dataset.prepColumn}? This creates an undoable dataset version.`))cmd('preprocess_apply_selected',{operation:applyNow.dataset.prepApplyNow,column:applyNow.dataset.prepColumn,value});}if(op&&!op.disabled){let value='';if(op.dataset.prepOperation==='Fill missing'){const card=op.closest('.prep-fill-option'),method=card?.querySelector('[data-prep-fill-method]')?.value||'auto',constant=card?.querySelector('[data-prep-fill-constant]')?.value;value=JSON.stringify(method==='constant'?{method,constant}:{method});}cmd('preprocess_preview',{operation:op.dataset.prepOperation,column:op.dataset.prepColumn,value});}});
document.addEventListener('change',e=>{
 const smartField=e.target.dataset.prepSmartField;
 if(smartField){
  prepUI.smart[smartField]=e.target.type==='checkbox'?e.target.checked:e.target.value;
  if(smartField==='mixed_numeric_mode')prepUI.smart.text_columns=null;
  prepUI.previewSection=null;
  render();
  return;
 }
 const smartColGroup=e.target.dataset.prepSmartCol;
 if(smartColGroup&&state.dataset){
  const {selectedMixed,selectedText}=prepSmartColumns(state.dataset);
  const current=new Set(smartColGroup==='mixed'?selectedMixed:selectedText);
  if(e.target.checked)current.add(e.target.value);else current.delete(e.target.value);
  if(smartColGroup==='mixed'){prepUI.smart.mixed_numeric_columns=[...current];prepUI.smart.text_columns=null;}
  else prepUI.smart.text_columns=[...current];
  prepUI.previewSection=null;
  render();
  return;
 }
 if(e.target.matches('[data-prep-fill-method]')){const field=e.target.closest('.prep-fill-controls')?.querySelector('[data-prep-fill-constant-wrap]');if(field)field.hidden=e.target.value!=='constant';}});
document.addEventListener('input',e=>{
 const smartField=e.target.dataset.prepSmartField;
 if(smartField&&e.target.type!=='checkbox'&&e.target.tagName!=='SELECT'){
  prepUI.smart[smartField]=e.target.value;
  prepUI.previewSection=null;
 }
});
document.addEventListener('change',e=>{if(e.target.id==='prep-manual-fill-method'){const field=document.getElementById('prep-manual-fill-constant-wrap');if(field)field.hidden=e.target.value!=='constant';}});
document.addEventListener('change',e=>{if(e.target.matches('[data-prep-bulk-method]'))prepUI.bulkMethod=e.target.value;if(e.target.matches('[data-prep-outlier-issue]')){cmd('preprocess_inspect',{id:e.target.value});return;}const id=e.target.id;if(id==='prep-operation'||id==='prep-column'){
  if(id==='prep-operation')prepUI.operation=e.target.value;else prepUI.column=e.target.value;
  prepUI.manual={};prepUI.previewSection=null;render();const panel=document.querySelector('.prep-toolbox');panel.querySelector('#'+id)?.focus({preventScroll:true});return;
 }if(e.target.hasAttribute('data-prep-exclude')){
  const inputs = [...document.querySelectorAll('[data-prep-exclude]')];
  prepUI.draft.excluded = inputs.filter(input => !input.checked).map(input => input.dataset.prepExclude);
  document.querySelector('[data-feature-count]').textContent =
    `${inputs.length - prepUI.draft.excluded.length} of ${inputs.length} selected`;
}});
document.addEventListener('input',e=>{const key=e.target.dataset.manualField;if(key){prepUI.manual[key]=e.target.type==='checkbox'?e.target.checked:e.target.value;prepUI.previewSection=null;const review=document.querySelector('[data-prep-area="filters"] .prep-review');if(review){const host=review.parentElement;review.remove();host.classList.replace('prep-workspace-evidence','prep-workspace-list');}}});
document.addEventListener('click',e=>{const finding=e.target.closest('[data-open-finding]');if(!finding)return;const issue=state.issues[Number(finding.dataset.openFinding)];if(issue){e.stopImmediatePropagation();beginner.issuePopup=false;prepUI.previewSection='issues';openPrepareSection('issues');cmd('preprocess_inspect',{id:issue.id});}},true);
const preparationModal=renderModal;renderModal=function(){preparationModal();document.querySelectorAll('[data-open-finding]').forEach(button=>button.textContent='Inspect rows in Preprocessing →');};
// Keep data inspection focused; actual cleaning now lives in the dedicated workspace.
const preparedData=renderData;renderData=function(){const html=preparedData();if(!state.dataset||(!html.includes('dataset-insights')&&!html.includes('Interactive Data Cleaning')&&!html.includes('page-title')))return html;const template=document.createElement('template');template.innerHTML=html;const insight=template.content.querySelector('.dataset-insights');if(insight){const details=document.createElement('details');details.className='panel compact-data-details';details.innerHTML='<summary>Understand this dataset · row inspector & detailed column statistics</summary>';insight.replaceWith(details);details.append(insight);const tablePanel=template.content.querySelector('.toolbar')?.closest('section.panel');if(tablePanel)tablePanel.after(details);}template.content.querySelectorAll('section.panel').forEach(panel=>{if(panel.querySelector('h2')?.textContent==='Interactive Data Cleaning'){const replacement=document.createElement('section');replacement.className='panel';replacement.innerHTML=`<div class="panel-body prep-data-link"><div><h3>Ready to prepare this data?</h3><p class="hint">Review problems, inspect affected rows and preview changes in Preprocessing.</p></div>${pageButton('Open Preprocessing','shield','preprocessing',true)}</div>`;panel.replaceWith(replacement);}});const heading=template.content.querySelector('.page-title');if(heading)template.content.prepend(heading);return template.innerHTML;};
