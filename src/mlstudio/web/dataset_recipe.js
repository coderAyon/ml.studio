const recipeEditor = {steps:[], selected:0, search:'', open:false, token:null};
const recipeUndo = [], recipeRedo = [];
function recordRecipeEdit() {
  recipeUndo.push({steps:structuredClone(recipeEditor.steps),selected:recipeEditor.selected});
  if (recipeUndo.length>30) recipeUndo.shift();
  recipeRedo.length=0;
}
const recipeLabels = {
  auto:'Automatic', mean:'Mean', median:'Median', mode:'Most frequent', constant:'Constant',
  standard:'Standard', minmax:'Min–Max', robust:'Robust', maxabs:'Max absolute',
  log:'Natural logarithm', sqrt:'Square root', rank:'Percentile rank', yeo_johnson:'Yeo–Johnson',
  uniform:'Equal width', quantile:'Equal frequency', kmeans:'K-means',
  extract:'Extract numbers & set text Missing', coerce:'Keep pure numbers & clear text',
  title:'Title Case', lower:'lowercase', upper:'UPPERCASE'
};

function recipeSelect(field, label, options, value, placeholder='') {
  return `<label>${esc(label)}<select data-recipe-setting="${field}">${placeholder?`<option value="">${esc(placeholder)}</option>`:''}
    ${options.map(key=>`<option value="${esc(key)}" ${value===key?'selected':''}>${esc(recipeLabels[key]||key)}</option>`).join('')}</select></label>`;
}

function renderDatasetRecipe() {
  const sections = document.querySelector('.prep-sections');
  if (!sections || !state.dataset) return;
  const editor = recipeEditor, catalog = state.recipe.catalog;
  const installed = state.recipe.loaded;
  if (installed && installed.token !== editor.token) {
    recordRecipeEdit();
    editor.steps = structuredClone(installed.steps);
    editor.token = installed.token;
    editor.selected = 0;
    editor.open = true;
  }
  sections.insertAdjacentHTML('beforeend', `<button type="button" data-recipe-action="show" aria-pressed="${editor.open}">${icon('layers')}Build a pipeline</button>`);
  if (!editor.open) return;
  for (const item of sections.querySelectorAll('[data-prep-section]')) item.setAttribute('aria-pressed','false');
  const body = content.querySelector('.prep-workspace');
  if (!body) return;
  const step = editor.steps[editor.selected];
  const proof = JSON.stringify(editor.steps) === JSON.stringify(state.recipe.preview?.steps) ? state.recipe.preview : null;
  const review = proof?.result;
  const names = [...new Set([
    ...state.dataset.fields.map(f=>f.name), ...editor.steps.slice(0,editor.selected).map(s=>s.value.name).filter(Boolean),
    ...(review?.steps[editor.selected-1]?.output_fields || []), ...(step?.columns || [])
  ])];
  const field = (key,label,value='', type='text') => `<label>${label}<input data-recipe-setting="${key}" type="${type}" value="${esc(value)}"></label>`;
  const groups = [...new Set(Object.values(catalog).map(entry=>entry[0]))];
  let controls = '';
  if (step) {
    const [, cols, setting, options] = catalog[step.operation], values = step.value;
    if (cols === 'multiple') {
      controls += `<fieldset><legend>Columns in output order</legend>
        ${step.columns.map((name,i) => `<div class="recipe-column"><span>${esc(name)}</span><button type="button" class="text-link" aria-label="Move ${esc(name)} up" data-recipe-column-up="${i}" ${i?'':'disabled'}>↑</button><button type="button" class="text-link" aria-label="Remove ${esc(name)}" data-recipe-column-remove="${i}">×</button></div>`).join('')}
        ${recipeSelect('add-column','Add column',names.filter(name=>!step.columns.includes(name)),'','Choose column')}</fieldset>`;
    } else if (cols !== 'none') {
      controls += recipeSelect('column','Column',names,step.columns[0],cols==='optional'?'All columns':'Choose column');
    }
    if (options.length) controls += recipeSelect(setting,{method:'Method', operator:'Operator', part:'Extract', mode:'Mode', case:'Letter case'}[setting] || setting,options,values[setting]);
    if (step.operation==='Fill missing' && values.method==='constant') controls += field('constant','Replacement value',values.constant);
    if (step.operation==='Discretize feature') controls += field('bins','Bins',values.bins,'number');
    if (setting==='threshold') controls += field('threshold','Minimum missing share (0 to 1)',values.threshold,'number');
    if (setting==='seed') controls += field('seed','Random seed',values.seed,'number');
    if (setting==='bounds') controls += field('lower','Lower bound',values.lower) + field('upper','Upper bound',values.upper);
    if (step.operation==='Calculate feature') controls += recipeSelect('other','Second column',names,values.other,'Choose column');
    if (['Calculate feature','Extract date part'].includes(step.operation)) controls += field('name','New column name',values.name);
    controls = `<h3>${esc(step.operation)}</h3><label class="recipe-enabled"><input type="checkbox" data-recipe-setting="enabled" ${step.enabled?'checked':''}> Enabled</label>${controls}
      <div class="actions">${recipeButton('Move up','up',!editor.selected)}${recipeButton('Move down','down',editor.selected===editor.steps.length-1)}${recipeButton('Duplicate','duplicate',editor.steps.length>=32)}${recipeButton('Delete','delete')}</div>`;
  }
  body.outerHTML = `<section class="recipe-workbench">
    <p class="hint">Dataset edits use the active data. For leakage-safe evaluation, fit learned transforms in Model preprocessing.</p>
    <div class="recipe-grid">
      <section class="panel recipe-pane"><h2>Operations</h2><input type="search" data-recipe-search value="${esc(editor.search)}" placeholder="Search operations" aria-label="Search preprocessing operations">
      <div class="recipe-catalog">${groups.map(group=>`<section data-recipe-group><h3>${esc(group)}</h3>
        ${Object.entries(catalog).filter(([,entry])=>entry[0]===group).map(([name])=>
        `<button type="button" class="text-link" data-recipe-add="${esc(name)}" ${editor.steps.length>=32?'disabled':''}>${esc(name)} ${icon('plus')}</button>`).join('')}</section>`).join('')}</div></section>
      <section class="panel recipe-pane"><h2>Pipeline</h2>
        <div class="recipe-list">${editor.steps.map((item,i) => {
          const status=review?.steps[i];
          const sizes=status?.status==='Ready'?` · ${status.before_rows} → ${status.after_rows} rows · ${status.before_columns} → ${status.after_columns} columns`:'';
          return `<button type="button" class="recipe-step" data-recipe-step="${i}" aria-pressed="${i===editor.selected}">
            <strong>${i+1}. ${esc(item.operation)}</strong><small>${esc(item.columns.join(', ')||'All rows')}${item.enabled?sizes:' · Disabled'}</small></button>`;
        }).join('') || '<p class="subtle">Add an operation to start.</p>'}</div>
        <div class="actions">${recipeButton('Undo','undo',!recipeUndo.length)}${recipeButton('Redo','redo',!recipeRedo.length)}
        ${recipeButton('Open recipe','load')}${recipeButton('Save recipe','save',!editor.steps.length)}</div>
      </section>
      <section class="panel recipe-pane recipe-config"><h2>Step settings</h2>${controls || '<p class="subtle">Select a step to configure it.</p>'}</section>
    </div>
    <div class="actions recipe-preview-actions">${recipeButton('Preview selected step','preview-step',!editor.steps.length)}
      ${recipeButton('Preview pipeline','preview',!editor.steps.length,true)}
      ${proof && proof.selected===null?recipeButton('Apply pipeline','apply',false,true):''}</div>
    ${review?`<section class="panel recipe-pane"><h2>${proof.selected===null?'Pipeline preview':`Step ${proof.selected+1} preview`}</h2>
      <p>${num(review.summary.before_rows)} → ${num(review.summary.after_rows)} rows · ${review.summary.before_columns} → ${review.summary.after_columns} columns · ${review.summary.before_missing} → ${review.summary.after_missing} missing cells</p>
      <div class="recipe-tables"><div><h3>Before</h3>${prepTable(review.before,[],'Row')}</div><div><h3>After</h3>${prepTable(review.after,[],'Row')}</div></div></section>`:''}
    ${!review && state.preprocessing?.last_result ? `<section class="panel prep-review"><div class="panel-head"><h2>Preprocessed Result · Before & After</h2>${button('Dismiss','close','preprocess_result_dismiss',false,state.busy)}</div><div class="panel-body">${typeof renderBeforeAfterView==='function'?renderBeforeAfterView(state.preprocessing.last_result,'applied'):''}</div></section>` : ''}
  </section>`;
  filterRecipe();
}

function recipeButton(label, id, disabled=false, primary=false) {
  return `<button type="button" class="button ${primary?'primary':''}" data-recipe-action="${id}" ${disabled||state.busy?'disabled':''}>${label}</button>`;
}

function filterRecipe() {
  const phrase=recipeEditor.search.trim().toLowerCase();
  for (const group of document.querySelectorAll('[data-recipe-group]')) {
    const category=group.querySelector('h3').textContent.toLowerCase();
    const buttons=[...group.querySelectorAll('button')];
    for (const item of buttons) item.hidden=![item.textContent.toLowerCase(),category].some(text=>text.includes(phrase));
    group.hidden=buttons.every(item=>item.hidden);
  }
}

document.addEventListener('click', event => {
  const editor=recipeEditor;
  if (event.target.closest('[data-prep-section]') && editor.open) {
    editor.open=false;
    render();
  }
  const hit=event.target.closest('[data-recipe-action],[data-recipe-step],[data-recipe-add],[data-recipe-column-up],[data-recipe-column-remove]');
  if (!hit || hit.disabled) return;
  const action=hit.dataset.recipeAction, selected=editor.selected;
  if (action==='show') {editor.open=true;render();return;}
  if (state.busy) return;
  if (action==='undo' || action==='redo') {
    const [from,to]=action==='undo'?[recipeUndo,recipeRedo]:[recipeRedo,recipeUndo];
    const previous=from.pop();
    if (previous) {
      to.push({steps:structuredClone(editor.steps),selected:editor.selected});
      Object.assign(editor,previous);
      render();
    }
    return;
  }
  if (hit.dataset.recipeAdd) {
    recordRecipeEdit();
    const operation=hit.dataset.recipeAdd;
    const [,,setting,options]=state.recipe.catalog[operation];
    const value={};
    if (options.length) value[setting]=options[0];
    if (setting==='threshold') value.threshold=.5;
    if (setting==='seed') value.seed=42;
    if (operation==='Discretize feature') value.bins=5;
    editor.steps.push({operation,columns:[],value,enabled:true});
    editor.selected=editor.steps.length-1;
  } else if (hit.dataset.recipeStep !== undefined) {
    editor.selected=Number(hit.dataset.recipeStep);
  } else if (hit.dataset.recipeColumnRemove !== undefined || hit.dataset.recipeColumnUp !== undefined) {
    recordRecipeEdit();
    const cols=editor.steps[selected].columns;
    if (hit.dataset.recipeColumnRemove !== undefined) cols.splice(Number(hit.dataset.recipeColumnRemove),1);
    else {
      const i=Number(hit.dataset.recipeColumnUp);
      [cols[i-1],cols[i]]=[cols[i],cols[i-1]];
    }
  } else if (action==='delete') {
    recordRecipeEdit();
    editor.steps.splice(selected,1);
    editor.selected=Math.max(0,Math.min(selected,editor.steps.length-1));
  } else if (action==='duplicate') {
    recordRecipeEdit();
    editor.steps.splice(selected+1,0,structuredClone(editor.steps[selected]));
    editor.selected++;
  } else if (action==='up' || action==='down') {
    recordRecipeEdit();
    const next=selected+(action==='up'?-1:1);
    [editor.steps[selected],editor.steps[next]]=[editor.steps[next],editor.steps[selected]];
    editor.selected=next;
  } else if (action==='load' || action==='save') {
    cmd(action==='load'?'recipe_load':'recipe_save',{steps:editor.steps});return;
  } else if (action==='preview' || action==='preview-step' || action==='apply') {
    cmd(action==='apply'?'recipe_apply':'recipe_review',{steps:editor.steps,selected:action==='preview-step'?selected:null});return;
  }
  render();
},true);
document.addEventListener('input', event => {
  if (!event.target.hasAttribute('data-recipe-search')) return;
  recipeEditor.search=event.target.value;
  filterRecipe();
});
document.addEventListener('change', event => {
  const field=event.target.dataset.recipeSetting;
  const step=recipeEditor.steps[recipeEditor.selected];
  if (!field || !step) return;
  recordRecipeEdit();
  const value=event.target.value;
  if (field==='enabled') step.enabled=event.target.checked;
  else if (field==='column') step.columns=value?[value]:[];
  else if (field==='add-column') {if(value) step.columns.push(value);}
  else step.value[field]=event.target.type==='number' ? (value===''?null:Number(value)) : value;
  if (event.target.type==='text' || event.target.type==='number') {
    document.querySelector('[data-recipe-action="apply"]')?.remove();
    document.querySelector('.recipe-tables')?.closest('section')?.remove();
    const undo = document.querySelector('[data-recipe-action="undo"]');
    const redo = document.querySelector('[data-recipe-action="redo"]');
    if (undo) undo.disabled = false;
    if (redo) redo.disabled = true;
  } else render();
});
