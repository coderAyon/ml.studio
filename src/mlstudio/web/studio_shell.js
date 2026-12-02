const studioModules = [
  ['home', 'grid', 'Home'], ['data', 'database', 'Data'],
  ['dataset_visuals', 'chart', 'Explore'], ['preprocessing', 'filter', 'Preprocessing'],
  ['models', 'brain', 'Model Lab'], ['results', 'box', 'Evaluation'], ['workflow', 'flow', 'Workflow'],
  ['code_lab', 'code', 'Code Lab']
];
const moduleTitles = Object.fromEntries(studioModules.map(([id,,label]) => [id,label]));
delete studentPages.home;
delete studentPages.data;
const evaluationTools = [
  ['results','box','Results'], ['history','history','Result history'], ['reliability','chart','Cross-validation'],
  ['model_diagnostics','chart','Diagnostics'], ['reports','report','Reports & exports']
];
const modelTools = [
  ['models','brain','Train'], ['safety','shield','Validation design'],
  ['association','layers','Association rules'], ['predictions','play','Saved models & predictions']
];
const studioDisclosures = new Set();

function studioDisclosure(id, label, body, cssClass = '') {
  return `<details class="studio-disclosure ${cssClass}" data-studio-disclosure="${id}" ${studioDisclosures.has(id)?'open':''}>
    <summary>${label}</summary>${body}</details>`;
}

document.addEventListener('toggle', event => {
  const id = event.target.dataset?.studioDisclosure;
  if (!id || !event.target.isConnected || event.target.classList.contains('studio-file-menu')) return;
  if (event.target.open) studioDisclosures.add(id);
  else studioDisclosures.delete(id);
  if (id === 'data-column-detail' && event.target.open && !event.target.querySelector('table')) render();
}, true);

function primaryModule(page) {
  if (evaluationTools.some(([id]) => id === page) || ['history','errors','impact','researchpack','reports'].includes(page)) return 'results';
  if (modelTools.some(([id]) => id === page)) return 'models';
  if (page === 'analytics') return 'dataset_visuals';
  if (page.startsWith('notebook_')) return 'code_lab';
  if (['advanced','toolkits'].includes(page)) return 'workflow';
  return page;
}

const studioBusinessNav = renderNav;
renderNav = function() {
  function item([page, glyph, label]) {
    const selected = primaryModule(view.page) === page;
    return `<button type="button" class="nav-item ${selected?'active':''}" data-page="${page}" ${selected?'aria-current="page"':''}>${icon(glyph)}<span>${label}</span></button>`;
  }
  if (state.business?.enabled) studioBusinessNav();
  else document.querySelector('#navigation').innerHTML = studioModules.map(item).join('');
  document.querySelector('.sidebar-bottom')?.replaceChildren();
  document.querySelectorAll('[data-icon]').forEach(el => {
    if (el.dataset.iconRendered !== el.dataset.icon) {
      el.innerHTML = icon(el.dataset.icon);
      el.dataset.iconRendered = el.dataset.icon;
    }
  });
};

function renderStudioHome() {
  const routes = {project:'home', dataset:'home', model:'predictions', workflow:'workflow'};
  const recents = [['project','Projects'],['dataset','Datasets'],['workflow','Workflows'],['model','Saved models']];
  const dataset = state.dataset;
  const tools = dataset
    ? button('Remove dataset','trash','remove_dataset',false,state.busy) +
      button('Open project','folder','open',false,state.busy) +
      button('Save project','download','save',false,state.busy)
    : '';
  const recentGroups = recents.filter(([kind]) => state.recent_files?.[kind]?.length);
  const recentFiles = recentGroups.map(([kind,label]) => `<section><h3>${label}</h3>${state.recent_files[kind].slice(0,5).map(file=>
      `<button type="button" class="text-link studio-recent-file" data-recent-kind="${kind}" data-recent-page="${routes[kind]}" data-recent-file="${esc(file.path)}" title="${esc(file.path)}" ${state.busy?'disabled':''}>${esc(file.name)}</button>`
    ).join('')}</section>`).join('');
  const recentRuns = state.experiments?.length ? `<section><h3>Recent experiments</h3>
    ${state.experiments.slice(0,4).map((run,index)=>`<button type="button" class="text-link studio-recent-file" data-experiment="${index}">${esc(run.algorithm)} · ${esc(run.created)}</button>`).join('')}</section>` : '';
  const recent = recentFiles || recentRuns
    ? studioDisclosure('recent','Recent work',`<div class="studio-recent">${recentFiles}${recentRuns}</div>`,'studio-home panel') : '';
  return title('Your workspace', '', dataset ? tools : '') + renderWorkspace() + recent;
}

const dataViews = [
  ['preview', 'rows', 'table', 'Data rows', 'Inspect, search and sort individual records.'],
  ['schema', 'profile', 'columns', 'Column profile', 'See each column’s type, missing values and statistics across the dataset.'],
  ['versions', 'history', 'history', 'History', 'Review changes applied to the dataset.']
];
function profilingTable(dataset) {
  const show = value => value == null ? '—' : esc(typeof value === 'number' ? value.toLocaleString(undefined,{maximumSignificantDigits:7}) : value);
  const showPercent = value => value == null ? '—' : esc(Number(value).toLocaleString(undefined,{maximumFractionDigits:1}));
  const showCompact = value => {
    if (value == null) return '—';
    if (typeof value === 'number') return esc(value.toLocaleString(undefined,{maximumSignificantDigits:6}));
    const numeric = Number(value);
    if (typeof value === 'string' && value.trim() !== '' && Number.isFinite(numeric) && /^-?\d+\.\d{5,}$/.test(value.trim())) {
      return esc(numeric.toLocaleString(undefined,{maximumSignificantDigits:6}));
    }
    return esc(value);
  };
  const excluded = state.preprocessing?.preparation?.excluded || [];
  const rows = dataset.fields.map(field => {
    const most = field.top_values[0]?.value;
    return `<tr><th scope="row">${esc(field.name)}</th><td><span class="studio-field-type">${esc(field.type)}</span></td>
    <td>${field.name === state.target ? 'Prediction target' : excluded.includes(field.name)?'Excluded input':esc(field.role_hint)}</td><td>${num(field.missing)} (${showPercent(field.missing_percent)}%)</td>
    ${['unique','mean','median','std','min','max'].map(k => `<td>${show(field[k])}</td>`).join('')}
    <td class="studio-profile-most" title="${esc(most ?? '')}">${showCompact(most)}</td><td class="studio-profile-top">${field.top_values.slice(0,4).map(item =>
    `<span class="studio-frequency" title="${esc(item.value)} · ${num(item.count)}">${showCompact(item.value)} · ${num(item.count)}</span>`).join('')}</td>
    <td><div class="actions studio-profile-actions"><select aria-label="Convert ${esc(field.name)}" data-convert-field="${esc(field.name)}" ${state.busy?'disabled':''}>
     <option value="">Convert type</option>${['numeric','text','category','datetime'].map(type=>`<option value="${type}">${type}</option>`).join('')}</select>
    ${field.kind==='Numeric'?`<button type="button" class="text-link" data-profile-chart="${esc(field.name)}" ${state.busy?'disabled':''}>Distribution</button>`:''}</div></td></tr>`;
  }).join('');
  return `<div class="table-scroll studio-profile-table" tabindex="0" role="region" aria-label="Column statistics"><table><thead><tr>${['Column','Type','Role','Missing','Distinct','Mean','Median','Std. deviation','Minimum','Maximum','Most frequent','Top values','Actions'].map(label=>`<th scope="col">${label}</th>`).join('')}</tr></thead><tbody>${rows}</tbody></table></div>`;
}

function renderStudioData() {
  const d = state.dataset;
  const advancedImport = button('Advanced CSV import','settings','import_advanced',false,state.busy);
  if (!d) return title('Data', 'Import CSV, TSV, Excel, ARFF or JSON.',advancedImport) + noData();
  const fileActions = advancedImport + button('Export CSV','download','export_csv',false,state.busy) +
    button('Save project','folder','save',false,state.busy) +
    button('Remove dataset','trash','remove_dataset',false,state.busy);
  const tools =
    studioDisclosure('data-actions','Dataset actions',`<div class="studio-file-actions">${fileActions}</div>`,'studio-file-menu') +
    '<button type="button" class="button primary" data-page="dataset_visuals" data-visuals-tab="charts">Explore charts</button>';
  const [,id,,label,description] = dataViews.find(([key]) => key===view.dataTab) || dataViews[0];
  const tabs = dataViews.map(([key,id,glyph,label]) =>
    `<button type="button" class="button small" aria-controls="studio-data-view" aria-pressed="${view.dataTab===key}" data-studio-data-tab="${id}">${icon(glyph)}${label}</button>`).join('');
  const detail = (view.dataTab !== 'schema' || studioDisclosures.has('data-column-detail'))
    ? renderWorkspaceTable(false)
    : '<div class="studio-detail-placeholder"></div>';
  const body = view.dataTab==='schema' ? profilingTable(d) +
    studioDisclosure('data-column-detail','Inspect a single column',detail,'studio-profile-detail') : detail;
  const viewHeading = id === 'rows' ? '' :
    `\n       <header class="studio-data-view-heading"><h2 id="studio-data-view-title">${label}</h2><p>${description}</p></header>`;
  const viewLabelAttr = id === 'rows' ? `aria-label="${label}"` : 'aria-labelledby="studio-data-view-title"';
  return title('Data',esc(d.name),tools) +
    `<div class="studio-module-bar studio-data-tabs"><div class="actions" role="group" aria-label="Dataset views">${tabs}</div></div>
     <section id="studio-data-view" data-data-view="${id}" ${viewLabelAttr}>${viewHeading}
       ${body}
     </section>`;
}

let modelLabHoldoutRequest;

function modelLabHoldout(design) {
  const args = [state.dataset.revision_id, minimalModel.target, minimalModel.task === 'regression',
    easy.testSize, design.protocol, design.column];
  const key = JSON.stringify(args);
  if (modelLabHoldoutRequest?.key !== key) {
    const request = {key, result: null};
    modelLabHoldoutRequest = request;
    bridge.modelHoldoutPlan(...args, response => {
      if (modelLabHoldoutRequest !== request) return;
      request.result = JSON.parse(response);
      if (view.page === 'models') render();
    });
  }
  return modelLabHoldoutRequest.result;
}

function arrangeModelLab() {
  const layout = content.querySelector('.minimal-training-layout');
  if (!layout) return;
  const setup = layout.firstElementChild;
  const body = setup.querySelector('.panel-body');
  const fields = ['#minimal-task','#minimal-target','#minimal-algorithm'].map(selector => body.querySelector(selector).closest('.form-field'));
  fields.forEach((field,index) => {
    field.querySelector('label').textContent = ['Task','Column to predict','Algorithm'][index];
    field.querySelectorAll('p.hint,.easy-goal-note').forEach(note => note.remove());
  });

  const inputs = body.querySelector('.training-input-summary');
  const inputProblem = inputs.querySelector('[data-model-input-problem]');
  const missingAnswers = body.querySelector('[data-review-answer-gaps]')?.closest('.warning');
  const testShare = body.querySelector('#easy-test-size');
  const modelSearch = body.querySelector('#model-tune');
  const modelSettings = modelSearch.closest('.help-body');
  const compare = body.querySelector('.model-compare-panel');
  const run = body.querySelector('[data-action=simple_train]');
  const result = layout.querySelector('.minimal-evaluation');
  const hasResult = Boolean(state.model || state.comparison.length);
  const design = savedValidationDesign();
  const stratified = design.protocol === 'random' && minimalModel.task === 'classification';
  const designLabel = stratified ? 'Stratified holdout' : design.label;
  const rowCount = state.dataset.rows;
  const testLabel = design.protocol === 'random' ? 'Test split' :
    design.protocol === 'group' ? 'Test share of groups' : 'Test share of timestamps';
  const canCheckSplit = minimalModel.target && !inputProblem && !missingAnswers;
  const splitPlan = canCheckSplit ? modelLabHoldout(design) : null;
  let splitSummary = '';
  if (inputProblem || missingAnswers) splitSummary = '<span>Resolve the training setup issue to check the split.</span>';
  else if (!minimalModel.target) splitSummary = '<span>Choose a target column to check the split.</span>';
  else if (!splitPlan) splitSummary = '<span>Checking the split…</span>';
  else if (splitPlan.error) splitSummary = `<span class="model-lab-split-note" data-split-error>${esc(splitPlan.error)}</span>`;
  else {
    splitSummary = `<span>Train <b>${num(splitPlan.train)} rows</b></span><span>Test <b>${num(splitPlan.test)} rows</b></span>`;
    if (splitPlan.missing_test_classes) {
      splitSummary += '<span class="model-lab-split-note">Some classes have no test rows. Try a different test share or add examples of rare classes.</span>';
    } else if (stratified) splitSummary += '<span class="model-lab-split-note">Keeps class proportions similar in both sets.</span>';
  }
  if (splitPlan?.error) run.disabled = true;
  const dataset = content.querySelector(':scope > .page-title p');
  if (dataset) dataset.textContent = `${state.dataset.name} · ${num(rowCount)} rows · ${num(state.dataset.columns)} columns`;

  layout.classList.add('model-lab-layout');
  setup.classList.add('model-lab-setup');
  setup.querySelector('.panel-head').innerHTML = '<h2>Training setup</h2>';
  body.innerHTML = `<div class="model-lab-workbench">
    <section class="model-lab-block" aria-labelledby="model-lab-model-heading">
      <div class="model-lab-block-heading">
        <h3 id="model-lab-model-heading">${icon('brain')}Model and inputs</h3>
      </div>
      <div class="studio-model-fields"></div>
    </section>
    <section class="model-lab-block" aria-labelledby="model-lab-validation-heading">
      <div class="model-lab-block-heading">
        <h3 id="model-lab-validation-heading">${icon('shield')}Validation</h3>
        ${pageButton('Validation design','settings','safety')}
      </div>
      <div class="model-lab-split">
        <div class="form-field"><label for="easy-test-size">${testLabel}</label></div>
        <div class="easy-training-plan" role="status">
          <strong>${esc(designLabel)}</strong>
          ${design.column ? `<span>${esc(design.column)}</span>` : ''}
          ${splitSummary}
        </div>
      </div>
      <div class="model-lab-parameters">
        <h3>${icon('settings')}Model parameters</h3>
        <div class="model-lab-parameter-fields"></div>
        ${modelSearch.disabled ? '' : '<p class="hint">Parameter search uses folds within the training split.</p>'}
      </div>
    </section>
  </div>
  <div class="model-lab-run">
    <div class="model-lab-run-status"></div>
    <div class="actions">${hasResult ? pageButton('Open Results','chart','results') : ''}</div>
  </div>`;

  body.querySelector('.studio-model-fields').append(...fields);
  body.querySelector('.studio-model-fields').after(inputs);
  const taskLabels = {classification:'Classification · category',regression:'Regression · number',clustering:'Clustering · groups'};
  for (const option of body.querySelector('#minimal-task').options) option.textContent = taskLabels[option.value] ?? option.textContent;
  if (minimalModel.task === 'classification') {
    fields[2].insertAdjacentHTML('beforeend','<small class="model-lab-target-hint">For Linear Regression, choose Regression under Task.</small>');
  } else if (minimalChosenAlgorithm() === 'Polynomial Regression') {
    fields[2].insertAdjacentHTML('beforeend','<small class="model-lab-target-hint">Fits quadratic terms and interactions between inputs.</small>');
  }
  const target = body.querySelector('#minimal-target');
  target.options[0].textContent = 'Choose a column';
  target.setAttribute('aria-describedby','studio-prediction-target-hint');
  target.insertAdjacentHTML('afterend','<small class="model-lab-target-hint" id="studio-prediction-target-hint">The target is the answer the model learns to predict.</small>');
  const split = body.querySelector('.model-lab-split .form-field');
  split.append(testShare);
  for (const option of testShare.options) {
    const share = Math.round(Number(option.value)*100);
    option.textContent = `${100-share}% train · ${share}% test`;
  }
  const parameterFields = body.querySelector('.model-lab-parameter-fields');
  parameterFields.append(...modelSettings.querySelector('.prep-settings-grid').children);
  const parameterLabels = {
    n_neighbors:'Neighbors (K)', max_depth:'Maximum depth', n_estimators:'Number of estimators',
    C:'Regularization (C)', alpha:'Alpha', l1_ratio:'L1 ratio'
  };
  for (const input of parameterFields.querySelectorAll('[data-model-param]')) {
    const label = parameterLabels[input.dataset.modelParam];
    if (label) input.labels[0].textContent = label;
  }
  const searchLabel = modelSearch.closest('label');
  const searchField = document.createElement('div');
  searchField.className = 'form-field';
  const searchTitle = document.createElement('label');
  searchTitle.setAttribute('for', modelSearch.id);
  searchTitle.textContent = 'Parameter search';
  if (modelSearch.disabled) modelSearch.value = '';
  searchField.append(searchTitle, modelSearch);
  searchLabel?.replaceWith(searchField);
  parameterFields.append(searchField);

  const status = body.querySelector('.model-lab-run-status');
  if (inputProblem) {
    if (rowCount > state.training_limits.max_rows) {
      inputProblem.classList.add('model-lab-warning-row');
      inputProblem.insertAdjacentHTML('beforeend','<button type="button" class="text-link" data-model-filter-rows>Filter rows in Preprocessing</button>');
    }
    status.append(inputProblem);
  }
  if (missingAnswers) status.append(missingAnswers);
  if (!inputProblem && !missingAnswers && !minimalModel.target) status.textContent = 'Choose a column to predict to start training.';
  studentSetText(run,state.busy?'Working…':'Train & test');
  body.querySelector('.model-lab-run .actions').append(run);

  if (compare) {
    result.insertAdjacentHTML('beforebegin',studioDisclosure('compare',
      `<span class="model-lab-compare-label">${icon('layers')}<span><strong>Compare algorithms</strong><small>Choose 2–6 algorithms</small></span></span>
       <span class="tag purple model-compare-count" aria-live="polite" data-compare-selected-count></span>`,
      '', 'model-lab-compare'));
    const disclosure = result.previousElementSibling;
    disclosure.append(compare);
    refreshCompareSelection();
  }
  if (hasResult) {
    result.id = 'studio-model-results';
    result.tabIndex = -1;
    result.querySelector('.panel-head').innerHTML = `<h2>${state.model ? 'Latest result' : 'Latest comparison'}</h2>`;
  } else result.remove();
  content.querySelector(':scope > .minimal-training-next')?.remove();
}

Object.assign(window.studioPages, {home:renderStudioHome, data:renderStudioData});
const shellPages = render;
render = function() {
  shellPages();
  if (!state) return;
  const page = view.page;
  if (page==='models' && content.querySelector('.model-lab-layout')) return;
  const module = primaryModule(page);
  const area = page.startsWith('business') ? 'business' : module;
  content.dataset.studioModule = area;
  content.dataset.studioPage = page;
  const crumb = document.querySelector('#breadcrumb-current');
  if (!page.startsWith('business')) {
    const label = {settings:'Settings', code_lab:'Code Lab', toolkits:'Weka & Orange'}[page];
    crumb.textContent = label || moduleTitles[module] || minimalLabel(page);
  }
  if (['dataset_visuals','models','preprocessing'].includes(page)) {
    const heading = content.querySelector(':scope > .page-title h1');
    if (heading) heading.textContent = moduleTitles[page];
  }
  if (page === 'dataset_visuals' && visualsHub.tab === 'charts' && state.dataset) {
    const sub = content.querySelector(':scope > .page-title p');
    if (sub) sub.textContent = `${state.dataset.name} · ${num(state.dataset.rows)} rows · ${num(state.dataset.columns)} columns · v${state.dataset.version}`;
  }
  const items = module==='models' ? modelTools : module==='results' ? evaluationTools : [];
  if (items.length) {
    const tools = items.map(([id,glyph,label]) => `<button type="button" class="button small" data-page="${id}" ${page===id?'aria-current="page"':''}>${icon(glyph)}${label}</button>`).join('');
    const extra = page === 'models' ? button('Open model','folder','load_model',false,state.busy) +
      button('Save model','download','save_model',false,state.busy||!state.model) : '';
    const toolbar = `<nav class="studio-module-bar" aria-label="${moduleTitles[module]} tools"><div class="actions">${tools}</div><div class="actions">${extra}</div></nav>`;
    const heading = content.querySelector(':scope > .page-title, :scope > .workspace-header');
    if (heading) heading.insertAdjacentHTML('afterend',toolbar);
    else content.insertAdjacentHTML('afterbegin',toolbar);
  }
  if (page==='models' && minimalModel.task!=='clustering') arrangeModelLab();
  if (page==='workflow') {
    const files = `<button type="button" class="button" data-flow-action="new" ${state.busy?'disabled':''}>New workflow</button>` +
      button('Open workflow','folder','workflow_definition_load',false,state.busy) +
      button('Save workflow','download','workflow_definition_save',false,state.busy) +
      button('Save project','folder','save',false,!state.dataset||state.busy);
    content.querySelector('.wf-heading .actions')?.insertAdjacentHTML('afterbegin',
      studioDisclosure('workflow-files','Workflow files',`<div class="studio-file-actions">${files}</div>`,'studio-file-menu'));
  }
  if (page==='preprocessing') {
    renderDatasetRecipe();
  }
  if (page==='predictions' && state.model) {
    content.querySelector('.studio-module-bar')?.insertAdjacentHTML('afterend',
      `<form class="studio-module-bar" id="studio-model-name"><label>Model name
       <input name="name" maxlength="120" required value="${esc(state.model.metadata.display_name || state.model.metadata.algorithm)}"></label>
       <button class="button" ${state.busy?'disabled':''}>Rename</button></form>`);
  }
  const heading = content.querySelector('.page-title, .wf-heading, .workspace-header');
  const copy = heading?.querySelector('h1')?.parentElement;
  if (copy && copy !== heading) {
    const list = area==='business' ? businessNav : studioModules;
    const glyph = list.find(([key]) => key===(area==='business'?page:area))?.[1] ||
      ({settings:'settings',analyzer:'shield'}[area] || 'layers');
    const identity = document.createElement('div');
    identity.className = 'studio-heading-identity';
    identity.innerHTML = `<span class="studio-heading-mark" aria-hidden="true">${icon(glyph)}</span>`;
    copy.before(identity);
    identity.append(copy);
    heading.classList.add('studio-heading');
    if (page==='data' && state.dataset && copy.querySelector('p')) copy.querySelector('p').textContent =
      `${state.dataset.name} · ${num(state.dataset.rows)} rows · ${num(state.dataset.columns)} columns · v${state.dataset.version}`;
  }
};

const sidebarToggle = document.getElementById('sidebar-toggle');
sidebarToggle.addEventListener('click', () => {
  const hidden = document.body.classList.toggle('sidebar-hidden');
  const label = hidden ? 'Show sidebar' : 'Hide sidebar';
  sidebarToggle.setAttribute('aria-expanded',String(!hidden));
  sidebarToggle.setAttribute('aria-label',label);
  sidebarToggle.title = label;
});

document.addEventListener('click', event => {
  if (event.target.closest('[data-model-filter-rows]')) openPrepareSection('filters');
  const fileMenu = content.querySelector('.studio-file-menu[open]');
  if (fileMenu && (!fileMenu.contains(event.target) || event.target.closest('[data-action],[data-flow-action],[data-code-action]'))) {
    fileMenu.open = false;
  }
  const recent = event.target.closest('[data-recent-kind]');
  if (recent && !state.busy) {
    cmd('open_recent',{kind:recent.dataset.recentKind,path:recent.dataset.recentFile});
    navigate(recent.dataset.recentPage);
  }
  const tab = event.target.closest('[data-studio-data-tab]');
  if (tab) {
    const next = dataViews.find(([,id])=>id===tab.dataset.studioDataTab)?.[0];
    if (!next || tab.getAttribute('aria-pressed')==='true') return;
    view.dataTab = next;
    if (view.page === 'data') render();
    else navigate('data');
    content.querySelector(`[data-studio-data-tab="${tab.dataset.studioDataTab}"]`)?.focus({preventScroll:true});
  }
  const chart = event.target.closest('[data-profile-chart]');
  if (chart && !state.busy) {
    dvSync();
    datasetVisual.kind = 'histogram';
    datasetVisual.x = chart.dataset.profileChart;
    visualsHub.tab = 'charts';
    dvDraw();
    navigate('dataset_visuals');
  }
});

document.addEventListener('keydown', event => {
  if (event.key !== 'Escape') return;
  const menu = content.querySelector('.studio-file-menu[open]');
  if (!menu || !menu.contains(document.activeElement)) return;
  menu.open = false;
  menu.querySelector('summary').focus();
});
document.addEventListener('change', event => {
  const column = event.target.dataset.convertField;
  if (column && event.target.value && !state.busy) {
    const operation = `Convert to ${event.target.value}`;
    recipeEditor.open = false;
    prepUI.previewSection = 'filters';
    openPrepareSection('filters');
    cmd('preprocess_preview',{operation,column});
  }
});
document.addEventListener('submit', event => {
  if (event.target.id !== 'studio-model-name') return;
  event.preventDefault();
  cmd('rename_model',{name:new FormData(event.target).get('name')});
});
