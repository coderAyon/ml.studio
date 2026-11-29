// A compact, local Python notebook surface. Cell code is only sent to Python on Run.
const codeLabDrafts = new Map();
let codeLabActiveCell = null;
let codeLabPackageDraft = '';
let codeLabProjectNameDraft = '';
let codeLabProjectTaskDraft = 'classification';
let codeLabProjectTargetDraft = '';
let codeLabProjectDatasetKey = null;

function codeLabOutput(output, cellId) {
  if (output.kind === 'stream') return `<pre class="code-stream ${output.name === 'stderr' ? 'stderr' : ''}">${esc(output.text)}</pre>`;
  if (output.kind === 'package_install') {
    const success = output.status === 'installed', running = output.status === 'installing', cancelled = output.status === 'cancelled';
    const heading = running ? `Installing ${output.package}…` : success ? `${output.package} installed` : cancelled ? `Installation cancelled` : `Could not install ${output.package}`;
    const note = running ? 'This cell is using ML Studio’s Python environment.' : success && output.needs_restart ? 'Restart the kernel before importing this package. Restarting clears variables and other cell outputs.' : success ? 'The package will be available when the kernel starts.' : cancelled ? 'Pip may have installed some files before stopping. Check the environment before retrying.' : 'Review the pip output and try again.';
    return `<section class="code-package-cell-result ${success ? 'success' : running ? 'running' : cancelled ? 'cancelled' : 'error'}"><b>${esc(heading)}</b><p>${esc(note)}</p>${output.text ? `<details><summary>Package installer output</summary><pre>${esc(output.text)}</pre></details>` : ''}${success && output.needs_restart ? `<button class="button small" data-code-action="restart" ${state.busy ? 'disabled' : ''}>Restart kernel and load package</button>` : ''}</section>`;
  }
  if (output.kind === 'error') {
    const suggestion = output.suggestion ? `<section class="code-suggestion"><div><b>Suggested fix or next step</b><p>${esc(output.suggestion)}</p></div>${output.corrected_source ? `<details><summary>Preview suggested code</summary><pre>${esc(output.corrected_source)}</pre></details>` : ''}${output.corrected_source || (output.install_package && state.code_lab?.can_install_packages) ? `<div class="code-suggestion-actions">${output.corrected_source ? `<button class="button small" data-code-action="apply-suggestion" data-cell-id="${esc(cellId)}" ${state.busy ? 'disabled' : ''}>Use suggestion</button>` : ''}${output.install_package && state.code_lab?.can_install_packages ? `<button class="button small" data-code-action="install-package" data-package="${esc(output.install_package)}" ${state.busy ? 'disabled' : ''}>Install ${esc(output.install_package)}</button>` : ''}</div>` : ''}</section>` : '';
    return `${suggestion}<details class="code-error"><summary>Technical details · ${esc(output.name || 'Python error')}</summary><pre>${esc(output.text)}</pre></details>`;
  }
  if (output.kind === 'table') {
    const head = (output.columns || []).map(value => `<th>${esc(value)}</th>`).join('');
    const rows = (output.rows || []).map(row => `<tr>${row.map(value => `<td>${esc(value === null ? 'NaN' : value)}</td>`).join('')}</tr>`).join('');
    const total = `${num(output.rows_total || 0)} rows · ${num(output.columns_total || (output.columns || []).length)} columns`;
    return `<div class="code-table-wrap"><div class="code-output-caption">${total}${output.truncated ? ' · preview limited to 40 × 14' : ''}</div><div class="table-scroll"><table><thead><tr>${head}</tr></thead><tbody>${rows}</tbody></table></div></div>`;
  }
  if (output.kind === 'image' && output.mime === 'image/png' && /^[A-Za-z0-9+/=]+$/.test(output.data || '')) {
    return `<figure class="code-figure"><img src="data:image/png;base64,${output.data}" alt="${esc(output.alt || 'Python plot')}"><figcaption>${esc(output.alt || 'Python plot')}</figcaption></figure>`;
  }
  return `<pre class="code-result">${esc(output.text || '')}</pre>`;
}

function codeLabPackageManager() {
  const install = state.code_lab?.installation;
  let status = '';
  if (install?.status === 'installing') {
    status = `<p class="code-install-status" role="status">Installing <b>${esc(install.package)}</b> into this ML Studio Python environment. This can take a few minutes.</p>`;
  } else if (install?.status === 'installed') {
    status = `<p class="code-install-status success" role="status"><b>${esc(install.package)}</b> is installed.${install.needs_restart ? ' Restart the Code Lab kernel to load it. Restarting clears notebook variables and outputs.' : ' It will be available the next time the kernel starts.'}</p>${install.needs_restart ? `<button class="button small" data-code-action="restart">Restart kernel and load package</button>` : ''}`;
  } else if (install?.status === 'failed' || install?.status === 'cancelled') {
    status = `<p class="code-install-status error" role="status">${install.status === 'cancelled' ? 'Installation cancelled.' : `Could not install ${esc(install.package)}.`} You can review the pip output below.</p>`;
  }
  const body = state.code_lab?.can_install_packages
    ? `<label class="code-package-field">Python package name<input id="code-package-name" type="text" value="${esc(codeLabPackageDraft)}" placeholder="e.g. xgboost" autocomplete="off" spellcheck="false" ${state.busy ? 'disabled' : ''}></label><button class="button small primary" data-code-action="install-input-package" ${state.busy ? 'disabled' : ''}>${install?.status === 'installing' ? 'Installing…' : 'Install package'}</button><p class="hint">Enter one plain package name, such as <code>xgboost</code>. You can also run <code>!pip install xgboost</code> or <code>%pip install xgboost</code> in a Python cell. Internet may be needed; restart the kernel if it was running.</p>${status}${install?.output ? `<details class="code-install-log"><summary>Package installer output</summary><pre>${esc(install.output)}</pre></details>` : ''}`
    : `<p class="hint">This packaged build cannot add Python packages at runtime. The package must be added to the pinned dependencies and included in a new build.</p>`;
  return `<details class="code-package-manager" ${install ? 'open' : ''}><summary>＋ Add a Python package <span>Install into this workspace</span></summary><div class="code-package-body">${body}</div></details>`;
}

function codeLabCommandGuide() {
  const fields = state.dataset?.fields || [];
  const number = fields.find(field => field.kind === 'Numeric')?.name || 'numeric_column';
  const category = fields.find(field => field.kind !== 'Numeric')?.name || 'category_column';
  const any = fields[0]?.name || 'column_name';
  const quote = value => JSON.stringify(value);
  const examples = [
    ['Fill gaps automatically', 'Missing numbers use the median; categories use the most common value.', 'df = ml.fill_missing(df, strategy="auto")'],
    ['Fill with mean', 'Numeric columns only.', `df = ml.fill_missing(df, ${quote(number)}, strategy="mean")`],
    ['Fill with median', 'Numeric columns only; less sensitive to extreme values.', `df = ml.fill_missing(df, ${quote(number)}, strategy="median")`],
    ['Fill with mode', 'Use the most common value in a category column.', `df = ml.fill_missing(df, ${quote(category)}, strategy="mode")`],
    ['Drop a column', 'Drop one column or pass a list of names.', `df = ml.drop_column(df, ${quote(any)})`],
    ['Keep selected columns', 'Pass a list to keep only those columns.', `df = ml.keep_columns(df, [${quote(any)}])`],
    ['Replace a value', 'Replace exact matches in one column.', `df = ml.replace_values(df, ${quote(category)}, "old_value", "new_value")`],
    ['Map Yes/No to 0/1', 'Edit the column and labels to match your CSV. Unknown labels are reported, not silently dropped.', `df = ml.map_values(df, ${quote(category)}, {"No": 0, "Yes": 1})`],
    ['Remove duplicate rows', 'Keeps the first copy by default.', 'df = ml.remove_duplicates(df)'],
    ['Drop rows with gaps', 'Only checks the columns you pass.', `df = ml.drop_missing_rows(df, columns=[${quote(any)}])`],
    ['Scale numeric values', 'Choose minmax, standard, or robust.', `df = ml.normalize(df, [${quote(number)}], method="minmax")`],
    ['Encode categories', 'Create numeric one-hot columns.', `df = ml.one_hot_encode(df, ${quote(category)})`],
    ['Cap unusual values', 'Use 1.5 × IQR limits; keeps the rows.', `df = ml.cap_outliers(df, [${quote(number)}])`],
    ['Remove unusual rows', 'Use 1.5 × IQR limits; review before relying on this choice.', `df = ml.drop_outliers(df, [${quote(number)}])`],
    ['Convert a column', 'Use numeric, integer, string, category, datetime, or boolean.', `df = ml.convert_type(df, ${quote(any)}, "numeric")`],
    ['Rename a column', 'Renames one column without changing other values.', `df = ml.rename_column(df, ${quote(any)}, "new_name")`],
    ['Log transform', 'Uses log1p and requires non-negative values.', `df = ml.log_transform(df, [${quote(number)}])`],
  ];
  return `<details class="code-command-guide"><summary>${icon('spark')}ML data-preparation commands <span>Drop · fill · replace · scale · encode · outliers</span></summary><div class="code-command-body"><p>Load your CSV first with <b>Insert source CSV read code</b> and run it. These commands return a new DataFrame; assign it back to <code>df</code>. The original CSV and ML Studio dataset stay unchanged.</p><p>Preloaded: <code>pd</code>, <code>np</code>, <code>plt</code>, and <code>ml</code>. Core imports include SciPy, scikit-learn, seaborn, and statsmodels. Other installed Python packages can be imported normally.</p><div class="code-command-grid">${examples.map(([label,help,source]) => `<button class="code-command-example" data-code-action="insert-snippet" data-code-snippet="${esc(source)}"><b>${esc(label)}</b><small>${esc(help)}</small><code>${esc(source)}</code></button>`).join('')}</div><button class="text-link code-help-example" data-code-action="insert-snippet" data-code-snippet="ml.help()">Insert full command reference · <code>ml.help()</code></button></div></details>`;
}

function codeLabProjectTools() {
  const dataset = state.dataset;
  const fields = dataset?.fields || [];
  const projectKey = dataset?.revision_id || null;
  if (projectKey !== codeLabProjectDatasetKey) {
    codeLabProjectDatasetKey = projectKey;
    const baseName = dataset?.name?.replace(/\.[^.]+$/, '') || '';
    codeLabProjectNameDraft = baseName ? `${baseName} ML project` : '';
    codeLabProjectTargetDraft = fields.some(field => field.name === state.target) ? state.target : (fields[0]?.name || '');
  }
  const task = codeLabProjectTaskDraft;
  const selectedTarget = fields.some(field => field.name === codeLabProjectTargetDraft)
    ? codeLabProjectTargetDraft : (fields.some(field => field.name === state.target) ? state.target : (fields[0]?.name || ''));
  const project = state.code_lab?.project;
  const savedArtifacts = project?.artifacts || [];
  const projectStatus = project
    ? `<div class="code-project-active"><span class="code-project-status-dot"></span><div><b>${esc(project.name)}</b><small>${esc(project.task)}${project.target ? ` · outcome: ${esc(project.target)}` : ''} · ${num(project.rows || 0)} rows × ${num(project.columns || 0)} columns</small>${savedArtifacts.length ? `<small>Saved outputs: ${savedArtifacts.map(item => esc(item.name)).join(' · ')}</small>` : ''}</div><span class="code-project-path">Local notebook autosaves after a cell runs</span></div>`
    : `<p class="hint">A guided project creates real notebook cells and a local copy of the active dataset. Review every cell before running it.</p>`;
  const targetOptions = fields.map(field => `<option value="${esc(field.name)}" ${field.name === selectedTarget ? 'selected' : ''}>${esc(field.name)}${field.kind === 'Numeric' ? ' · number' : ' · category'}</option>`).join('');
  return `<details class="code-project-starter"><summary>${icon('code')}Start a complete ML project <span>Data checks · preprocessing · training · results</span></summary><div class="code-project-body"><p>Generate a reusable, dataset-aware notebook. Supervised starters compare models on training folds and hold the final test rows back for one evaluation. Clustering creates a separate unsupervised path.</p><div class="code-project-fields"><label>Project name<input id="code-project-name" maxlength="80" value="${esc(codeLabProjectNameDraft)}" placeholder="e.g. Customer churn study" ${state.busy || !dataset ? 'disabled' : ''}></label><label>Project goal<select id="code-project-task" ${state.busy || !dataset ? 'disabled' : ''}><option value="classification" ${task === 'classification' ? 'selected' : ''}>Classification · predict a category</option><option value="regression" ${task === 'regression' ? 'selected' : ''}>Regression · predict a number</option><option value="clustering" ${task === 'clustering' ? 'selected' : ''}>Clustering · discover groups</option></select></label><label id="code-project-target-wrap" ${task === 'clustering' ? 'hidden' : ''}>Outcome column<select id="code-project-target" ${state.busy || !dataset || !fields.length ? 'disabled' : ''}>${targetOptions || '<option value="">Import a dataset first</option>'}</select></label><button class="button primary" data-code-action="project-create" ${state.busy || !state.code_lab?.can_create_project ? 'disabled' : ''}>Create project notebook</button></div>${projectStatus}</div></details>`;
}

function renderCodeLab(extraPanel = "") {
  const cells = state.code_lab?.cells || [];
  const importedFile = state.code_lab?.imported_file;
  const present = new Set(cells.map(cell => cell.id));
  for (const id of [...codeLabDrafts.keys()]) if (!present.has(id)) codeLabDrafts.delete(id);
  for (const cell of cells) if (!codeLabDrafts.has(cell.id)) codeLabDrafts.set(cell.id, cell.source || '');
  if (!present.has(codeLabActiveCell)) codeLabActiveCell = cells.find(cell => cell.type === 'code')?.id || cells[0]?.id || null;
  const notebookActions = `<button class="button small" data-code-action="project-open" ${state.busy ? 'disabled' : ''}>Open project ZIP</button><button class="button small" data-code-action="project-export" ${state.busy || !state.code_lab?.project ? 'disabled' : ''}>Save project ZIP</button><button class="button small" data-code-action="import" ${state.busy ? 'disabled' : ''}>Open .ipynb</button><button class="button small" data-code-action="export" ${state.busy ? 'disabled' : ''}>Save .ipynb</button>`;
  const importedFileCard = importedFile ? `<section class="code-imported-file"><span class="code-imported-file-icon">${icon('file')}</span><div><small>OPEN IN CODE LAB · ${esc(importedFile.kind)}</small><b title="${esc(importedFile.name)}">${esc(importedFile.name)}</b></div><button class="button small" data-code-action="remove-imported-file" ${state.busy ? 'disabled' : ''}>Remove from Code Lab</button></section>` : '';
  const tools = `<div class="code-toolbar"><div class="actions"><button class="button small" data-code-action="add-code" ${state.busy || cells.length >= 100 ? 'disabled' : ''}>＋ Python cell</button><button class="button small" data-code-action="add-note" ${state.busy || cells.length >= 100 ? 'disabled' : ''}>＋ Note</button>${state.dataset?.source ? `<button class="text-link" data-code-action="insert-source" ${state.busy ? 'disabled' : ''}>Insert source CSV read code</button>` : ''}</div><div class="actions"><span class="code-kernel ${state.code_lab?.kernel_running ? 'active' : ''}"><i></i>${state.code_lab?.kernel_running ? 'Kernel running' : 'Kernel starts on Run'}</span><button class="button small primary" data-code-action="run-all" ${state.busy || !cells.some(cell => cell.type === 'code') ? 'disabled' : ''}>${state.busy ? 'Running…' : 'Run all'}</button><button class="button small" data-code-action="restart" ${state.busy ? 'disabled' : ''}>Restart kernel</button><button class="button small" data-code-action="clear" ${state.busy ? 'disabled' : ''}>Clear outputs</button></div></div>`;
  const body = cells.map((cell, index) => {
    const code = cell.type === 'code';
    const output = (cell.outputs || []).map(item => codeLabOutput(item, cell.id)).join('');
    const packageStatus = (cell.outputs || []).find(item => item.kind === 'package_install')?.status;
    const count = packageStatus ? (packageStatus === 'installed' ? '[pip ✓]' : packageStatus === 'installing' ? '[pip …]' : packageStatus === 'cancelled' ? '[pip ‖]' : '[pip !]') : cell.execution_count ? `[${num(cell.execution_count)}]` : '[ ]';
    const source = codeLabDrafts.get(cell.id) ?? cell.source ?? '';
    const stale = source !== (cell.source || '');
    return `<section class="code-cell ${code ? 'python' : 'markdown'} ${stale ? 'stale' : ''}" data-code-cell="${esc(cell.id)}"><header class="code-cell-head"><span class="code-cell-count">${count}</span><span class="code-cell-kind">${code ? 'Python' : 'Markdown note'}</span><span class="code-cell-spacer"></span>${code ? `<button class="button small" data-code-action="run" data-cell-id="${esc(cell.id)}" ${state.busy ? 'disabled' : ''}>▶ Run</button><span class="code-shortcut">Shift+Enter</span>` : ''}<button class="icon-button" data-code-action="move-up" data-cell-id="${esc(cell.id)}" title="Move cell up" ${state.busy || index === 0 ? 'disabled' : ''}>↑</button><button class="icon-button" data-code-action="move-down" data-cell-id="${esc(cell.id)}" title="Move cell down" ${state.busy || index === cells.length - 1 ? 'disabled' : ''}>↓</button><button class="icon-button" data-code-action="delete" data-cell-id="${esc(cell.id)}" title="Delete cell" ${state.busy || cells.length <= 1 ? 'disabled' : ''}>×</button></header><textarea class="code-editor" data-code-editor="${esc(cell.id)}" aria-label="${code ? 'Python code cell ' + (index + 1) : 'Markdown note cell ' + (index + 1)}" spellcheck="false" autocapitalize="off" autocomplete="off" ${state.busy ? 'disabled' : ''} placeholder="${code ? 'Write Python here. Use pd, np and plt, or import other installed packages.' : 'Write a Markdown note…'}">${esc(source)}</textarea>${output ? `<div class="code-output"><div class="code-stale-note">Output is from the previous version of this cell. Run it again to refresh.</div>${output}</div>` : ''}</section>`;
  }).join('');
  const files = studioDisclosure('notebook-files', icon('folder')+'Notebook files',
    `<div class="studio-file-actions">${notebookActions}</div>`, 'studio-file-menu');
  return title('Code Lab', 'Run Python cells in a shared local kernel.', files) + importedFileCard + extraPanel + codeLabPackageManager() + tools + `<div class="code-notebook">${body || '<div class="panel">Add a Python cell to begin.</div>'}</div>`;
}

const notebookTools = {
  notebook_snippets: {label: 'Notebook snippets', terms: 'insert Python pandas fill missing drop columns command examples', panel: codeLabCommandGuide},
  notebook_project: {label: 'Create project notebook', terms: 'guided project starter classification regression clustering ZIP', panel: codeLabProjectTools}
};

window.studioPages.code_lab = () => renderCodeLab();
for (const [page, tool] of Object.entries(notebookTools)) {
  window.studioPages[page] = () => {
    const template = document.createElement('template');
    template.innerHTML = tool.panel();
    template.content.querySelector('details').open = true;
    const back = pageButton('Back to notebook', 'arrow', 'code_lab');
    return renderCodeLab(back + template.innerHTML);
  };
}
const codeLabGroup = minimalGroup;
const codeLabNavIndex = minimalNavigation.findIndex(([id]) => id === 'advanced');
minimalNavigation.splice(codeLabNavIndex < 0 ? minimalNavigation.length : codeLabNavIndex, 0, ['code_lab', 'code', 'Code Lab']);
minimalGroup = function (page) { return page === 'code_lab' || notebookTools[page] ? 'code_lab' : codeLabGroup(page); };
const codeLabLabel = minimalLabel;
minimalLabel = function (page) { return notebookTools[page]?.label || (page === 'code_lab' ? 'Code Lab' : codeLabLabel(page)); };

function codeLabCellsForSave() {
  return (state.code_lab?.cells || []).map(cell => ({ id: cell.id, type: cell.type, source: codeLabDrafts.get(cell.id) ?? cell.source ?? '' }));
}

document.addEventListener('input', event => {
  if (event.target.id === 'code-package-name') codeLabPackageDraft = event.target.value;
  if (event.target.id === 'code-project-name') codeLabProjectNameDraft = event.target.value;
  const editor = event.target.closest('[data-code-editor]');
  if (editor) {
    codeLabDrafts.set(editor.dataset.codeEditor, editor.value);
    codeLabActiveCell = editor.dataset.codeEditor;
    const saved = state.code_lab?.cells.find(cell => cell.id === editor.dataset.codeEditor)?.source ?? '';
    editor.closest('.code-cell')?.classList.toggle('stale', editor.value !== saved);
  }
}, true);
document.addEventListener('change', event => {
  if (event.target.id === 'code-project-task') {
    codeLabProjectTaskDraft = event.target.value;
    const target = document.querySelector('#code-project-target-wrap');
    if (target) target.hidden = codeLabProjectTaskDraft === 'clustering';
  }
  if (event.target.id === 'code-project-target') codeLabProjectTargetDraft = event.target.value;
}, true);
document.addEventListener('focusin', event => {
  const editor = event.target.closest('[data-code-editor]');
  if (editor) codeLabActiveCell = editor.dataset.codeEditor;
}, true);
document.addEventListener('keydown', event => {
  const editor = event.target.closest('[data-code-editor]');
  if (!editor) return;
  if (event.key === 'Enter' && (event.shiftKey || (event.ctrlKey && event.shiftKey))) {
    event.preventDefault();
    editor.closest('.code-cell')?.querySelector('[data-code-action="run"]')?.click();
    return;
  }
  if (event.key !== 'Tab') return;
  event.preventDefault();
  const start = editor.selectionStart, end = editor.selectionEnd;
  editor.setRangeText('    ', start, end, 'end');
  editor.dispatchEvent(new Event('input', { bubbles: true }));
}, true);
document.addEventListener('click', event => {
  const button = event.target.closest('[data-code-action]');
  if (!button) return;
  event.preventDefault();
  event.stopImmediatePropagation();
  const action = button.dataset.codeAction, id = button.dataset.cellId;
  if (action === 'add-code') return cmd('code_add_cell', { type: 'code' });
  if (action === 'add-note') return cmd('code_add_cell', { type: 'markdown' });
  if (action === 'delete') return cmd('code_delete_cell', { id });
  if (action === 'move-up') return cmd('code_move_cell', { id, direction: 'up' });
  if (action === 'move-down') return cmd('code_move_cell', { id, direction: 'down' });
  if (action === 'run') return cmd('code_run_cell', { id, source: codeLabDrafts.get(id) ?? '' });
  if (action === 'install-package') return cmd('code_install_package', { package: button.dataset.package });
  if (action === 'install-input-package') {
    const input = document.querySelector('#code-package-name');
    const packageName = input?.value.trim() || '';
    if (!packageName) return toast('Enter a Python package name first.', 'error');
    codeLabPackageDraft = packageName;
    return cmd('code_install_package', { package: packageName });
  }
  if (action === 'apply-suggestion') {
    const cell = (state.code_lab?.cells || []).find(item => item.id === id && item.type === 'code');
    const suggestion = cell?.outputs?.find(item => item.kind === 'error' && item.corrected_source);
    if (!suggestion) return toast('There is no suggested code fix for this cell.', 'error');
    codeLabDrafts.set(id, suggestion.corrected_source);
    codeLabActiveCell = id;
    render();
    document.querySelector(`[data-code-editor="${CSS.escape(id)}"]`)?.focus();
    toast('Suggestion added to the cell. Review it, then click Run.');
    return;
  }
  if (action === 'run-all') return cmd('code_run_all', { cells: codeLabCellsForSave() });
  if (action === 'insert-snippet') {
    const cell = (state.code_lab?.cells || []).find(item => item.id === codeLabActiveCell && item.type === 'code') || (state.code_lab?.cells || []).find(item => item.type === 'code');
    if (!cell) return toast('Add a Python cell first.', 'error');
    const snippet = button.dataset.codeSnippet;
    const current = codeLabDrafts.get(cell.id) ?? cell.source ?? '';
    const source = current.trim() ? `${current.replace(/\s+$/, '')}\n${snippet}` : snippet;
    codeLabDrafts.set(cell.id, source);
    codeLabActiveCell = cell.id;
    render();
    const editor = document.querySelector(`[data-code-editor="${CSS.escape(cell.id)}"]`);
    editor?.focus();
    editor?.setSelectionRange(source.length, source.length);
    toast('Command added to the cell. Review it and click Run.');
    return;
  }
  if (action === 'import') return cmd('code_import');
  if (action === 'remove-imported-file') return cmd('code_remove_imported_file');
  if (action === 'export') return cmd('code_export', { cells: codeLabCellsForSave() });
  if (action === 'project-open') return cmd('code_project_open');
  if (action === 'project-export') return cmd('code_project_export', { cells: codeLabCellsForSave() });
  if (action === 'project-create') {
    const name = document.querySelector('#code-project-name')?.value.trim() || '';
    const task = document.querySelector('#code-project-task')?.value || 'classification';
    const target = document.querySelector('#code-project-target')?.value || '';
    if (!name) return toast('Enter a name for this ML project.', 'error');
    if (task !== 'clustering' && !target) return toast('Choose the outcome column this project should predict.', 'error');
    codeLabProjectNameDraft = name;
    codeLabProjectTaskDraft = task;
    codeLabProjectTargetDraft = target;
    return cmd('code_project_create', { name, task, target });
  }
  if (action === 'restart') return cmd('code_restart_kernel');
  if (action === 'clear') return cmd('code_clear_outputs');
  if (action === 'insert-source') {
    const cell = (state.code_lab?.cells || []).find(item => item.id === codeLabActiveCell && item.type === 'code') || (state.code_lab?.cells || []).find(item => item.type === 'code');
    if (!cell) return toast('Add a Python cell first.', 'error');
    const draft = codeLabDrafts.get(cell.id) ?? cell.source ?? '';
    const sample = `df = pd.read_csv(${JSON.stringify(state.dataset.source)})\ndf.head()`;
    codeLabDrafts.set(cell.id, draft ? `${draft.replace(/\s+$/, '')}\n\n${sample}` : sample);
    codeLabActiveCell = cell.id;
    render();
    document.querySelector(`[data-code-editor="${CSS.escape(cell.id)}"]`)?.focus();
    return;
  }
}, true);
