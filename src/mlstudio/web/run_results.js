// Results are keyed by saved run ID. Only the selected run loads its prediction rows.
const runResults = {
  selection: '',
  revision: 0,
  page: 0,
  evidence: null,
  metricSelection: {},
  metricPickerOpen: false,
  pendingPredictModelId: null,
};
const runNumberFormat = new Intl.NumberFormat(undefined, {maximumSignificantDigits: 7});
const runMetricLabels = {R2:'R²', 'Adjusted R2':'Adjusted R²'};
const runMetricUnits = {
  MAE:'Target units', MSE:'Squared target units', RMSE:'Target units',
  R2:'Unitless', 'Adjusted R2':'Unitless', MAPE:'Percent', 'Explained variance':'Unitless'
};

function runValue(value) {
  if (value == null) return '—';
  if (typeof value !== 'number') return esc(value);
  return (Math.abs(value) >= 1e8 || (value !== 0 && Math.abs(value) < 1e-4))
    ? value.toExponential(4) : runNumberFormat.format(value);
}

function selectedRunResult() {
  const runs = state.experiments.filter(item => item.result?.metadata?.algorithm && item.result?.metrics);
  const session = state.model?.metadata;
  let current = session && runs.find(({result:{metadata}}) =>
    ['algorithm','target','dataset_fingerprint','seconds'].every(key => session[key] === metadata[key]));
  if (session && !current) {
    current = {id:'session', algorithm:session.algorithm, result:state.model};
    runs.push(current);
  }
  // Saved history opens by explicit selection. Only a current model can open by default.
  const selected = runs.find(run => String(run.id) === runResults.selection) || current;
  const selection = selected ? String(selected.id) : '';
  if (selection !== runResults.selection) {
    runResults.selection = selection;
    runResults.page = 0;
    runResults.evidence = null;
  }
  return {runs, selected};
}

function holdoutMetricSelection(regression) {
  const task = regression ? 'regression' : 'classification';
  if (Object.prototype.hasOwnProperty.call(runResults.metricSelection, task)) {
    return runResults.metricSelection[task];
  }
  return state?.preferences?.holdout_metrics?.[task] ?? null;
}

function saveHoldoutMetricSelection(regression, selection) {
  const task = regression ? 'regression' : 'classification';
  runResults.metricSelection[task] = selection;
  const saved = {
    classification: holdoutMetricSelection(false),
    regression: holdoutMetricSelection(true),
    [task]: selection,
  };
  const payload = saved.classification === null && saved.regression === null ? null : saved;
  cmd('preferences', {holdout_metrics: payload});
}

function runMetricTable(result, regression) {
  const metrics = result.metrics;
  const entries = modelMetricOrder(metrics, regression);
  const selected = holdoutMetricSelection(regression);
  const shown = selected === null ? entries : entries.filter(([key]) => selected.includes(key));
  const task = regression ? 'regression' : 'classification';
  const countBadge = selected !== null ? ` (${shown.length}/${entries.length})` : '';
  const picker = `<details class="run-metric-picker" ${runResults.metricPickerOpen ? 'open' : ''}>
    <summary class="button small">${icon('filter')}Select metrics${countBadge}</summary>
    <div class="run-metric-picker-menu">
      <div class="run-metric-picker-actions">
        <button type="button" class="text-link" data-holdout-preset="all" data-holdout-task="${task}">Select all</button>
        <button type="button" class="text-link" data-holdout-preset="core" data-holdout-task="${task}">Core metrics</button>
      </div>
      <div class="run-metric-picker-list">
        ${entries.map(([key]) => {
          const checked = selected === null || selected.includes(key);
          return `<label><input type="checkbox" data-holdout-metric="${esc(key)}" data-holdout-task="${task}" ${checked ? 'checked' : ''}><span>${esc(runMetricLabels[key] || key)}</span></label>`;
        }).join('')}
      </div>
    </div>
  </details>`;
  return `<section class="panel run-metrics">
    <div class="panel-head"><div><h2>Holdout metrics</h2>${selected !== null ? `<p>Showing ${num(shown.length)} of ${num(entries.length)} metrics</p>` : ''}</div>${picker}</div>
    ${shown.length ? `<div class="table-scroll"><table><thead><tr><th scope="col">Metric</th><th scope="col">Value</th>
    ${regression ? '<th scope="col">Unit</th>' : ''}</tr></thead><tbody>
    ${shown.map(([key,value]) => `<tr><th scope="row">${esc(runMetricLabels[key] || key)}</th>
      <td>${value === null ? 'Unavailable' : regression && key !== 'MAPE'
        ? runValue(value) : modelMetricText(value, regression, key)}</td>
      ${regression ? `<td>${esc(runMetricUnits[key] || '—')}</td>` : ''}</tr>`).join('')}
    </tbody></table></div>` : `<div class="run-metric-empty"><p class="hint">No holdout metrics selected.</p><button type="button" class="button small" data-holdout-preset="all" data-holdout-task="${task}">Show all metrics</button></div>`}
    ${metrics['ROC-AUC note'] ? `<p class="hint run-metric-note">${esc(metrics['ROC-AUC note'])}</p>` : ''}</section>`;
}

function runClassification(result) {
  const metrics = result.metrics;
  const matrix = metrics['Confusion matrix'];
  if (!matrix?.length) return '';
  const labels = matrix.map((_, i) => metrics['Class labels']?.[i] ?? String(i));
  const report = metrics['Per-class report'] || {};
  const scores = labels.filter(label => report[label] && Number.isFinite(report[label].precision));
  return `<section class="panel run-classes">
    ${panelHead('Confusion matrix','Rows are actual classes. Columns are predicted classes.')}
    <div class="table-scroll">
      <table class="model-confusion-table"><thead><tr><th scope="col">Actual ↓ / Predicted →</th>
      ${labels.map(label => `<th scope="col">${esc(label)}</th>`).join('')}</tr></thead><tbody>
      ${matrix.map((row,i) => `<tr><th scope="row">${esc(labels[i])}</th>
        ${row.map((count,j) => `<td ${i === j && count ? 'class="run-diagonal"' : ''}>${num(count)}</td>`).join('')}
      </tr>`).join('')}</tbody></table>
    </div>
    ${scores.length ? `<details class="run-class-scores"><summary>Per-class precision, recall and F1</summary>
      <div class="table-scroll"><table><thead><tr>
        <th scope="col">Class</th><th scope="col">Precision</th><th scope="col">Recall</th>
        <th scope="col">F1</th><th scope="col">Support</th></tr></thead><tbody>
      ${scores.map(label => `<tr><th scope="row">${esc(label)}</th>
        ${['precision','recall','f1-score','support'].map(key =>
          `<td>${key === 'support' ? num(report[label][key]) : modelMetricText(report[label][key], false)}</td>`).join('')}</tr>`).join('')}
      </tbody></table></div></details>` : ''}
  </section>`;
}

function runDomain(values) {
  const low = Math.min(...values), high = Math.max(...values);
  if (low !== high) return [low, high];
  const pad = Math.abs(low) * .05 || 1;
  return [low - pad, high + pad];
}

function runChart(title, xLabel, yLabel, xDomain, yDomain, draw, caption) {
  const x = value => 77 + scatterCoordinate(value, ...xDomain) * 398;
  const y = value => 176 - scatterCoordinate(value, ...yDomain) * 148;
  const ticks = domain => Array.from({length:5}, (_,i) => scatterAt(...domain, i / 4));
  return `<figure class="run-chart"><h3>${title}</h3>
    <svg viewBox="0 0 500 225" role="img" aria-label="${title}">
      <path class="run-chart-axis" d="M77 27V177H475"/>
      ${ticks(yDomain).map(value => `<path class="run-chart-grid" d="M77 ${y(value)}H475"/>
        <text x="70" y="${y(value) + 4}" text-anchor="end">${runValue(value)}</text>`).join('')}
      ${ticks(xDomain).map(value => `<text x="${x(value)}" y="194" text-anchor="middle">${runValue(value)}</text>`).join('')}
      <text x="276" y="215" text-anchor="middle">${xLabel}</text>
      <text transform="translate(15 103) rotate(-90)" text-anchor="middle">${yLabel}</text>
      ${draw(x,y)}
    </svg><figcaption>${caption}</figcaption></figure>`;
}

function runRegressionCharts(rows) {
  const actuals = rows.map(([,actual]) => actual);
  const predicted = rows.map(([, ,prediction]) => prediction);
  const values = runDomain([...actuals,...predicted]);
  const residuals = rows.map(([,actual,prediction]) => actual - prediction);
  const domain = runDomain(residuals);
  const binCount = Math.min(20, Math.max(5, Math.ceil(Math.sqrt(rows.length))));
  const bins = Array(binCount).fill(0);
  for (const value of residuals) {
    bins[Math.min(binCount - 1, Math.floor(scatterCoordinate(value, ...domain) * binCount))]++;
  }
  const top = Math.ceil(Math.max(...bins) / 4) * 4;
  const sampleSize = Math.min(800, rows.length);
  const sample = Array.from({length:sampleSize}, (_,i) =>
    rows[Math.floor(i * rows.length / sampleSize)]);
  const scatter = runChart('Actual vs predicted', 'Actual value', 'Predicted value', values, values,
    (x,y) => `<path class="run-chart-reference" d="M${x(values[0])},${y(values[0])}L${x(values[1])},${y(values[1])}"/>
      ${sample.map(([,actual,prediction]) => `<circle class="run-chart-point" cx="${x(actual)}" cy="${y(prediction)}" r="2.5"/>`).join('')}`,
    sampleSize < rows.length ? `${num(sampleSize)} sampled of ${num(rows.length)} shown. The diagonal marks exact predictions.`
      : `${num(rows.length)} test rows. The diagonal marks exact predictions.`);
  const histogram = runChart('Residual distribution', 'Actual − predicted', 'Test rows', domain, [0,top],
    (x,y) => `${bins.map((count,index) => {
      const start = scatterAt(...domain, index / binCount);
      const end = scatterAt(...domain, (index + 1) / binCount);
      return `<rect class="run-chart-bin" x="${x(start) + 1}" y="${y(count)}" width="${x(end) - x(start) - 2}"
        height="${y(0) - y(count)}"><title>${runValue(start)} to ${runValue(end)} · ${num(count)} rows</title></rect>`;
    }).join('')}${domain[0] <= 0 && domain[1] >= 0
      ? `<path class="run-chart-reference" d="M${x(0)} 27V176"/>` : ''}`,
    `All ${num(rows.length)} test residuals. Positive values mean the model predicted too low.`);
  return `<div class="run-charts">${scatter}${histogram}</div>`;
}

function runPredictionTable(rows, total, regression) {
  if (!rows.length) return '';
  const size = 25, start = runResults.page * size;
  const end = Math.min(rows.length, start+size);
  const display = regression ? runValue : value => value == null ? '—' : esc(value);
  return `<div class="table-scroll"><table class="run-predictions">
    <thead><tr><th scope="col">Dataset row</th><th scope="col">Actual</th><th scope="col">Predicted</th>
      <th scope="col">${regression ? 'Residual' : 'Outcome'}</th>${regression ? '<th scope="col">Absolute error</th>' : ''}</tr></thead>
    <tbody>${rows.slice(start,end).map(([number,actual,prediction]) => {
      const error = regression ? actual - prediction : null;
      return `<tr><th scope="row">${num(number)}</th><td>${display(actual)}</td><td>${display(prediction)}</td>
        ${regression ? `<td>${runValue(error)}</td><td>${runValue(Math.abs(error))}</td>`
          : `<td>${actual === prediction ? 'Correct' : 'Incorrect'}</td>`}</tr>`;
    }).join('')}</tbody></table></div>
    <footer class="table-footer run-prediction-pages"><span>${num(start+1)}–${num(end)} of ${num(rows.length)}
      ${rows.length === total ? 'test rows' : 'saved rows'}</span><div class="actions">
      <button type="button" class="button small" data-run-rows-page="-1" ${start === 0 ? 'disabled' : ''}>Previous</button>
      <button type="button" class="button small" data-run-rows-page="1" ${end >= rows.length ? 'disabled' : ''}>Next</button>
    </div></footer>`;
}

function runEvidenceRows(selected) {
  if (runResults.evidence?.id === selected.id && runResults.evidence.rows) return runResults.evidence.rows;
  return selected.result.metadata.diagnostics?.records?.map(row => [row.csv_row,row.actual,row.predicted]) || [];
}

function renderRunEvidence(selected) {
  const {metadata,metrics} = selected.result;
  const regression = 'RMSE' in metrics;
  const evidence = runResults.evidence?.id === selected.id ? runResults.evidence : null;
  if (selected.id !== 'session' && !evidence?.loaded) {
    return '<p class="hint run-evidence-status" role="status">Loading saved test predictions…</p>';
  }
  const rows = runEvidenceRows(selected);
  const allRows = rows.length === metadata.test_rows;
  return `${evidence?.error ? `<p class="hint run-evidence-status">${esc(evidence.error)}</p>` : ''}
    ${rows.length && allRows && regression && rows.every(([,a,p]) => Number.isFinite(a) && Number.isFinite(p))
      ? runRegressionCharts(rows) : ''}
    <section class="panel">${panelHead('Test predictions', rows.length && !allRows
      ? `${num(rows.length)} of ${num(metadata.test_rows)} test rows are available in this saved run.`
      : rows.length ? 'Row numbers refer to the dataset version used for this run.' : '')}
    ${rows.length ? runPredictionTable(rows,metadata.test_rows,regression)
      : '<p class="hint run-evidence-status">This run has no saved row-level predictions.</p>'}</section>`;
}

function runPrimaryMetricsHtml(result) {
  const metrics = result?.metrics || {};
  if (!result?.metadata?.algorithm) return `<span class="history-code">${metricSummary(result)}</span>`;
  const regression = 'RMSE' in metrics;
  const allEntries = modelMetricOrder(metrics, regression);
  const chosen = holdoutMetricSelection(regression);
  const defaults = regression
    ? ['RMSE', 'MAE', 'R2']
    : ['Accuracy', 'F1 (weighted)', 'Precision (weighted)', 'ROC-AUC', 'ROC-AUC (weighted OVR)'];
  let picked = chosen !== null
    ? allEntries.filter(([key]) => chosen.includes(key))
    : allEntries.filter(([key]) => defaults.includes(key));
  if (!picked.length) picked = allEntries.slice(0, 3);
  else picked = picked.slice(0, 4);
  if (!picked.length) return '<span class="hint">No summary metrics</span>';
  return `<div class="history-metric-list">${picked.map(([key, value]) =>
    `<span class="history-metric-chip"><small>${esc(runMetricLabels[key] || key)}</small><b>${modelMetricText(value, regression, key)}</b></span>`
  ).join('')}</div>`;
}

function savedHistoryTable(items, {showInspect = false} = {}) {
  return `<div class="table-scroll"><table class="saved-history-table"><thead><tr>
    <th scope="col">Model &amp; run</th>
    <th scope="col">Target &amp; validation</th>
    <th scope="col">Saved metrics</th>
    <th scope="col">Actions</th>
  </tr></thead><tbody>${items.map(({entry, index, isEvaluated, isSelected}) => {
    const metadata = entry.result?.metadata || {};
    const label = metadata.display_name || entry.algorithm;
    const savedModelId = entry.saved_model_id;
    const isSavedRun = entry.id !== 'session';
    const primaryActions = [];
    const secondaryActions = [];
    if (isEvaluated && isSavedRun) {
      primaryActions.push(`<button type="button" class="button small ${isSelected ? 'history-viewing-btn' : 'primary'}" data-open-result-run="${entry.id}">${icon('box')}${isSelected ? 'Viewing' : 'View result'}</button>`);
      primaryActions.push(`<button type="button" class="button small" data-export-run-pdf="${entry.id}" ${state.busy ? 'disabled' : ''}>${icon('download')}Export PDF</button>`);
      if (savedModelId) {
        secondaryActions.push(`<button type="button" class="button small history-load-btn" data-load-saved-model="${savedModelId}" data-redirect-predictions="true" ${state.busy ? 'disabled' : ''}>${icon('play')}Load &amp; predict</button>`);
      }
    }
    if (showInspect && index >= 0) {
      secondaryActions.push(`<button type="button" class="text-link" data-experiment="${index}">Inspect ↗</button>`);
    }
    if (isSavedRun) {
      secondaryActions.push(`<button type="button" class="history-delete" data-delete-experiment="${entry.id}" data-delete-label="${esc(entry.algorithm)}" aria-label="Delete ${esc(entry.algorithm)} from history" ${state.busy ? 'disabled' : ''}>Delete</button>`);
    }
    const targetLabel = metadata.target || (entry.result?.research ? 'Research comparison' : 'Numeric exploration');
    const validationLabel = `${metadata.protocol || 'Local run'}${metadata.test_rows ? ` · ${num(metadata.test_rows)} test rows` : ''}`;
    return `<tr class="${isSelected ? 'saved-history-row-active' : ''}">
      <th scope="row">
        <div class="saved-history-identity">
          <div class="saved-history-title">
            <b>${esc(label)}</b>
            ${metadata.display_name && metadata.display_name !== entry.algorithm ? `<span class="tag">${esc(entry.algorithm)}</span>` : ''}
            ${isSelected ? '<span class="tag green">Viewing</span>' : ''}
            ${savedModelId ? '<span class="tag purple">Model saved</span>' : ''}
          </div>
          <div class="saved-history-run-meta">
            ${isSavedRun ? `<span class="saved-history-run-id">#${entry.id}</span><span>${esc(entry.created)} UTC</span>` : '<span class="saved-history-run-id">Current session</span>'}
          </div>
        </div>
      </th>
      <td>
        <div class="saved-history-target">
          <div class="saved-history-target-name"><span class="saved-history-target-dot" aria-hidden="true"></span><b>${esc(targetLabel)}</b></div>
          <small class="saved-history-validation">${esc(validationLabel)}</small>
        </div>
      </td>
      <td>${runPrimaryMetricsHtml(entry.result)}</td>
      <td><div class="saved-history-action-cell">
        ${primaryActions.length ? `<div class="history-actions">${primaryActions.join('')}</div>` : ''}
        ${secondaryActions.length ? `<div class="history-secondary-actions">${secondaryActions.join('')}</div>` : ''}
      </div></td>
    </tr>`;
  }).join('')}</tbody></table></div>`;
}

function runPicker(runs, selected) {
  return `<div class="run-picker"><label for="saved-result-run">Evaluated run</label><select id="saved-result-run">
    ${selected ? '' : '<option value="" selected disabled>Choose a saved run</option>'}
    ${runs.map(run => `<option value="${run.id}" ${run === selected ? 'selected' : ''}>${esc(run.algorithm)} ·
      ${run.id === 'session' ? 'current session' : `#${run.id} · ${esc(run.created)} UTC`}</option>`).join('')}
  </select></div>`;
}

function renderRunResults() {
  const {runs,selected} = selectedRunResult();
  const heading = title('Results','Metrics and predictions from completed runs.',pageButton('Full history','history','history'));
  if (!selected) {
    const train = pageButton('Open Model Lab','brain','models',true);
    if (!runs.length) return heading + empty('chart','No evaluated models yet','Run Train & test in Model Lab.',train);
    const historyItems = runs.map(entry => ({
      entry,
      index: state.experiments.indexOf(entry),
      isEvaluated: true,
      isSelected: false,
    }));
    return heading + `<section class="panel run-overview"><div class="run-overview-head">
      <div><h2>Saved result history</h2><p>${num(runs.length)} saved evaluation ${runs.length === 1 ? 'run is' : 'runs are'} stored on this device. Open any run to view tables, export a PDF, or reuse its model.</p></div>
      ${runPicker(runs, selected)}
    </div><div class="run-overview-meta">${train}${pageButton('Result history','history','history')}</div></section>
    <section class="panel saved-history-panel">
      ${panelHead('Saved evaluation runs', 'Metrics, holdout predictions, and PDF reports remain saved across restarts.', `<span class="tag green">${num(runs.length)} saved</span>`)}
      ${savedHistoryTable(historyItems, {showInspect: false})}
    </section>`;
  }
  const {metadata,metrics} = selected.result;
  const regression = 'RMSE' in metrics;
  const baseline = metadata.diagnostics?.baseline;
  const activeSession = selected.id === 'session' || (state.model && ['algorithm','target','dataset_fingerprint','seconds']
    .every(key => state.model.metadata[key] === metadata[key]));
  const savedModelId = selected.saved_model_id;
  const exportActions = `${button('Export PDF','download','result_pdf_export',true,state.busy)}
    ${activeSession && state.result_brief ? button('Export result brief','report','result_brief_export',false,state.busy) : ''}`;
  const modelActions = activeSession
    ? `${button('Save model','folder','save_model',false,state.busy)}${pageButton('Use for predictions','play','predictions')}`
    : (savedModelId ? `<button type="button" class="button" data-export-saved-model="${savedModelId}" ${state.busy?'disabled':''}>${icon('folder')}Save model</button>
      <button type="button" class="button" data-load-saved-model="${savedModelId}" data-redirect-predictions="true" ${state.busy?'disabled':''}>${icon('play')}Load &amp; predict</button>` : '');
  const savedRuns = runs.filter(run => run.id !== 'session');
  const historyDrawer = savedRuns.length
    ? `<details class="panel saved-history-drawer"><summary>Saved result history · ${num(savedRuns.length)} ${savedRuns.length === 1 ? 'run' : 'runs'} stored across sessions</summary>${savedHistoryTable(savedRuns.map(entry => ({
      entry,
      index: state.experiments.indexOf(entry),
      isEvaluated: true,
      isSelected: String(entry.id) === runResults.selection,
    })), {showInspect: false})}</details>`
    : '';
  return heading + `<section class="panel run-overview">
    <div class="run-overview-head"><div><h2>${esc(selected.algorithm)}</h2>
      <p>${esc(metadata.target || '—')} · ${esc(metadata.protocol || 'Evaluation')}</p></div>
      ${runPicker(runs, selected)}</div>
    <div class="run-overview-meta"><span><b>${num(metadata.training_rows)}</b> training rows</span>
      <span><b>${num(metadata.test_rows)}</b> test rows</span>
      ${preprocessingBadge(metadata)}
      ${baseline ? `<span>${esc(baseline.name)} · ${esc(baseline.metric)} <b>${modelMetricText(baseline.value,regression,baseline.metric)}</b></span>` : ''}
      ${metadata.features?.length ? `<details><summary>${num(metadata.features.length)} input columns</summary>
        <ul>${metadata.features.map(name => `<li>${esc(name)}</li>`).join('')}</ul></details>` : ''}</div>
    <div class="run-overview-actions">${exportActions}${modelActions}
      ${selected.id !== 'session' ? `<button type="button" class="text-link history-delete"
        data-delete-experiment="${selected.id}" data-delete-label="${esc(selected.algorithm)}">Delete run</button>` : ''}</div>
    ${metadata.warnings?.length ? `<details class="run-warnings"><summary>Validation notes</summary>
      <ul>${metadata.warnings.map(warning => `<li>${esc(warning)}</li>`).join('')}</ul></details>` : ''}
  </section><div class="run-metric-layout">${runMetricTable(selected.result,regression)}
    ${regression ? '' : runClassification(selected.result)}</div>
  <div class="run-evidence">${renderRunEvidence(selected)}</div>
  ${renderFittedPreparation(metadata)}
  ${state.comparison.length ? `<details class="panel run-comparison"><summary>Latest algorithm comparison</summary>
    ${comparisonDecisionMatrix()}</details>` : ''}
  ${historyDrawer}`;
}

function renderResultHistory() {
  const experiments = state.experiments || [];
  const header = title(
    'Result history',
    `${num(state.experiment_count || experiments.length)} saved evaluation and exploration runs stored on this device.`,
    `${button('New experiment','plus','go_models',true)}${pageButton('Evaluation results','box','results')}`
  );
  if (!experiments.length) {
    return header + `<section class="panel">${empty('history','No saved experiment results yet.','Train a model in Model Lab to save metrics, holdout predictions, and PDF reports here.',pageButton('Open Model Lab','brain','models',true))}</section>`;
  }
  const items = experiments.map((entry, index) => ({
    entry,
    index,
    isEvaluated: Boolean(entry.result?.metadata?.algorithm && entry.result?.metrics),
    isSelected: String(entry.id) === runResults.selection,
  }));
  const totalCount = state.experiment_count || experiments.length;
  return header + `<section class="panel saved-history-panel">
    ${panelHead('Saved result history', 'View full evaluation tables, export formatted PDF reports, or reload archived models for predictions.', '<span class="tag green">Local SQLite</span>')}
    ${savedHistoryTable(items, {showInspect: true})}
    <div class="table-footer"><span>Showing ${num(experiments.length)} of ${num(totalCount)} saved experiments</span><span>Results remain saved on this device across restarts</span></div>
  </section>`;
}

function loadRunEvidence() {
  if (view.page !== 'results' || !bridge) return;
  const selected = selectedRunResult().selected;
  if (!selected || selected.id === 'session' || runResults.evidence?.id === selected.id) return;
  const request = {id:selected.id, loaded:false};
  runResults.evidence = request;
  bridge.runHoldout(selected.id, 'Confusion matrix' in selected.result.metrics, response => {
    if (runResults.evidence !== request) return;
    Object.assign(request, JSON.parse(response), {loaded:true});
    request.rows?.sort((left,right) => left[0] - right[0]);
    if (view.page === 'results' && selectedRunResult().selected?.id === request.id) {
      const host = content.querySelector('.run-evidence');
      if (host) host.innerHTML = renderRunEvidence(selected);
    }
  });
}

window.studioPages.results = renderRunResults;
window.studioPages.history = renderResultHistory;
const currentModelDiagnostics = window.studioPages.model_diagnostics;
window.studioPages.model_diagnostics = () => currentModelDiagnostics() + renderHoldoutEvidence();
studentPages.results = ['Results','Metrics and predictions from completed runs.'];
studentPages.history = ['Result history','Saved evaluation and exploration results preserved locally across sessions.'];

const runResultsAction = doAction;
doAction = function(action) {
  if (action === 'result_pdf_export' || action === 'result_brief_export') {
    const selected = selectedRunResult().selected;
    if (!selected) return toast('Select an evaluated run first.', 'error');
    const experiment_id = selected.id === 'session' ? 'session' : Number(selected.id);
    if (action === 'result_pdf_export') {
      const regression = 'RMSE' in selected.result.metrics;
      const selected_metrics = holdoutMetricSelection(regression);
      return cmd('result_pdf_export', {experiment_id, selected_metrics});
    }
    return cmd('result_brief_export', {experiment_id});
  }
  return runResultsAction(action);
};

const runResultRender = render;
render = function() {
  if (runResults.pendingPredictModelId && !state?.busy) {
    const targetId = runResults.pendingPredictModelId;
    if (state?.saved_models?.some(item => item.id === targetId && item.active)) {
      runResults.pendingPredictModelId = null;
      navigate('predictions');
      return;
    }
    if (state?.status === 'Operation failed') runResults.pendingPredictModelId = null;
  }
  const completion = state?.model_lab_completion;
  if (runResults.evidence && !state?.experiments.some(item => item.id === runResults.evidence.id)) {
    runResults.evidence = null;
  }
  if (completion && completion.revision !== runResults.revision) {
    runResults.revision = completion.revision;
    runResults.evidence = null;
    runResults.selection = String(completion.run_ids[0]);
    runResults.page = 0;
    if (view.page === 'models') {
      navigate('results');
      return;
    }
  }
  runResultRender();
  const picker = view.page === 'results' ? document.getElementById('saved-result-run') : null;
  if (picker && picker.value !== runResults.selection) picker.value = runResults.selection;
  loadRunEvidence();
};

document.addEventListener('toggle', event => {
  if (!event.target.classList?.contains('run-metric-picker')) return;
  runResults.metricPickerOpen = event.target.open;
}, true);

document.addEventListener('change', event => {
  if (event.target.id === 'saved-result-run') {
    runResults.selection = event.target.value;
    runResults.page = 0;
    render();
    content.querySelector('#saved-result-run')?.focus({preventScroll:true});
    return;
  }
  if (event.target.hasAttribute('data-holdout-metric')) {
    const regression = event.target.dataset.holdoutTask === 'regression';
    const inputs = [...content.querySelectorAll('.run-metric-picker-list [data-holdout-metric]')];
    const checked = inputs.filter(input => input.checked).map(input => input.dataset.holdoutMetric);
    const next = checked.length === inputs.length ? null : checked;
    saveHoldoutMetricSelection(regression, next);
    render();
    return;
  }
});

document.addEventListener('click', event => {
  const picker = content.querySelector('.run-metric-picker[open]');
  if (picker && !picker.contains(event.target) && !event.target.closest('[data-holdout-preset]')) {
    runResults.metricPickerOpen = false;
    picker.open = false;
  }
  const preset = event.target.closest('[data-holdout-preset]');
  if (preset) {
    const regression = preset.dataset.holdoutTask === 'regression';
    if (preset.dataset.holdoutPreset === 'all') {
      saveHoldoutMetricSelection(regression, null);
    } else {
      const core = regression
        ? ['RMSE', 'MAE', 'R2']
        : ['Accuracy', 'Precision (weighted)', 'Recall (weighted)', 'F1 (weighted)', 'ROC-AUC', 'ROC-AUC (weighted OVR)'];
      const selected = selectedRunResult().selected;
      const available = selected ? Object.keys(selected.result.metrics || {}) : core;
      const chosen = core.filter(key => available.includes(key));
      saveHoldoutMetricSelection(regression, chosen.length ? chosen : null);
    }
    render();
    return;
  }
  const openRun = event.target.closest('[data-open-result-run]:not(:disabled)');
  if (openRun) {
    runResults.selection = String(openRun.dataset.openResultRun);
    runResults.page = 0;
    runResults.evidence = null;
    navigate('results');
    return;
  }
  const exportRunPdf = event.target.closest('[data-export-run-pdf]:not(:disabled)');
  if (exportRunPdf && !state.busy) {
    const runId = Number(exportRunPdf.dataset.exportRunPdf);
    const run = state.experiments.find(item => item.id === runId);
    const regression = 'RMSE' in (run?.result?.metrics || {});
    cmd('result_pdf_export', {
      experiment_id: runId,
      selected_metrics: run ? holdoutMetricSelection(regression) : null,
    });
    return;
  }
  const loadSaved = event.target.closest('[data-load-saved-model]:not(:disabled)');
  if (loadSaved && !state.busy) {
    const id = Number(loadSaved.dataset.loadSavedModel);
    if (loadSaved.dataset.redirectPredictions === 'true') runResults.pendingPredictModelId = id;
    cmd('load_saved_model', {id});
    return;
  }
  const exportSaved = event.target.closest('[data-export-saved-model]:not(:disabled)');
  if (exportSaved && !state.busy) {
    cmd('export_saved_model', {id: Number(exportSaved.dataset.exportSavedModel)});
    return;
  }
  const deleteSaved = event.target.closest('[data-delete-saved-model]:not(:disabled)');
  if (deleteSaved && !state.busy) {
    const id = Number(deleteSaved.dataset.deleteSavedModel);
    const label = deleteSaved.dataset.savedModelLabel || 'this saved model';
    if (window.confirm(`Remove “${label}” from your saved models library?`)) {
      cmd('delete_saved_model', {id});
    }
    return;
  }
  const page = event.target.closest('[data-run-rows-page]:not(:disabled)');
  if (!page || view.page !== 'results') return;
  const selected = selectedRunResult().selected;
  runResults.page += Number(page.dataset.runRowsPage);
  const host = content.querySelector('.run-evidence');
  // Keep the charts in place while changing the visible prediction rows.
  const table = host.querySelector('.run-predictions').closest('.table-scroll');
  const footer = host.querySelector('.run-prediction-pages');
  const rows = runEvidenceRows(selected);
  footer.remove();
  table.outerHTML = runPredictionTable(rows,selected.result.metadata.test_rows,'RMSE' in selected.result.metrics);
  const next = host.querySelector(`[data-run-rows-page="${page.dataset.runRowsPage}"]:not(:disabled)`)
    || host.querySelector('[data-run-rows-page]:not(:disabled)');
  next?.focus({preventScroll:true});
});
