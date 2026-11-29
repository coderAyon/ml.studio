// Results are keyed by saved run ID. Only the selected run loads its prediction rows.
const runResults = {selection: '', revision: 0, page: 0, evidence: null};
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
  const sessionSaved = session && runs.some(({result:{metadata}}) =>
    ['algorithm','target','dataset_fingerprint','seconds'].every(key => session[key] === metadata[key]));
  if (session && !sessionSaved) {
    runs.push({id:'session', algorithm:session.algorithm, result:state.model});
  }
  const selected = runs.find(run => String(run.id) === runResults.selection) || runs[0];
  if (selected && String(selected.id) !== runResults.selection) {
    runResults.selection = String(selected.id);
    runResults.page = 0;
  }
  return {runs, selected};
}

function runMetricTable(result, regression) {
  const metrics = result.metrics;
  const entries = modelMetricOrder(metrics, regression);
  return `<section class="panel run-metrics">${panelHead('Holdout metrics')}
    <div class="table-scroll"><table><thead><tr><th scope="col">Metric</th><th scope="col">Value</th>
    ${regression ? '<th scope="col">Unit</th>' : ''}</tr></thead><tbody>
    ${entries.map(([key,value]) => `<tr><th scope="row">${esc(runMetricLabels[key] || key)}</th>
      <td>${value === null ? 'Unavailable' : regression && key !== 'MAPE'
        ? runValue(value) : modelMetricText(value, regression, key)}</td>
      ${regression ? `<td>${esc(runMetricUnits[key] || '—')}</td>` : ''}</tr>`).join('')}
    </tbody></table></div>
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

function renderRunResults() {
  const {runs,selected} = selectedRunResult();
  const heading = title('Results','Metrics and predictions from completed runs.',pageButton('Full history','history','history'));
  if (!selected) return heading + empty('chart','No evaluated models yet','Run Train & test in Model Lab.',
    pageButton('Open Model Lab','brain','models',true));
  const {metadata,metrics} = selected.result;
  const regression = 'RMSE' in metrics;
  const baseline = metadata.diagnostics?.baseline;
  const activeSession = selected.id === 'session' || (state.model && ['algorithm','target','dataset_fingerprint','seconds']
    .every(key => state.model.metadata[key] === metadata[key]));
  return heading + `<section class="panel run-overview">
    <div class="run-overview-head"><div><h2>${esc(selected.algorithm)}</h2>
      <p>${esc(metadata.target || '—')} · ${esc(metadata.protocol || 'Evaluation')}</p></div>
      <div class="run-picker"><label for="saved-result-run">Evaluated run</label><select id="saved-result-run">
        ${runs.map(run => `<option value="${run.id}" ${run === selected ? 'selected' : ''}>${esc(run.algorithm)} ·
          ${run.id === 'session' ? 'current session' : `#${run.id} · ${esc(run.created)} UTC`}</option>`).join('')}
      </select></div></div>
    <div class="run-overview-meta"><span><b>${num(metadata.training_rows)}</b> training rows</span>
      <span><b>${num(metadata.test_rows)}</b> test rows</span>
      ${preprocessingBadge(metadata)}
      ${baseline ? `<span>${esc(baseline.name)} · ${esc(baseline.metric)} <b>${modelMetricText(baseline.value,regression,baseline.metric)}</b></span>` : ''}
      ${metadata.features?.length ? `<details><summary>${num(metadata.features.length)} input columns</summary>
        <ul>${metadata.features.map(name => `<li>${esc(name)}</li>`).join('')}</ul></details>` : ''}
      ${activeSession && state.result_brief ? button('Export result brief','download','result_brief_export',false,state.busy) : ''}
      ${selected.id !== 'session' ? `<button type="button" class="text-link history-delete"
        data-delete-experiment="${selected.id}" data-delete-label="${esc(selected.algorithm)}">Delete run</button>` : ''}</div>
    ${metadata.warnings?.length ? `<details class="run-warnings"><summary>Validation notes</summary>
      <ul>${metadata.warnings.map(warning => `<li>${esc(warning)}</li>`).join('')}</ul></details>` : ''}
  </section><div class="run-metric-layout">${runMetricTable(selected.result,regression)}
    ${regression ? '' : runClassification(selected.result)}</div>
  <div class="run-evidence">${renderRunEvidence(selected)}</div>
  ${renderFittedPreparation(metadata)}
  ${state.comparison.length ? `<details class="panel run-comparison"><summary>Latest algorithm comparison</summary>
    ${comparisonDecisionMatrix()}</details>` : ''}`;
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
const currentModelDiagnostics = window.studioPages.model_diagnostics;
window.studioPages.model_diagnostics = () => currentModelDiagnostics() + renderHoldoutEvidence();
studentPages.results = ['Results','Metrics and predictions from completed runs.'];
const runResultRender = render;
render = function() {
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
  loadRunEvidence();
};

document.addEventListener('change', event => {
  if (event.target.id !== 'saved-result-run') return;
  runResults.selection = event.target.value;
  runResults.page = 0;
  render();
  content.querySelector('#saved-result-run')?.focus({preventScroll:true});
});
document.addEventListener('click', event => {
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
