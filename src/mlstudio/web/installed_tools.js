(() => {
  const tools = {
    explorer: ['Explorer', 'Filter data, select attributes, classify, cluster and mine associations.', true],
    experimenter: ['Experimenter', 'Compare algorithms across datasets and repeated runs.', false],
    knowledgeflow: ['KnowledgeFlow', 'Connect Weka components into a visual data flow.', false],
    workbench: ['Workbench', 'Use Weka perspectives, including those provided by installed packages.', true],
    chooser: ['GUI Chooser', 'Access the complete Weka application menu and package manager.', false],
    canvas: ['Orange Canvas', 'Build a graph with the widgets and add-ons in your Orange installation.', true]
  };
  const choice = {weka: 'explorer', orange: 'canvas'};
  const send = {weka: false, orange: false};
  let discoveryRequested = false;
  let datasetVersion;
  let targetChoice, taskChoice;

  function outcomeSettings(engine) {
    const target = targetChoice === undefined ? state.target : targetChoice;
    const task = taskChoice || (state.regression_algorithms.includes(state.algorithm) ? 'regression' : 'classification');
    return `<details class="workbench-outcome"><summary>Outcome · ${esc(target || 'Select in workbench')}</summary>
      <label>Outcome column<select data-exchange-target="${engine}">
        <option value="" ${!target ? 'selected' : ''}>Choose in ${engine === 'weka' ? 'Weka' : 'Orange'}</option>
        ${state.dataset.fields.map(f => `<option value="${esc(f.name)}" ${f.name === target ? 'selected' : ''}>${esc(f.name)}</option>`).join('')}
      </select></label>${target ? `<label>Outcome type<select data-exchange-task="${engine}">
        <option value="classification" ${task === 'classification' ? 'selected' : ''}>Category</option>
        <option value="regression" ${task === 'regression' ? 'selected' : ''}>Number</option></select></label>` : ''}</details>`;
  }

  function panel(engine, name, info) {
    const key = choice[engine], [label, description, acceptsData] = tools[key];
    const source = state.dataset;
    const running = info.sessions[key];
    const installation = info.installations[engine];
    const keys = engine === 'orange' ? ['canvas'] : Object.keys(tools).filter(k => k !== 'canvas');
    const disabled = !info.supported || state.busy;
    const select = keys.length === 1 ? '' : `<label>Tool<select data-toolkit-select="${engine}">
      ${keys.map(k => `<option value="${k}" ${key === k ? 'selected' : ''}>${tools[k][0]}</option>`).join('')}</select></label>`;
    const dataChoice = source && acceptsData && !running ? `<label class="workbench-dataset">
      <input type="checkbox" data-toolkit-send="${engine}" ${send[engine] ? 'checked' : ''}>
      Use a copy of <strong>${esc(source.name)}</strong></label>${send[engine] ? outcomeSettings(engine) : ''}` : '';
    return `<section class="panel workbench-engine">
      <div class="panel-head"><div><h2>${name}</h2><small>${installation ? 'Installed' + (installation.version ? ' · ' + esc(installation.version) : '') : 'Installation not found'}</small></div>
        <button type="button" class="text-link" data-toolkit-locate="${engine}" ${disabled ? 'disabled' : ''}>Locate installation</button></div>
      <div class="panel-body">${select}<p>${description}</p>${dataChoice}
        <button type="button" class="button primary" data-toolkit-open="${engine}" ${!installation || disabled ? 'disabled' : ''}>${icon('play')} ${running ? 'Resume' : 'Open'} ${label}</button>
      </div></section>`;
  }

  function renderInstalledWorkbenches() {
    if (!state.toolkits && !discoveryRequested && !state.busy) {
      discoveryRequested = true;
      queueMicrotask(() => cmd('toolkits_discover'));
    }
    const source = state.dataset ? state.dataset.instance_key + '|' + state.dataset.version : null;
    if (source !== datasetVersion) {
      datasetVersion = source;
      send.weka = send.orange = false;
      targetChoice = taskChoice = undefined;
    }
    const header = title('Weka & Orange', 'Open your installed desktop tools inside ML Studio.',
      button('Import CSV / ARFF', 'upload', 'import', false, state.busy) + pageButton('More tools', 'layers', 'advanced'));
    if (!state.toolkits) return header + '<p role="status">Checking local installations…</p>';
    if (!state.toolkits.supported) return header + '<p>This integration is available on Windows.</p>';
    return header + '<div class="installed-workbenches">' + panel('weka', 'Weka', state.toolkits) +
      panel('orange', 'Orange', state.toolkits) + '</div>';
  }

  window.studioPages.toolkits = renderInstalledWorkbenches;
  const hub = renderAdvancedHub;
  renderAdvancedHub = function() {
    const template = document.createElement('template');
    template.innerHTML = hub();
    template.content.querySelector('.tool-directory').insertAdjacentHTML('beforebegin',
      '<div class="panel workbench-entry">' + minimalHubCard('toolkits', 'grid', 'Weka & Orange',
        'Open Explorer, Experimenter, KnowledgeFlow or Orange Canvas with the tools installed on this computer.') + '</div>');
    return template.innerHTML;
  };
  window.studioPages.advanced = renderAdvancedHub;
  const group = minimalGroup, label = minimalLabel;
  minimalGroup = page => page === 'toolkits' ? 'advanced' : group(page);
  minimalLabel = page => page === 'toolkits' ? 'Weka & Orange' : label(page);

  document.addEventListener('change', event => {
    const select = event.target.dataset.toolkitSelect, checkbox = event.target.dataset.toolkitSend;
    if (select) {
      choice[select] = event.target.value;
      render();
      document.querySelector('[data-toolkit-select="' + select + '"]')?.focus();
    }
    if (checkbox) {
      send[checkbox] = event.target.checked;
      render();
      document.querySelector('[data-toolkit-send="' + checkbox + '"]')?.focus();
    }
    const target = event.target.dataset.exchangeTarget, task = event.target.dataset.exchangeTask;
    if (target || task) {
      if (target) targetChoice = event.target.value || null;
      if (task) taskChoice = event.target.value;
      render();
      const control = document.querySelector(target ? '[data-exchange-target="' + target + '"]' : '[data-exchange-task="' + task + '"]');
      control.closest('details').open = true;
      control.focus();
    }
  });
  document.addEventListener('click', event => {
    const locate = event.target.closest('[data-toolkit-locate]'), open = event.target.closest('[data-toolkit-open]');
    if (locate) cmd('toolkits_locate', {engine: locate.dataset.toolkitLocate});
    if (open) {
      const engine = open.dataset.toolkitOpen, tool = choice[engine];
      cmd('toolkits_open', {tool, with_data: !!(tools[tool][2] && send[engine] && state.dataset),
        target: targetChoice, task: taskChoice});
    }
  });
})();
