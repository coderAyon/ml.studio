// The sidebar and the More tools directory own the available destinations.
(() => {
  const dialog = document.querySelector('#tool-finder-dialog');
  const trigger = document.querySelector('#tool-finder-open');
  const query = document.querySelector('#tool-finder-query');
  const list = document.querySelector('#tool-finder-list');
  const empty = document.querySelector('#tool-finder-empty');
  const keywords = {
    data: 'import csv arff open dataset',
    dataset_visuals: 'plots scatter histogram boxplot data table charts',
    preprocessing: 'clean fill missing normalize impute duplicates choose features',
    workflow: 'nodes pipeline connect canvas',
    models: 'train classify regression random forest knn sgd stochastic gradient descent neural network multilayer perceptron mlp compare algorithms',
    toolkits: 'weka orange explorer knowledgeflow experimenter workbench gui chooser canvas widgets add-ons filters packages j48 c4.5 smo relieff freeviz',
    results: 'experiments history metrics confusion matrix',
    code_lab: 'notebook python pandas code cells',
    association: 'apriori support confidence lift',
    reliability: 'cross validation folds compare models',
    model_diagnostics: 'roc auc precision recall calibration residuals',
    business_setup: 'measure metric cost sales profit columns report settings',
    business_segments: 'groups pareto categories breakdown',
    business_trends: 'dates period calendar month chart',
    business_drivers: 'explain period changes contributions',
    business_scenario: 'goals scenarios what if',
    business_pivot: 'cross tab group aggregate',
    business_data: 'row filters conditions source records',
    business_report: 'save report definition export html csv',
    settings: 'theme appearance motion preferences'
  };
  let catalog = [];
  let previousFocus;
  let selected = 0;

  function collectTools() {
    const tools = new Map();
    function add(link, group) {
      if (!link || link.disabled || tools.has(link.dataset.page)) return;
      const page = link.dataset.page;
      const label = (link.querySelector('.tool-copy b') || link).textContent.trim()
        || link.getAttribute('aria-label');
      if (!label) return;
      const description = link.querySelector('.tool-copy small')?.textContent || link.title || '';
      tools.set(page, {page, label, group, search: [label, description, keywords[page] || ''].join(' ').toLowerCase()});
    }
    const workspace = state.business?.enabled ? 'Business analysis' : 'Machine learning';
    document.querySelectorAll('#navigation [data-page]').forEach(link => add(link, workspace));
    if (!state.business?.enabled) {
      const directory = document.createElement('template');
      directory.innerHTML = renderAdvancedHub();
      directory.content.querySelectorAll('.tool-link[data-page]').forEach(link => add(link, 'Advanced tools'));
      tools.set('code_lab', {page:'code_lab', label:'Code Lab', group:workspace, search:'code lab ' + keywords.code_lab});
      for (const [page, tool] of Object.entries(notebookTools)) {
        tools.set(page, {page, label: tool.label, group: 'Code Lab', search: (tool.label + ' ' + tool.terms).toLowerCase()});
      }
    }
    add(document.querySelector('#settings-shortcut'), 'Preferences');
    return [...tools.values()];
  }

  function select(index, scroll) {
    const options = list.children;
    if (!options.length) {
      query.removeAttribute('aria-activedescendant');
      return;
    }
    options[selected]?.setAttribute('aria-selected', 'false');
    selected = Math.max(0, Math.min(index, options.length - 1));
    const option = options[selected];
    option.setAttribute('aria-selected', 'true');
    query.setAttribute('aria-activedescendant', option.id);
    if (scroll) option.scrollIntoView({block: 'nearest'});
  }

  function showMatches() {
    const phrase = query.value.toLowerCase().trim();
    const words = phrase.split(/\s+/);
    const matches = catalog.filter(tool => words.every(word => tool.search.includes(word)));
    if (phrase) {
      const rank = tool => tool.label.toLowerCase().startsWith(phrase) ? 0 :
        tool.label.toLowerCase().includes(phrase) ? 1 : 2;
      matches.sort((a, b) => rank(a) - rank(b));
    }
    list.innerHTML = matches.map((tool, index) => `<button type="button" role="option" tabindex="-1"
      id="finder-option-${index}" aria-selected="false" data-tool-page="${esc(tool.page)}">
      <span>${esc(tool.label)}</span><small>${esc(tool.group)}</small></button>`).join('');
    empty.hidden = matches.length > 0;
    list.scrollTop = 0;
    select(0, false);
  }

  function open() {
    if (!state || dialog.open || document.querySelector('#modal-root [role="dialog"], dialog[open]')) return;
    catalog = collectTools();
    previousFocus = document.activeElement;
    query.value = '';
    showMatches();
    dialog.showModal();
    query.focus();
  }

  function choose(button) {
    if (!button) return;
    dialog.close();
    navigate(button.dataset.toolPage);
    document.querySelector('#content')?.focus({preventScroll: true});
  }

  trigger.addEventListener('click', open);
  // Keep workspace shortcuts (including Workflow Delete) inside their own surface.
  dialog.addEventListener('keydown', event => event.stopPropagation());
  query.addEventListener('input', showMatches);
  list.addEventListener('click', event => choose(event.target.closest('[data-tool-page]')));
  query.addEventListener('keydown', event => {
    if (event.isComposing) return;
    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      event.preventDefault();
      select(selected + (event.key === 'ArrowDown' ? 1 : -1), true);
    } else if (event.key === 'Enter') {
      event.preventDefault();
      choose(list.children[selected]);
    }
  });
  dialog.addEventListener('cancel', () => {
    // The browser closes a native dialog after the cancel event.
    requestAnimationFrame(() => (previousFocus?.isConnected ? previousFocus : trigger).focus({preventScroll: true}));
  });
  document.addEventListener('keydown', event => {
    if (event.defaultPrevented || event.isComposing || event.altKey || event.shiftKey) return;
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') {
      event.preventDefault();
      open();
    }
  });
})();
