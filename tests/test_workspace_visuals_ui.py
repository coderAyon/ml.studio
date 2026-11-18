import json
from pathlib import Path

import pandas as pd
import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from mlstudio.data import DatasetVersions
from mlstudio.desktop import ModernWindow
from mlstudio.ui_smoke import evaluate, wait_for


@pytest.fixture
def workspace_window(tmp_path):
    app = QApplication.instance() or QApplication([])
    window = ModernWindow(tmp_path / "storage")
    controller = window.controller
    controller.settings = QSettings(str(tmp_path / "preferences.ini"), QSettings.Format.IniFormat)
    controller.settings.setValue("businessMode", False)
    frame = pd.DataFrame({"measurement": [1.0, 2.0, 3.0, 4.0], "group": ["A", "B", "A", "B"]})
    source = tmp_path / "sample.csv"
    frame.to_csv(source, index=False)
    controller.source = str(source)
    controller.dataset = DatasetVersions(frame)
    controller.refresh_data()
    window.bridge.publish()
    window.show()
    wait_for(window, "window.appState?.dataset?.rows === 4 && document.body.dataset.ready === 'true'")
    try:
        yield window
    finally:
        window.close()
        app.processEvents()


def test_workspace_has_no_table_until_opened_from_visuals(workspace_window):
    window = workspace_window
    assert evaluate(window, "document.querySelector('.easy-dataset-table') === null")
    assert evaluate(window, "document.querySelector('.workspace-explore') !== null")
    assert evaluate(window, "document.querySelector('#navigation [data-page=code_lab] span')?.textContent === 'Code Lab'")

    evaluate(window, "document.querySelector('.workspace-explore [data-visuals-tab=table]').click(); true")
    wait_for(window, "studioUI.page === 'dataset_visuals' && !!document.querySelector('.easy-dataset-table')")
    assert evaluate(window, "document.querySelector('.visuals-hub-tabs [data-visuals-tab=table]').getAttribute('aria-selected') === 'true'")
    assert evaluate(window, "document.querySelector('.easy-dataset-table table tbody tr') !== null")


def test_workspace_mode_choices_are_clear_and_separate_from_dataset(workspace_window):
    window = workspace_window
    assert evaluate(window, "document.querySelector('.workspace-mode').nextElementSibling.classList.contains('sidebar-dataset')")
    assert evaluate(window, "document.querySelector('.workspace-mode-heading')?.textContent.includes('Choose a workspace')")
    assert evaluate(window, "document.querySelector('.workspace-mode-heading')?.textContent.includes('tools in the sidebar change with your goal')")
    assert evaluate(window, "document.querySelector('[data-workspace-mode=ml]')?.textContent.includes('Machine learning') && document.querySelector('[data-workspace-mode=ml]')?.textContent.includes('Train and evaluate models')")
    assert evaluate(window, "document.querySelector('[data-workspace-mode=business]')?.textContent.includes('Business analysis') && document.querySelector('[data-workspace-mode=business]')?.textContent.includes('Explore KPIs and trends')")
    evaluate(window, "document.querySelector('[data-workspace-mode=business]').click();true")
    wait_for(window, "window.appState.business.enabled === true && document.querySelector('[data-workspace-mode=business]').getAttribute('aria-pressed') === 'true'")
    assert evaluate(window, "document.querySelector('.workspace-mode').nextElementSibling.classList.contains('sidebar-dataset')")


def test_empty_workspace_hides_dataset_card_but_keeps_import_action(workspace_window):
    window = workspace_window
    window.controller.dataset = None
    window.controller.source = None
    window.bridge.publish()
    wait_for(window, "window.appState.dataset === null && document.querySelector('.sidebar-dataset') === null")

    assert evaluate(window, "document.querySelector('.workspace-mode') !== null")
    assert evaluate(window, "document.querySelector('#content [data-action=import]') !== null")


def test_settings_is_a_compact_topbar_control_next_to_theme(workspace_window):
    window = workspace_window
    assert evaluate(window, "document.querySelector('#settings-shortcut')?.parentElement.classList.contains('topbar-actions')")
    assert evaluate(window, "document.querySelector('#settings-shortcut')?.previousElementSibling.id === 'theme-toggle'")
    assert evaluate(window, "document.querySelector('.sidebar-bottom [data-page=settings]') === null")
    evaluate(window, "document.querySelector('#settings-shortcut').click();true")
    wait_for(window, "studioUI.page === 'settings' && document.querySelector('#settings-shortcut').getAttribute('aria-current') === 'page'")


def test_code_lab_shows_a_reviewable_fix_without_running_it(workspace_window):
    window = workspace_window
    evaluate(window, "studioUI.navigate('code_lab'); true")
    wait_for(window, "!!document.querySelector('[data-code-editor]')")
    evaluate(window, "const editor=document.querySelector('[data-code-editor]');editor.value='pritn(\"hello\")';editor.dispatchEvent(new Event('input',{bubbles:true}));document.querySelector('[data-code-action=run]').click();true")
    wait_for(window, "!window.appState.busy && window.appState.code_lab.cells[0].outputs.some(o=>o.corrected_source)", timeout=30)

    assert evaluate(window, "document.querySelector('.code-suggestion')?.textContent.includes('Did you mean')")
    evaluate(window, "document.querySelector('[data-code-action=apply-suggestion]').click();true")

    assert evaluate(window, "document.querySelector('[data-code-editor]').value === 'print(\"hello\")'")
    assert evaluate(window, "window.appState.code_lab.cells[0].source === 'pritn(\"hello\")' && window.appState.code_lab.cells[0].outputs.some(o=>o.kind==='error')")


def test_code_lab_explains_pip_install_and_puts_import_first(workspace_window):
    window = workspace_window
    evaluate(window, "studioUI.navigate('code_lab'); true")
    wait_for(window, "!!document.querySelector('[data-code-editor]')")
    evaluate(window, "const editor=document.querySelector('[data-code-editor]');editor.value='pip install matplotlib';editor.dispatchEvent(new Event('input',{bubbles:true}));document.querySelector('[data-code-action=run]').click();true")
    wait_for(window, "!window.appState.busy && window.appState.code_lab.cells[0].outputs.some(o=>o.suggestion)", timeout=30)

    assert evaluate(window, "document.querySelector('.code-suggestion')?.textContent.includes('already installed')")
    assert evaluate(window, "document.querySelector('.code-error[open]') === null")
    evaluate(window, "document.querySelector('[data-code-action=apply-suggestion]').click();true")
    assert evaluate(window, "document.querySelector('[data-code-editor]').value === 'import matplotlib.pyplot as plt'")


def test_code_lab_offers_explicit_package_install_for_terminal_command(workspace_window):
    window = workspace_window
    evaluate(window, "studioUI.navigate('code_lab'); true")
    wait_for(window, "!!document.querySelector('[data-code-editor]')")
    assert evaluate(window, "document.querySelector('.code-package-manager') && document.querySelector('#code-package-name') && document.querySelector('.code-package-manager').textContent.includes('internet')")

    evaluate(window, "const editor=document.querySelector('[data-code-editor]');editor.value='pip install mlstudio-package-review-only';editor.dispatchEvent(new Event('input',{bubbles:true}));document.querySelector('[data-code-action=run]').click();true")
    wait_for(window, "!window.appState.busy && window.appState.code_lab.cells[0].outputs.some(o=>o.install_package)", timeout=30)

    assert evaluate(window, "document.querySelector('[data-code-action=install-package][data-package=mlstudio-package-review-only]')?.textContent.includes('Install')")
    assert evaluate(window, "window.appState.code_lab.installation === null")


def test_code_lab_package_install_runs_in_background_and_reports_success(workspace_window, monkeypatch):
    from mlstudio import desktop

    window = workspace_window
    installed = []
    monkeypatch.setattr(desktop, "install_python_package", lambda package: installed.append(package) or {
        "ok": True, "package": package, "output": "Successfully installed demo-package-1.0"
    })
    evaluate(window, "studioUI.navigate('code_lab'); true")
    wait_for(window, "!!document.querySelector('#code-package-name')")
    evaluate(window, "const input=document.querySelector('#code-package-name');input.value='demo-package';input.dispatchEvent(new Event('input',{bubbles:true}));document.querySelector('[data-code-action=install-input-package]').click();true")
    wait_for(window, "!window.appState.busy && window.appState.code_lab.installation?.status === 'installed'", timeout=30)

    assert installed == ["demo-package"]
    assert evaluate(window, "document.querySelector('.code-install-status.success')?.textContent.includes('demo-package')")
    assert evaluate(window, "document.querySelector('.code-install-log')?.textContent.includes('Successfully installed')")


def test_code_lab_hides_the_removed_python_information_card(workspace_window):
    window = workspace_window
    evaluate(window, "studioUI.navigate('code_lab'); true")
    wait_for(window, "!!document.querySelector('[data-code-editor]')")

    assert evaluate(window, "document.querySelector('.code-safety-note') === null")
    assert evaluate(window, "!document.querySelector('#content').innerText.includes('Local Python notebook')")
    assert evaluate(window, "document.querySelector('[data-code-action=run]') !== null")


def test_code_lab_inserts_a_dataset_aware_preprocessing_command(workspace_window):
    window = workspace_window
    evaluate(window, "studioUI.navigate('code_lab'); true")
    wait_for(window, "!!document.querySelector('.code-command-guide')")

    assert evaluate(window, "document.querySelectorAll('.code-command-example').length >= 12")
    evaluate(window, "document.querySelector('.code-command-guide').open=true;[...document.querySelectorAll('.code-command-example')].find(button=>button.textContent.includes('Fill with median')).click();true")

    assert evaluate(window, "document.querySelector('[data-code-editor]').value === 'df = ml.fill_missing(df, \"measurement\", strategy=\"median\")'")
    assert evaluate(window, "window.appState.code_lab.cells[0].execution_count === null")


def test_every_ml_command_guide_button_inserts_without_running(workspace_window):
    window = workspace_window
    evaluate(window, "studioUI.navigate('code_lab'); true")
    wait_for(window, "!!document.querySelector('.code-command-guide')")
    inserted = evaluate(window, """(() => {
      const guide=document.querySelector('.code-command-guide');guide.open=true;
      const snippets=[...guide.querySelectorAll('.code-command-example')].map(button=>button.dataset.codeSnippet);
      if(snippets.length < 15) return false;
      for(const snippet of snippets){
        const button=[...document.querySelectorAll('.code-command-example')].find(item=>item.dataset.codeSnippet===snippet);
        if(!button) return false;
        button.click();
        const editor=document.querySelector('[data-code-editor]');
        if(!editor?.value.includes(snippet)) return false;
      }
      document.querySelector('.code-help-example').click();
      return document.querySelector('[data-code-editor]')?.value.includes('ml.help()')
        && window.appState.code_lab.cells.every(cell=>cell.execution_count===null);
    })()""")
    assert inserted


def test_code_lab_offers_binary_yes_no_mapping_example(workspace_window):
    window = workspace_window
    evaluate(window, "studioUI.navigate('code_lab'); true")
    wait_for(window, "!!document.querySelector('.code-command-guide')")
    evaluate(window, "document.querySelector('.code-command-guide').open=true;[...document.querySelectorAll('.code-command-example')].find(button=>button.textContent.includes('Map Yes/No to 0/1')).click();true")

    assert evaluate(window, "document.querySelector('[data-code-editor]').value === 'df = ml.map_values(df, \"group\", {\"No\": 0, \"Yes\": 1})'")
    assert evaluate(window, "window.appState.code_lab.cells[0].execution_count === null")


def test_code_lab_creates_and_exports_a_complete_reviewable_project(workspace_window, monkeypatch, tmp_path):
    from PySide6.QtWidgets import QFileDialog

    window = workspace_window
    evaluate(window, "studioUI.navigate('code_lab'); true")
    wait_for(window, "!!document.querySelector('.code-project-starter')")
    evaluate(window, "document.querySelector('.code-project-starter').open=true; true")
    evaluate(window, "const target=document.querySelector('#code-project-target');target.value='group';target.dispatchEvent(new Event('change',{bubbles:true}));true")
    evaluate(window, "const name=document.querySelector('#code-project-name');name.value='classroom project';name.dispatchEvent(new Event('input',{bubbles:true}));true")
    evaluate(window, "document.querySelector('[data-code-action=project-create]').click();true")
    wait_for(window, "!window.appState.busy && window.appState.code_lab.project?.target === 'group'", timeout=30)

    project = window.bridge.code_project
    assert project["task"] == "classification"
    assert len(window.bridge.code_cells) >= 10
    assert all(cell["execution_count"] is None for cell in window.bridge.code_cells)
    assert pd.read_csv(f"{project['directory']}\\data\\dataset.csv").shape == (4, 2)
    assert evaluate(window, "document.querySelector('.code-project-active')?.textContent.includes('classroom project')")

    evaluate(window, "document.querySelector('.code-cell.python [data-code-action=run]').click();true")
    wait_for(window, "!window.appState.busy && window.appState.code_lab.cells.some(cell=>cell.source.includes('DATA_PATH') && cell.execution_count === 1)", timeout=30)
    assert 'DATA_PATH' in (Path(project["directory"]) / "notebook.ipynb").read_text(encoding="utf-8")

    bundle = tmp_path / "classroom.mlproject.zip"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args, **kwargs: (str(bundle), ""))
    evaluate(window, "document.querySelector('[data-code-action=project-export]').click();true")
    wait_for(window, "!window.appState.busy", timeout=30)
    assert bundle.is_file()

    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args, **kwargs: (str(bundle), ""))
    evaluate(window, "document.querySelector('[data-code-action=project-open]').click();true")
    wait_for(window, "!window.appState.busy && window.appState.code_lab.project?.name === 'classroom project'", timeout=30)
    assert all(cell["execution_count"] is None for cell in window.bridge.code_cells)

    local_notebook = Path(project["directory"]) / "notebook.ipynb"
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args, **kwargs: (str(local_notebook), ""))
    evaluate(window, "document.querySelector('[data-code-action=import]').click();true")
    wait_for(window, "!window.appState.busy && window.appState.code_lab.project?.name === 'classroom project'", timeout=30)
    assert window.bridge.code_project["directory"] == project["directory"]


def test_visuals_has_a_sampled_missingness_map_without_mutating_data(workspace_window):
    window = workspace_window
    evaluate(window, "studioUI.navigate('dataset_visuals'); true")
    wait_for(window, "!!document.querySelector('[data-dv-kind=missing]')")
    evaluate(window, "document.querySelector('[data-dv-kind=missing]').click();true")
    wait_for(window, "window.appState.dataset_visuals?.kind === 'missing' && !!document.querySelector('.dv-evidence-strip')")

    assert evaluate(window, "document.querySelector('.dv-evidence-strip').textContent.includes('missing cells')")
    assert evaluate(window, "document.querySelector('.dv-outlier-rows') === null")
    assert evaluate(window, "window.appState.dataset.rows === 4 && document.querySelector('.dv-chart-tabs [data-dv-kind=missing].active') !== null")


def test_code_lab_shows_and_applies_a_correct_fill_strategy_suggestion(workspace_window):
    window = workspace_window
    evaluate(window, "studioUI.navigate('code_lab'); true")
    wait_for(window, "!!document.querySelector('[data-code-editor]')")
    source = "df = pd.DataFrame({'measurement': [1.0, None, 3.0]})\ndf = ml.fill_missing(df, 'measurement', strategy='medain')"
    expression = "const editor=document.querySelector('[data-code-editor]');editor.value=" + json.dumps(source) + ";editor.dispatchEvent(new Event('input',{bubbles:true}));document.querySelector('[data-code-action=run]').click();true"
    evaluate(window, expression)
    wait_for(window, "!window.appState.busy && window.appState.code_lab.cells[0].outputs.some(o=>o.corrected_source)", timeout=30)

    assert evaluate(window, "document.querySelector('.code-suggestion')?.textContent.includes('Did you mean `median`')")
    evaluate(window, "document.querySelector('[data-code-action=apply-suggestion]').click();true")
    assert evaluate(window, "document.querySelector('[data-code-editor]').value.includes(\"strategy='median'\")")
    assert evaluate(window, "window.appState.code_lab.cells[0].source.includes(\"strategy='medain'\")")
