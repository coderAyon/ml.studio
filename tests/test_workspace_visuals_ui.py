import json
from pathlib import Path

import pandas as pd
import pytest
from PySide6.QtCore import QEvent, QSettings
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
        window.view.setPage(None)
        window.web_page.deleteLater()
        window.profile.deleteLater()
        window.controller.deleteLater()
        window.deleteLater()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.processEvents()


def test_home_and_data_are_distinct_modules(workspace_window):
    window = workspace_window
    assert window.windowTitle() == "Machine Learning Studio"
    assert evaluate(window, "document.title") == "Machine Learning Studio"
    assert evaluate(window, "document.querySelector('.easy-dataset-table') === null")
    assert evaluate(window, "document.querySelector('#active-dataset-name').textContent") == "sample.csv"
    facts = json.loads(evaluate(window, "JSON.stringify([...document.querySelectorAll('.workspace-dataset-facts dd')].map(value=>value.textContent))"))
    assert facts == ["4", "2", "0", "0", "0", "0"]
    nav = json.loads(evaluate(window, "JSON.stringify([...document.querySelectorAll('#navigation button')].map(b=>b.textContent.trim()))"))
    assert nav == ["Home", "Data", "Explore", "Preprocessing", "Model Lab", "Evaluation", "Workflow", "Code Lab"]
    window.resize(900, 680)
    wait_for(window, "innerWidth < 1100")
    assert evaluate(window, "getComputedStyle(document.querySelector('.workspace-unified')).gridTemplateColumns.split(' ').length === 2")
    evaluate(window, "document.querySelector('[data-dataset-preview]').click(); true")
    wait_for(window, "studioUI.page === 'data' && view.dataTab === 'preview' && !!document.querySelector('.easy-dataset-table')")
    assert evaluate(window, "!document.querySelector('.studio-file-menu[open]')")
    evaluate(window, "document.querySelector('#navigation [data-page=dataset_visuals]').click(); true")
    wait_for(window, "studioUI.page === 'dataset_visuals' && visualsHub.tab === 'charts'")
    assert evaluate(window, "!document.querySelector('.easy-dataset-table') && !document.querySelector('[data-dataset-preview]')")
    evaluate(window, "document.querySelector('#content > .page-title [data-page=preprocessing]').click(); true")
    wait_for(window, "studioUI.page === 'preprocessing'")
    evaluate(window, "document.querySelector('.preprocessing-page > .page-title [data-page=models]').click(); true")
    wait_for(window, "studioUI.page === 'models' && !!document.querySelector('#minimal-algorithm')")
    evaluate(window, "document.querySelector('#navigation [data-page=data]').click(); true")
    wait_for(window, "studioUI.page === 'data' && !!document.querySelector('.easy-dataset-table')")
    assert evaluate(window, "!document.querySelector('#active-dataset-name, [data-studio-data-tab=overview]')")
    assert evaluate(window, "document.querySelector('.easy-dataset-table table tbody tr') !== null")
    evaluate(window, "document.querySelector('[data-studio-data-tab=profile]').click();true")
    assert evaluate(window, "document.querySelector('#content table').textContent.includes('Most frequent')")


def test_dashboard_profile_and_responsive_chart_settings(workspace_window):
    window = workspace_window
    wait_for(window, "document.querySelector('.studio-cover img')?.naturalWidth > 0", timeout=4)
    assert evaluate(window, """JSON.stringify([...document.querySelectorAll('.field-kind-list li')]
        .map(row => row.textContent.trim()))""") == json.dumps(["Numeric1", "Text / category1"], separators=(",", ":"))
    evaluate(window, "document.querySelector('.workspace-unified [data-studio-data-tab=profile]').click();true")
    wait_for(window, "studioUI.page==='data' && !!document.querySelector('[data-convert-field]')")
    evaluate(window, "document.querySelector('[data-visuals-tab=charts]').click();true")
    wait_for(window, "!!document.querySelector('.dv-stage .dv-result') && !state.busy")
    assert evaluate(window, "!document.querySelector('.dv-outlier-rows, .dv-calculations, [data-action=dv_rows], #scatter-brush') && !document.querySelector('#content').textContent.includes('Selected records')")
    assert evaluate(window, """document.querySelector('.dv-plot').getBoundingClientRect().top < innerHeight &&
        document.querySelector('.dv-workspace').getBoundingClientRect().left >=
        document.querySelector('.dv-result').getBoundingClientRect().right""")
    window.resize(800, 640)
    wait_for(window, "innerWidth <= 850 && document.querySelector('.dv-settings-toggle').offsetHeight > 0")
    assert evaluate(window, "!document.querySelector('#dv-options').offsetHeight && document.documentElement.scrollWidth <= innerWidth")
    evaluate(window, "document.querySelector('.dv-settings-toggle').click();true")
    assert evaluate(window, "document.querySelector('#dv-x').offsetHeight > 0")
    evaluate(window, """document.querySelector('#dv-bins').value=8;
        document.querySelector('#dv-bins').dispatchEvent(new Event('input',{bubbles:true}));
        document.querySelector('[data-action=dv_draw]').click();true""")
    wait_for(window, "state.dataset_visuals?.config.bins===8 && !state.busy")
    assert evaluate(window, "document.querySelector('.dv-settings-toggle').getAttribute('aria-expanded')==='true'")
    assert evaluate(window, "state.dataset.version===0 && state.dataset.rows===4")


def test_explore_draws_on_demand_and_refreshes_a_reimported_file(workspace_window):
    window = workspace_window
    evaluate(window, "document.querySelector('[data-dataset-preview]').click();true")
    wait_for(window, "studioUI.page==='data' && !!document.querySelector('.easy-dataset-table')")
    assert evaluate(window, "datasetVisual.autoKey==='' && !state.dataset_visuals")
    evaluate(window, "document.querySelector('#navigation [data-page=dataset_visuals]').click();true")
    wait_for(window, "state.dataset_visuals?.kind==='histogram' && !state.busy && !document.querySelector('.easy-dataset-table')")
    controller = window.controller
    replacement = pd.DataFrame({'distance': [1., 2., 3.], 'time': [2., 5., 7.]})
    replacement.to_csv(controller.source, index=False)
    controller.dataset = DatasetVersions(replacement)
    controller.refresh_data()
    window.bridge.publish()
    wait_for(window, "state.dataset_visuals?.kind==='scatter' && !state.busy")
    assert evaluate(window, "document.querySelector('#dv-x').value==='distance' && document.querySelector('#dv-y').value==='time'")
    assert evaluate(window, "!!document.querySelector('#linked-scatter') && !document.querySelector('.dv-outlier-rows, .dv-calculations, #scatter-brush') && !document.querySelector('#content').textContent.includes('Selected records')")


def test_compact_home_headers_and_code_lab_navigation(workspace_window):
    window = workspace_window
    window.resize(800, 600)
    wait_for(window, "innerWidth === 800 && window.innerHeight < 650")
    layout = json.loads(evaluate(window, """(() => {
        const cover = document.querySelector('.studio-cover.has-dataset').getBoundingClientRect();
        const facts = document.querySelector('.workspace-unified').getBoundingClientRect();
        return JSON.stringify({cover:cover.height, details:Math.ceil(facts.bottom), height:innerHeight});
    })()"""))
    assert layout["cover"] < 180 and layout["details"] <= layout["height"], layout
    for page in ("home", "data", "dataset_visuals", "models", "code_lab"):
        evaluate(window, f"document.querySelector('#navigation [data-page={page}]').click(); true")
        wait_for(window, f"studioUI.page === '{page}'")
        assert evaluate(window, """(() => {
            const mark = document.querySelector('.studio-heading-mark').getBoundingClientRect();
            const title = document.querySelector('.studio-heading h1').getBoundingClientRect();
            return Math.abs(title.left - mark.right) <= 14;
        })()""")
    assert evaluate(window, "document.querySelector('#navigation [data-page=code_lab]').getAttribute('aria-current') === 'page'")
    assert evaluate(window, "!!document.querySelector('[data-code-editor]')")
    evaluate(window, "document.querySelector('#sidebar-toggle').click();true")
    assert evaluate(window, "document.querySelector('#sidebar-toggle').getAttribute('aria-expanded') === 'false' && getComputedStyle(document.querySelector('#studio-sidebar')).display === 'none'")
    evaluate(window, "document.querySelector('#sidebar-toggle').click();true")
    assert evaluate(window, "document.querySelector('#navigation [data-page=code_lab]').getClientRects().length === 1")


def test_data_tabs_share_one_set_of_file_actions(workspace_window):
    window = workspace_window
    evaluate(window, "studioUI.navigate('data'); true")
    selectors = {'rows': '.easy-dataset-table', 'profile': '.studio-profile-table', 'history': '.activity-row'}
    for tab in ("rows", "profile", "history", "rows"):
        evaluate(window, f"document.querySelector('[data-studio-data-tab={tab}]').click(); true")
        assert evaluate(window, f"""document.querySelector('#studio-data-view').dataset.dataView === '{tab}' &&
            document.querySelector('[data-studio-data-tab][aria-pressed=true]').dataset.studioDataTab === '{tab}'""")
        for name, selector in selectors.items():
            assert evaluate(window, f"!!document.querySelector('#studio-data-view {selector}')") == (name == tab)
        assert evaluate(window, "!document.querySelector('.outlier-overview, .outlier-limits')")
        assert evaluate(window, "!!document.querySelector('#studio-data-view .studio-data-view-heading')") == (tab != "rows")
        assert evaluate(window, "document.querySelectorAll('#content [data-action=import]').length") == 0
        for action in ("import_advanced", "export_csv", "save", "remove_dataset"):
            assert evaluate(window, f"document.querySelectorAll('[data-action={action}]').length") == 1
        assert evaluate(window, "!document.querySelector('.studio-file-menu').open")
        assert evaluate(window, "document.querySelectorAll('[data-studio-data-tab]').length === 3 && !document.querySelector('[data-tab]')")
    evaluate(window, "document.querySelector('.studio-file-menu > summary').click(); true")
    assert evaluate(window, "[...document.querySelectorAll('.studio-file-actions button')].every(b=>b.getClientRects().length > 0)")

    window.controller.dataset = None
    window.controller.source = None
    window.bridge.publish()
    wait_for(window, "state.dataset === null")
    assert evaluate(window, "document.querySelectorAll('#content [data-action=import]').length") == 1
    assert evaluate(window, "document.querySelectorAll('#content [data-action=import_advanced]').length") == 1


def test_wide_data_shows_more_columns_on_request_and_profiles_them_all(workspace_window):
    window = workspace_window
    controller = window.controller
    controller.dataset = DatasetVersions(pd.DataFrame({f"value_{i}": range(100) for i in range(26)}))
    controller.refresh_data()
    window.bridge.publish()
    evaluate(window, "studioUI.navigate('data');true")
    wait_for(window, "state.dataset.columns===26 && !!document.querySelector('.easy-dataset-table')")
    assert evaluate(window, """document.querySelectorAll('[data-sort-column]').length===20 &&
        document.querySelector('.easy-column-bar').textContent.includes('20 of 26 columns shown') &&
        !document.querySelector('#studio-data-target')""")
    evaluate(window, "document.querySelector('[data-studio-data-tab=profile]').click();true")
    assert evaluate(window, "document.querySelectorAll('.studio-profile-table tbody tr').length===26")
    evaluate(window, "document.querySelector('[data-studio-data-tab=rows]').click();true")
    evaluate(window, "document.querySelector('[data-action=easy_columns_all]').click();true")
    assert evaluate(window, "document.querySelectorAll('[data-sort-column]').length===26")
    evaluate(window, """document.querySelector('[data-studio-data-tab=profile]').click();
        document.querySelector('[data-studio-data-tab=rows]').click();true""")
    assert evaluate(window, "document.querySelectorAll('[data-sort-column]').length===26")


def test_workspace_mode_choices_are_clear_and_separate_from_dataset(workspace_window):
    window = workspace_window
    assert evaluate(window, "!document.querySelector('.sidebar-dataset')")
    assert evaluate(window, "document.querySelector('.workspace-mode-heading')?.textContent.includes('Choose a workspace')")
    assert evaluate(window, "document.querySelector('[data-workspace-mode=ml]')?.textContent.includes('Machine learning') && document.querySelector('[data-workspace-mode=ml]')?.getAttribute('aria-label') === 'Machine learning workspace'")
    assert evaluate(window, "document.querySelector('[data-workspace-mode=business]')?.textContent.includes('Business analysis') && document.querySelector('[data-workspace-mode=business]')?.getAttribute('aria-label') === 'Business analysis workspace'")
    evaluate(window, "document.querySelector('[data-workspace-mode=business]').click();true")
    wait_for(window, "window.appState.business.enabled === true && document.querySelector('[data-workspace-mode=business]').getAttribute('aria-pressed') === 'true'")
    assert evaluate(window, "!document.querySelector('.sidebar-dataset')")
    assert evaluate(window, "document.querySelector('.workspace-mode-transition') === null")


def test_dataset_pipeline_editor_previews_edits_and_applies_one_version(workspace_window):
    window = workspace_window
    original = window.controller.dataset.current.copy()
    evaluate(window,"studioUI.navigate('preprocessing');document.querySelector('[data-recipe-action=show]').click();true")
    evaluate(window, """document.querySelector('[data-recipe-add="Transform measurement"]').click();
      const col=document.querySelector('[data-recipe-setting=column]');
      col.value='measurement';col.dispatchEvent(new Event('change',{bubbles:true}));true""")
    evaluate(window, "document.querySelector('[data-recipe-action=preview-step]').click();true")
    wait_for(window,"state.recipe.preview?.selected === 0 && !state.busy")
    assert evaluate(window,"!document.querySelector('[data-recipe-action=apply]')")
    evaluate(window, "document.querySelector('[data-recipe-action=preview]').click();true")
    wait_for(window,"state.recipe.preview?.selected === null && !!document.querySelector('[data-recipe-action=apply]') && !state.busy")
    pd.testing.assert_frame_equal(original,window.controller.dataset.current)
    evaluate(window, "document.querySelector('[data-recipe-action=apply]').click();true")
    wait_for(window,"state.dataset.version===1 && !state.busy")
    assert window.controller.dataset.current["measurement"].iloc[0] == 0
    assert evaluate(window,"state.dataset.exploratory_preprocessing")
    evaluate(window, "cmd('undo');true")
    wait_for(window,"state.dataset.version===0 && !state.busy")
    pd.testing.assert_frame_equal(original,window.controller.dataset.current)


def test_redesigned_shell_imports_excel_trains_and_reopens_a_named_model(workspace_window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog, QInputDialog, QMessageBox
    from sklearn.datasets import load_iris

    window = workspace_window
    records = load_iris(as_frame=True).frame
    workbook = tmp_path / "iris.xlsx"
    with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
        pd.DataFrame({"Notes": ["Data is on the Iris sheet"]}).to_excel(writer, sheet_name="Readme", index=False)
        records.to_excel(writer, sheet_name="Iris", index=False)
    sheet_prompts = []
    def choose_sheet(parent, title, label, names, index, editable):
        sheet_prompts.append(list(names))
        return "Iris", True
    monkeypatch.setattr(QInputDialog, "getItem", choose_sheet)
    before = workbook.read_bytes()
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.StandardButton.Yes)
    monkeypatch.setattr(QFileDialog,"getOpenFileName",lambda *_: (str(workbook),""))
    assert evaluate(window, "document.querySelector('#content > .page-title [data-action=remove_dataset]') !== null && document.querySelector('#content > .page-title [data-action=import]') === null")
    evaluate(window,"document.querySelector('#content > .page-title [data-action=remove_dataset]').click();true")
    wait_for(window,"state.dataset === null && studioUI.page === 'home'")
    evaluate(window,"document.querySelector('#content [data-action=import]').click();true")
    wait_for(window,"state.dataset?.rows===150 && studioUI.page==='home' && !state.busy")
    assert sheet_prompts == [["Readme", "Iris"]]
    assert evaluate(window, "state.dataset.worksheet") == "Iris"
    assert evaluate(window, "document.querySelector('#active-dataset-name').textContent") == "iris.xlsx"
    assert evaluate(window, "document.querySelector('#content > .page-title [data-action=remove_dataset]') !== null && document.querySelector('#content > .page-title [data-action=import]') === null")
    evaluate(window,"document.querySelector('#navigation [data-page=models]').click();true")
    assert evaluate(window, "document.querySelector('#minimal-target').getAttribute('aria-describedby')==='studio-prediction-target-hint'")
    evaluate(window,"const choice=document.querySelector('#minimal-target');choice.value='target';choice.dispatchEvent(new Event('change',{bubbles:true}));true")
    wait_for(window,"state.target==='target'")
    evaluate(window,"studioUI.navigate('models');true")
    assert evaluate(window, """!document.querySelector('.minimal-evaluation') &&
        !document.querySelector('[data-studio-disclosure=compare]').open &&
        document.querySelector('#easy-test-size').getClientRects().length > 0 &&
        document.querySelector('[data-edit-model-inputs]').getClientRects().length > 0 &&
        document.querySelector('#model-tune').getClientRects().length > 0""")
    def choose_algorithm(name):
        evaluate(window, f"""(() => {{const choice=document.querySelector('#minimal-algorithm');
            choice.focus(); choice.value={json.dumps(name)};
            choice.dispatchEvent(new Event('change',{{bubbles:true}}));return true;}})()""")
    choose_algorithm("Random Forest")
    evaluate(window, """const depth=document.querySelector('#model-param-max_depth');
        depth.value='11';depth.dispatchEvent(new Event('change',{bubbles:true}));true""")
    choose_algorithm("Decision Tree")
    assert evaluate(window, "document.querySelector('#model-param-max_depth').value !== '11'")
    choose_algorithm("Random Forest")
    assert evaluate(window, "document.querySelector('#model-param-max_depth').value === '11'")
    choose_algorithm("KNN")
    assert evaluate(window, """document.querySelector('#minimal-target').value==='target' &&
        document.querySelector('#model-param-n_neighbors').getClientRects().length > 0""")
    evaluate(window, """(() => {const share=document.querySelector('#easy-test-size');share.value='0.2';
        share.dispatchEvent(new Event('change',{bubbles:true}));return true;})()""")
    assert evaluate(window, "document.querySelector('.easy-training-plan').textContent.includes('30 rows')")
    evaluate(window,"document.querySelector('[data-studio-disclosure=compare] > summary').click();true")
    assert evaluate(window, "document.querySelector('[data-compare-method=KNN]').getClientRects().length > 0")
    assert evaluate(window, "minimalChosenAlgorithm()") == "KNN"
    assert evaluate(window, "!document.querySelector('[data-action=simple_train]').disabled")
    evaluate(window,"document.querySelector('[data-action=simple_train]').click();true")
    wait_for(window,"state.model?.metadata.target==='target' && state.model.metadata.algorithm==='KNN' && !state.busy")
    assert evaluate(window, "state.model.metadata.test_rows") == 30
    wait_for(window, "studioUI.page==='results' && !!document.querySelector('.run-classes .model-confusion-table')")
    assert evaluate(window, """document.querySelector('.run-classes .model-confusion-table tbody').rows.length === 3 &&
        document.querySelector('.run-metrics').textContent.includes('Accuracy')""")
    evaluate(window,"studioUI.navigate('models');true")
    assert evaluate(window, """
        document.querySelector('#studio-model-results').getBoundingClientRect().width ===
        document.querySelector('.model-lab-setup').getBoundingClientRect().width""")
    assert evaluate(window, "document.querySelector('.studio-headline-metrics').textContent.includes('Accuracy') && !document.querySelector('.studio-model-report').open")
    evaluate(window,"document.querySelector('.studio-model-report > summary').click();true")
    assert evaluate(window, "document.querySelector('.model-confusion-table').closest('details').querySelector('summary').getClientRects().length > 0")
    evaluate(window,"studioUI.navigate('predictions');const form=document.querySelector('#studio-model-name');form.name.value='Iris classifier';form.requestSubmit();true")
    wait_for(window,"state.model.metadata.display_name==='Iris classifier'")
    model = tmp_path / "iris.mlmodel"
    monkeypatch.setattr(QFileDialog,"getSaveFileName",lambda *_: (str(model),""))
    evaluate(window,"studioUI.navigate('models');document.querySelector('.studio-module-bar [data-action=save_model]').click();true")
    wait_for(window,"state.recent_files.model?.[0]?.name==='iris.mlmodel'")
    monkeypatch.setattr(QFileDialog,"getOpenFileName",lambda *_: (str(model),""))
    evaluate(window,"document.querySelector('.studio-module-bar [data-action=load_model]').click();true")
    wait_for(window,"!state.busy && state.model.metadata.display_name==='Iris classifier'")
    assert model.is_file() and workbook.read_bytes()==before

    incoming = tmp_path / "unlabeled.csv"
    records.drop(columns="target").iloc[:7].to_csv(incoming, index=False)
    monkeypatch.setattr(QFileDialog,"getOpenFileName",lambda *_: (str(incoming),""))
    evaluate(window,"studioUI.navigate('predictions');document.querySelector('[data-action=student_prediction_import]').click();true")
    wait_for(window,"state.predictions?.input?.rows===7 && !state.busy")
    evaluate(window,"document.querySelector('[data-action=student_prediction_run]').click();true")
    wait_for(window,"state.predictions?.output?.rows===7 && !state.busy")
    output = tmp_path / "predictions.csv"
    monkeypatch.setattr(QFileDialog,"getSaveFileName",lambda *_: (str(output),""))
    evaluate(window,"document.querySelector('[data-action=prediction_export]').click();true")
    assert len(pd.read_csv(output)) == 7

    evaluate(window, """studioUI.navigate('models');
        for (const method of document.querySelectorAll('[data-compare-method]')) {
            method.checked = ['KNN','Decision Tree'].includes(method.dataset.compareMethod);
        }
        document.querySelector('[data-compare-method=KNN]').dispatchEvent(new Event('change',{bubbles:true}));
        document.querySelector('[data-action=simple_compare]').click();true""")
    wait_for(window, "state.comparison?.length===2 && !state.busy")
    wait_for(window, "studioUI.page==='results' && !!document.querySelector('.run-comparison')")
    evaluate(window, """const saved = document.querySelector('#saved-result-run');
        const previous = state.experiments.find(run=>run.algorithm==='KNN' &&
          !state.comparison.some(entry=>entry.id===run.id));
        saved.value=String(previous.id);
        saved.dispatchEvent(new Event('change',{bubbles:true}));true""")
    wait_for(window, """document.querySelector('#saved-result-run')?.value === String(previous.id) &&
        document.querySelector('.run-overview h2')?.textContent==='KNN' &&
        document.querySelector('.run-prediction-pages')?.textContent.includes('of 30') &&
        !!document.querySelector('.run-classes .model-confusion-table')""")
    evaluate(window,"studioUI.navigate('models');true")
    assert evaluate(window, """document.querySelector('#studio-model-results .model-comparison-table').getClientRects().length > 0 &&
        state.comparison.every(item=>item.result.metadata.test_rows===30)""")


def test_model_lab_exposes_and_runs_the_regression_catalog(workspace_window):
    window = workspace_window
    controller = window.controller
    controller.dataset = DatasetVersions(pd.DataFrame({
        'x': range(40), 'target': [1 + x * .2 + x*x * .05 for x in range(40)],
    }))
    controller.refresh_data()
    controller.target.setCurrentText('')
    window.bridge.publish()
    wait_for(window, "state.dataset.rows === 40 && state.target === ''")
    evaluate(window, "studioUI.navigate('models'); true")
    assert evaluate(window, """document.querySelector('.model-algorithm-field').textContent.includes('choose Regression') &&
        ![...document.querySelector('#minimal-algorithm').options].some(item => item.value === 'Linear Regression')""")
    evaluate(window, """(() => {
        const target = document.querySelector('#minimal-target');
        target.value = 'target';
        target.dispatchEvent(new Event('change', {bubbles:true}));
        return true;
    })()""")
    wait_for(window, "state.target === 'target' && document.querySelector('#minimal-task').value === 'regression'")
    assert evaluate(window, """(() => {
        const select = document.querySelector('#minimal-algorithm');
        const methods = [...select.options].slice(1).map(option => option.value).sort();
        const compared = [...document.querySelectorAll('[data-compare-method]')].map(input => input.dataset.compareMethod).sort();
        return select.selectedOptions[0].textContent.includes('Linear Regression') &&
            JSON.stringify(methods) === JSON.stringify(state.regression_algorithms) &&
            JSON.stringify(compared) === JSON.stringify(methods) &&
            ['Polynomial Regression','Huber Regression','Poisson Regression','Histogram Gradient Boosting Regressor']
                .every(name => methods.includes(name));
    })()""")
    evaluate(window, """(() => {
        const methods = [...document.querySelectorAll('[data-compare-method]')];
        methods.forEach(input => {input.checked = ['Linear Regression','Polynomial Regression'].includes(input.dataset.compareMethod);});
        methods.find(input => input.checked).dispatchEvent(new Event('change', {bubbles:true}));
        document.querySelector('[data-action=simple_compare]').click();
        return true;
    })()""")
    wait_for(window, "state.comparison.length === 2 && !state.busy && studioUI.page === 'results'")
    assert evaluate(window, """(() => {
        const results = state.comparison;
        const linear = results.find(run => run.algorithm === 'Linear Regression');
        const polynomial = results.find(run => run.algorithm === 'Polynomial Regression');
        return linear.result.metrics.RMSE > 1 && polynomial.result.metrics.RMSE < 1e-10 &&
            JSON.stringify(linear.result.metadata.test_positions) === JSON.stringify(polynomial.result.metadata.test_positions);
    })()""")


def test_algorithm_comparison_uses_responsive_selectable_tiles(workspace_window):
    window = workspace_window
    controller = window.controller
    controller.dataset = DatasetVersions(pd.DataFrame({'value': range(20), 'target': ['A', 'B'] * 10}))
    controller.refresh_data()
    controller.target.setCurrentText('')
    window.bridge.publish()
    wait_for(window, "state.dataset.rows === 20 && state.target === ''")
    evaluate(window, "studioUI.navigate('models'); document.querySelector('.model-lab-compare > summary').click(); true")
    assert evaluate(window, """(() => {
        const panel = document.querySelector('.model-lab-compare');
        const choices = panel.querySelector('[data-compare-featured]');
        return getComputedStyle(choices).display === 'grid' &&
            getComputedStyle(choices).gridTemplateColumns.split(' ').length === 3 &&
            panel.querySelector('summary [data-compare-selected-count]').textContent === '3 selected' &&
            panel.querySelector('[data-action=simple_compare]').disabled &&
            panel.querySelector('[data-compare-selection-help]').textContent.includes('target column');
    })()""")
    evaluate(window, """document.querySelector('.model-more-algorithms > summary').click();
        document.querySelector('[data-compare-method=KNN]').closest('label').click(); true""")
    assert evaluate(window, """document.querySelector('[data-compare-method=KNN]').checked &&
        document.querySelector('[data-compare-selected-count]').textContent === '4 selected'""")

    window.resize(800, 680)
    wait_for(window, "innerWidth <= 850")
    assert evaluate(window, """(() => {
        const panel = document.querySelector('.model-lab-compare');
        const columns = [...panel.querySelectorAll('.compare-method-grid')].map(grid =>
            getComputedStyle(grid).gridTemplateColumns.split(' ').length);
        return columns.length === 2 && columns.every(count => count >= 1 && count < 3) &&
            panel.scrollWidth <= panel.clientWidth + 1;
    })()""")


def test_model_lab_checks_stratified_holdout_before_training(workspace_window):
    window = workspace_window
    controller = window.controller
    controller.dataset = DatasetVersions(pd.DataFrame({
        'value': range(20), 'target': ['common'] * 18 + ['rare'] * 2,
        'invalid': ['common'] * 19 + ['rare'],
    }))
    controller.refresh_data()
    controller.target.setCurrentText('')
    window.bridge.publish()
    wait_for(window, "state.dataset.rows === 20 && state.target === ''")
    evaluate(window, "studioUI.navigate('models'); true")
    assert evaluate(window, """document.querySelector('.easy-training-plan').textContent.includes('Choose a target') &&
        !document.querySelector('.easy-training-plan').textContent.includes('rows')""")

    def change(selector, value):
        evaluate(window, f"""(() => {{
            const field = document.querySelector('{selector}');
            field.value = {json.dumps(value)};
            field.dispatchEvent(new Event('change', {{bubbles:true}}));
            return true;
        }})()""")

    change('#minimal-target', 'invalid')
    wait_for(window, "document.querySelector('.easy-training-plan').textContent.includes('at least two rows')")
    assert evaluate(window, """document.querySelector('[data-action=simple_train]').disabled &&
        document.querySelector('[data-action=simple_compare]').disabled""")
    change('#minimal-target', 'target')
    change('#easy-test-size', '0.1')
    wait_for(window, """document.querySelector('.easy-training-plan').textContent.includes('18 rows') &&
        document.querySelector('.easy-training-plan').textContent.includes('Some classes have no test rows')""")
    assert evaluate(window, "!document.querySelector('[data-action=simple_train]').disabled")
    evaluate(window, "document.querySelector('[data-action=simple_train]').click(); true")
    wait_for(window, "!state.busy && state.model?.metadata.protocol === 'Stratified holdout'")
    assert controller.result.metadata['training_rows'] == 18
    assert controller.result.metadata['test_rows'] == 2


def test_model_lab_explains_row_limit_before_showing_a_split(workspace_window):
    window = workspace_window
    controller = window.controller
    controller.dataset = DatasetVersions(pd.DataFrame({"value": range(20001), "target": ["A", "B"] * 10000 + ["A"]}))
    controller.refresh_data()
    controller.target.setCurrentText("target")
    window.bridge.publish()
    evaluate(window,"studioUI.navigate('models');true")
    wait_for(window,"state.dataset?.rows===20001 && state.target==='target' && !!document.querySelector('.model-lab-run')")
    assert evaluate(window, """document.querySelector('[data-action=simple_train]').disabled &&
        document.querySelector('[data-action=simple_compare]').disabled &&
        document.querySelector('[data-model-input-problem]').textContent.includes(num(state.training_limits.max_rows)) &&
        !document.querySelector('.easy-training-plan').textContent.includes('Planned train')""")
    assert evaluate(window, """(() => {
        const mh = document.querySelector('#model-lab-model-heading').getBoundingClientRect();
        const vh = document.querySelector('#model-lab-validation-heading').getBoundingClientRect();
        const sf = document.querySelector('.model-lab-split .form-field').getBoundingClientRect();
        const sp = document.querySelector('.easy-training-plan').getBoundingClientRect();
        const cIn = document.querySelector('#model-param-C').getBoundingClientRect();
        const tSel = document.querySelector('#model-tune').getBoundingClientRect();
        return document.querySelectorAll('label.form-field').length === 0
            && !!document.querySelector('[data-model-input-problem] [data-model-filter-rows]')
            && Math.abs(mh.top - vh.top) <= 2
            && Math.abs(sf.top - sp.top) <= 1
            && Math.abs(cIn.top - tSel.top) <= 1
            && Math.abs(cIn.height - tSel.height) <= 1;
    })()""")
    evaluate(window, "document.querySelector('[data-model-filter-rows]').click();true")
    wait_for(window,"view.page==='preprocessing' && !!document.querySelector('[data-prep-area=filters]')")


def test_model_lab_reuses_saved_group_design_and_labels_exploratory_runs(workspace_window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog
    from mlstudio.data import Transformation

    window = workspace_window
    controller = window.controller
    frame = pd.DataFrame({'x':range(120), 'entity':[f'group-{n // 12}' for n in range(120)], 'target':[0, 1] * 60})
    frame.loc[5, 'x'] = float('nan')
    source = tmp_path / 'grouped.csv'
    frame.to_csv(source, index=False)
    controller.source = str(source)
    controller.dataset = DatasetVersions(frame)
    controller.dataset.apply(Transformation('Fill missing', ['x']))
    controller.refresh_data()
    controller.target.setCurrentText('target')
    window.bridge.publish()
    wait_for(window, "state.dataset?.version===1 && state.target==='target'")
    evaluate(window, "cmd('research_config',{protocol:'group',group:'entity'});true")
    wait_for(window, "state.research.config.protocol==='group'")

    project = tmp_path / 'grouped-project.json'
    controller.save_project(str(project))
    evaluate(window, "cmd('research_config',{protocol:'random',group:''});true")
    wait_for(window, "state.research.config.protocol==='random'")
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *_: (str(project), ''))
    evaluate(window, "cmd('open');true")
    wait_for(window, "!state.busy && state.research.config.group==='entity'")
    assert controller.validation_options['protocol'] == 'group'

    evaluate(window, "cmd('training_preview',{test_size:0.25});true")
    wait_for(window, "state.preprocessing.training_preview?.training_rows===84 && !state.busy")
    assert evaluate(window, "!state.preprocessing.training_preview.numeric_columns.includes('entity')")

    evaluate(window, "studioUI.navigate('models');window.confirm=()=>true;true")
    wait_for(window, """document.querySelector('.easy-training-plan').textContent.includes('Grouped holdout') &&
        document.querySelector('.easy-training-plan').textContent.includes('84 rows') &&
        document.querySelector('.easy-training-plan').textContent.includes('36 rows')""")
    evaluate(window, "document.querySelector('[data-action=simple_train]').click();true")
    wait_for(window, "state.model?.metadata.protocol==='Grouped holdout' && !state.busy")
    meta = controller.result.metadata
    test_positions = meta['test_positions']
    assert len(test_positions) == 36
    assert set(frame.iloc[test_positions].entity).isdisjoint(frame.drop(index=test_positions).entity)
    assert 'entity' not in meta['features']
    assert evaluate(window, "document.querySelector('.run-overview .tag.orange').textContent.includes('Full-data cleaning')")
    assert evaluate(window, "!document.querySelector('.run-overview').textContent.includes('Training-only preprocessing')")


def test_prepare_data_renders_advanced_training_controls(workspace_window):
    window = workspace_window
    evaluate(window, "studioUI.navigate('preprocessing'); true")
    assert evaluate(window, "!!document.querySelector('.prep-findings') && !document.querySelector('.prep-training, .prep-toolbox, .prep-review')")
    evaluate(window, "document.querySelector('[data-prep-section=training]').click();true")
    wait_for(window, "!!document.querySelector('#prep-imputation')")
    assert evaluate(window, "document.querySelectorAll('#prep-imputation option').length === 5")
    assert evaluate(window, "document.querySelector('#prep-scaling [value=quantile_normal]') && !!document.querySelector('#prep-scaling [value=quantile_uniform]')")
    assert evaluate(window, "document.querySelector('#prep-knn_neighbors').parentElement.hidden && document.querySelector('#prep-constant_value').parentElement.hidden")
    evaluate(window, """const method=document.querySelector('#prep-imputation');
        method.value='knn';method.dispatchEvent(new Event('change',{bubbles:true}));
        document.querySelector('#prep-group-categories summary').click();
        document.querySelector('#prep-group-rare').click();true""")
    assert evaluate(window, "document.querySelector('#prep-knn_neighbors').offsetWidth>0 && document.querySelector('#prep-category_min_count').offsetWidth>0")
    evaluate(window, "document.querySelector('[data-action=prep_save_training]').click();true")
    wait_for(window, "state.preprocessing.preparation.category_min_count===5 && !state.busy")
    assert window.controller.preparation['imputation'] == 'knn'


def test_business_pages_own_their_controls_and_apply_only_their_edits(workspace_window):
    window = workspace_window
    frame = pd.DataFrame({"sales": [2.,5.,7.,11.], "region": ["East","West"]*2,
                          "product": ["A","A","B","B"], "day": ["2026-01-01"]*2+["2026-02-01"]*2})
    window.controller.dataset = DatasetVersions(frame)
    window.controller.refresh_data()
    window.bridge.publish()
    evaluate(window, "document.querySelector('[data-workspace-mode=business]').click();true")
    wait_for(window, "state.business.enabled && !state.busy")
    pages = {"business": set(), "business_setup": {"title","aggregate","measure","cost","customer"},
             "business_segments": {"dimension","top_n"}, "business_trends": {"date","grain","date_from","date_to"},
             "business_drivers": {"driver_dimension","driver_date","driver_grain"},
             "business_pivot": {"pivot_row","pivot"}, "business_scenario": {"target","scenario_percent"},
             "business_data": {"filter-column","filter-op"}, "business_report": set()}

    def check_pages():
        for page, keys in pages.items():
            evaluate(window, f"navigate('{page}');true")
            actual = evaluate(window, "JSON.stringify([...document.querySelectorAll('[data-business-field]')].map(el=>el.dataset.businessField))")
            assert set(json.loads(actual)) == keys, page
    check_pages()
    evaluate(window, """const bizSet=(key,value)=>{const el=document.getElementById('biz-'+key);el.value=value;
        el.dispatchEvent(new Event('change',{bubbles:true}));};
        navigate('business_setup');bizSet('title','Sales <review>');bizSet('aggregate','sum');bizSet('measure','sales');
        document.querySelector('[data-business-build]').click();true""")
    wait_for(window, "state.business.result?.metric.value===25 && !state.busy")
    evaluate(window, "navigate('business');true")
    assert evaluate(window, "document.querySelector('.page-title h1').textContent==='Sales <review>' && !!document.querySelector('[data-business-build]')")
    check_pages()
    evaluate(window, """navigate('business_segments');bizSet('dimension','region');
        navigate('business_pivot');bizSet('pivot_row','product');bizSet('pivot','region');
        document.querySelector('[data-business-build]').click();true""")
    wait_for(window, "state.business.result?.pivot?.columns[0]==='product' && !state.busy")
    assert window.bridge.business.result['segments'] is None
    evaluate(window, "navigate('business_segments');true")
    assert evaluate(window, "document.querySelector('#biz-dimension').value==='region'")
    evaluate(window, "document.querySelector('[data-business-build]').click();true")
    wait_for(window, "state.business.result?.segments?.table.columns[0]==='region' && !state.busy")
    assert window.bridge.business.result['pivot']['data'] == [['A',2.,5.], ['B',7.,11.]]
    evaluate(window, "navigate('business_scenario');bizSet('scenario_percent','20');document.querySelector('[data-business-build]').click();true")
    wait_for(window, "state.business.result?.scenario.value===30 && !state.busy")

    from PySide6.QtWidgets import QMessageBox
    from unittest.mock import patch
    with patch.object(QMessageBox, 'question', return_value=QMessageBox.StandardButton.Yes):
        window.bridge.remove_dataset()
    window.bridge.publish()
    wait_for(window, 'state.dataset===null')
    check_pages()
    evaluate(window, "navigate('business_pivot');true")
    assert evaluate(window, "document.querySelector('#biz-pivot_row').matches(':disabled') && !!document.querySelector('[data-action=import]')")
    evaluate(window, "navigate('business_report');true")
    assert evaluate(window, "!!document.querySelector('#content [data-action=open]') && document.querySelector('[data-business-export=html]').disabled")


def test_preprocessing_toolbox_previews_applies_and_reverses_scaling(workspace_window):
    window = workspace_window
    window.controller.target.setCurrentText('group')
    window.bridge.publish()
    evaluate(window, "studioUI.navigate('preprocessing'); true")
    evaluate(window, "document.querySelector('[data-prep-section=filters]').click();true")
    wait_for(window, "!!document.querySelector('.prep-toolbox #prep-operation')")
    assert evaluate(window, "['Normalize feature','De-normalize feature','Discretize feature','One-hot encode','Remove sparse feature','Remove constant feature','Randomize rows','Fill missing','Remove duplicates'].every(name=>[...document.querySelectorAll('#prep-operation option')].some(option=>option.value===name))")

    before = window.controller.dataset.current.measurement.tolist()
    evaluate(window, "(()=>{const control=document.querySelector('#prep-operation');control.value='Normalize feature';control.dispatchEvent(new Event('change',{bubbles:true}));return true})()")
    wait_for(window, "!!document.querySelector('#prep-normalize-method')")
    evaluate(window, "document.querySelector('#prep-normalize-method').value='robust';document.querySelector('[data-action=prep_manual_preview]').click();true")
    wait_for(window, "window.appState.preprocessing.preview?.operation.operation==='Normalize feature' && !window.appState.busy")
    assert window.controller.dataset.current.measurement.tolist() == before
    assert evaluate(window, "window.appState.preprocessing.preview.summary.changed_cells===4 && window.appState.preprocessing.preview.exploratory===true")

    evaluate(window, "document.querySelector('[data-action=preprocess_apply]').click();true")
    wait_for(window, "window.appState.dataset.version===1 && !window.appState.busy")
    assert window.controller.dataset.current.measurement.tolist() != before
    assert evaluate(window, "prepActiveNormalizations().some(item=>item.column==='measurement' && item.settings.method==='robust')")
    assert evaluate(window, "![...document.querySelectorAll('#prep-operation option')].find(option=>option.value==='De-normalize feature').disabled")

    evaluate(window, "(()=>{const control=document.querySelector('#prep-operation');control.value='De-normalize feature';control.dispatchEvent(new Event('change',{bubbles:true}));return true})()")
    wait_for(window, "document.querySelector('#prep-column')?.value==='measurement'")
    evaluate(window, "document.querySelector('[data-action=prep_manual_preview]').click();true")
    wait_for(window, "window.appState.preprocessing.preview?.operation.operation==='De-normalize feature' && !window.appState.busy")
    evaluate(window, "document.querySelector('[data-action=preprocess_apply]').click();true")
    wait_for(window, "window.appState.dataset.version===2 && !window.appState.busy")
    assert window.controller.dataset.current.measurement.tolist() == pytest.approx(before)


def test_numeric_filter_only_applies_the_current_preview(workspace_window):
    window = workspace_window
    evaluate(window, """studioUI.navigate('preprocessing');
        document.querySelector('[data-prep-section=filters]').click();
        const op=document.querySelector('#prep-operation');op.value='Filter numeric range';
        op.dispatchEvent(new Event('change',{bubbles:true}));true""")
    evaluate(window, """const setBound=value=>{const lower=document.querySelector('#prep-range-lower');
        lower.value=value;lower.dispatchEvent(new Event('input',{bubbles:true}));};
        setBound('2');document.querySelector('[data-action=prep_manual_preview]').click();true""")
    wait_for(window, "state.preprocessing.preview?.summary.removed_rows===1 && !state.busy")
    assert evaluate(window, "!!document.querySelector('.prep-review .prep-actions') && !document.querySelector('.prep-findings')")
    evaluate(window, "setBound('3');true")
    assert evaluate(window, "!document.querySelector('[data-action=preprocess_apply]')")
    evaluate(window, "document.querySelector('[data-action=prep_manual_preview]').click();true")
    wait_for(window, "state.preprocessing.preview?.summary.removed_rows===2 && !state.busy")
    evaluate(window, "document.querySelector('[data-action=preprocess_apply]').click();true")
    wait_for(window, "state.dataset.rows===2 && state.dataset.version===1 && !state.busy")
    assert window.controller.dataset.current.measurement.tolist() == [3,4]
    evaluate(window, "document.querySelector('[data-action=undo]').click();true")
    wait_for(window, "state.dataset.rows===4 && !state.busy")


def test_manual_preprocessing_fill_uses_the_selected_method(workspace_window):
    window = workspace_window
    frame = pd.DataFrame({'measurement': [2.0, None, 10.0, 4.0], 'group': ['A', 'B', 'A', 'B']})
    window.controller.dataset = DatasetVersions(frame)
    window.controller.target.setCurrentText('group')
    from mlstudio.analyzer import analyze
    window.controller.issues = analyze(frame)
    window.controller.refresh_data()
    window.bridge.publish()

    evaluate(window, "studioUI.navigate('preprocessing'); true")
    evaluate(window, "document.querySelector('[data-prep-section=filters]').click();true")
    wait_for(window, "!!document.querySelector('#prep-operation')")
    evaluate(window, "(()=>{const control=document.querySelector('#prep-operation');control.value='Fill missing';control.dispatchEvent(new Event('change',{bubbles:true}));return true})()")
    wait_for(window, "!!document.querySelector('#prep-manual-fill-method')")
    assert evaluate(window, "[...document.querySelectorAll('#prep-manual-fill-method option')].map(x=>x.value).join(',')==='median,mean,most_frequent,constant' && document.querySelector('#prep-manual-fill-constant-wrap').hidden")

    evaluate(window, "document.querySelector('#prep-manual-fill-method').value='mean';document.querySelector('[data-action=prep_manual_preview]').click();true")
    wait_for(window, "window.appState.preprocessing.preview?.summary.fill_method==='Mean' && !window.appState.busy")
    assert window.controller.dataset.current.measurement.isna().sum() == 1
    assert evaluate(window, "window.appState.preprocessing.preview.summary.after_missing===0 && window.appState.preprocessing.preview.after.data[0][0]===5.333333333333333")
    evaluate(window, "document.querySelector('[data-action=preprocess_apply]').click();true")
    wait_for(window, "window.appState.dataset.version===1 && window.appState.dataset.missing_cells===0 && !window.appState.busy")
    assert window.controller.dataset.current.measurement.iloc[1] == pytest.approx(16 / 3)


def test_wide_repeated_rows_show_a_summary_until_expanded(workspace_window):
    from mlstudio.analyzer import analyze

    window = workspace_window
    controller = window.controller
    frame = pd.DataFrame({f"weather_feature_{i:03}": [i, i + 1, i, i + 2] for i in range(108)})
    controller.dataset = DatasetVersions(frame)
    controller.issues = analyze(frame)
    controller.refresh_data()
    window.bridge.publish()
    evaluate(window, "studioUI.navigate('preprocessing');true")
    repeated = """[...document.querySelectorAll('[data-prep-issue]')]
        .find(card => card.querySelector('b').textContent === 'Repeated rows')"""
    wait_for(window, f"state.dataset.columns===108 && !!({repeated})")
    assert evaluate(window, """state.issues.length > 1000 &&
        document.querySelectorAll('.prep-issue-list .prep-finding').length===48""")
    evaluate(window, """document.querySelector('[data-prep-findings-page="1"]').click();true""")
    assert evaluate(window, f"!({repeated}) && document.querySelector('.prep-findings-pager').textContent.includes('Page 2 of')")
    evaluate(window, """document.querySelector('[data-prep-findings-page="-1"]').click();true""")
    assert evaluate(window, f"""(() => {{const card = {repeated};
        return card.getAttribute('aria-expanded') === 'false' &&
            card.querySelector('.tag').textContent === '1' &&
            !card.textContent.includes('weather_feature_') &&
            card.getBoundingClientRect().height < 110 &&
            !state.preprocessing.detail && !document.querySelector('.prep-review');
    }})()""")
    evaluate(window, f"({repeated}).click();true")
    wait_for(window, "state.preprocessing.detail?.title==='Repeated rows' && !state.busy")
    assert evaluate(window, f"""({repeated}).getAttribute('aria-expanded') === 'true' &&
        document.querySelector('#prep-issue-details .prep-evidence-table tbody').rows.length === 1 &&
        !document.querySelector('.prep-inspected-columns').closest('details').open""")
    evaluate(window, "document.querySelector('.prep-inspected-columns').closest('details').querySelector('summary').click();true")
    assert evaluate(window, "document.querySelectorAll('.prep-inspected-columns li').length===108")
    evaluate(window, "document.querySelector('[data-prep-bulk-preview=duplicates]').click();true")
    wait_for(window, "state.preprocessing.preview?.summary.removed_rows===1 && !state.busy")
    evaluate(window, "document.querySelector('[data-action=preprocess_cancel]').click();true")
    wait_for(window, "!!document.querySelector('#prep-issue-details .prep-evidence-table') && !state.preprocessing.preview")
    evaluate(window, "document.querySelector('[data-action=preprocess_close]').click();true")
    wait_for(window, f"!state.preprocessing.detail && ({repeated}).getAttribute('aria-expanded')==='false'")
    assert evaluate(window, "!document.querySelector('.prep-review') && state.dataset.rows===4")


def test_missing_finding_offers_fill_and_remove_actions(workspace_window, tmp_path):
    window = workspace_window
    frame = pd.DataFrame({"measurement": [1.0, 2.0, None, 4.0, 6.0, 200.0], "group": ["A", "B", "A", "B", "A", "B"]})
    source = tmp_path / "missing.csv"
    frame.to_csv(source, index=False)
    window.controller.source = str(source)
    window.controller.dataset = DatasetVersions(frame)
    window.controller.target.setCurrentText('group')
    from mlstudio.analyzer import analyze
    window.controller.issues = analyze(frame)
    window.controller.refresh_data()
    window.bridge.publish()

    evaluate(window, "studioUI.navigate('preprocessing'); true")
    evaluate(window, "[...document.querySelectorAll('.prep-finding')].find(x=>x.textContent.includes('Missing values'))?.click(); true")
    wait_for(window, "!!document.querySelector('.prep-review .prep-bulk-fix') && !window.appState.busy")
    assert evaluate(window, "document.querySelector('.prep-review').textContent.includes('Fix all missing values')")
    assert evaluate(window, "document.querySelector('.prep-review').textContent.includes('Apply to all missing values')")
    assert evaluate(window, "document.querySelector('.prep-review .prep-caution') === null && document.querySelector('.prep-review .prep-recommend') === null")

    assert evaluate(window, "document.querySelector('[data-prep-bulk-method]')?.value==='median' && [...document.querySelectorAll('[data-prep-bulk-method] option')].map(x=>x.value).join(',')==='median,mean,most_frequent'")
    evaluate(window, "document.querySelector('[data-prep-bulk-method]').value='mean';document.querySelector('[data-prep-bulk-preview=missing]').click();true")
    wait_for(window, "window.appState.preprocessing.preview?.bulk?.title==='Missing values' && !window.appState.busy")
    assert evaluate(window, "window.appState.preprocessing.preview.summary.after_missing === 0 && window.appState.preprocessing.preview.summary.fill_method.startsWith('Mean') && window.appState.preprocessing.preview.after.data[0][0] === 42.6 && window.appState.dataset.version === 0")
    evaluate(window, "document.querySelector('[data-action=preprocess_apply]').click(); true")
    wait_for(window, "window.appState.dataset.version === 1 && window.appState.dataset.missing_cells === 0 && !window.appState.issues.some(x=>x.title==='Missing values') && !window.appState.busy")
    assert window.controller.dataset.current.measurement.isna().sum() == 0
    assert window.controller.dataset.current.measurement.iloc[2] == pytest.approx(42.6)

    evaluate(window, "[...document.querySelectorAll('.prep-finding')].find(x=>x.textContent.includes('Outliers'))?.click(); true")
    wait_for(window, "!!document.querySelector('.prep-review .prep-bulk-fix') && document.querySelector('.prep-review').textContent.includes('Handle all flagged outliers') && !window.appState.busy")
    assert evaluate(window, "document.querySelector('.prep-review').textContent.includes('Apply caps to all outliers')")
    evaluate(window, "document.querySelector('[data-prep-bulk-preview=outliers][data-prep-bulk-operation=\"Remove outlier rows (IQR)\"]').click(); true")
    wait_for(window, "window.appState.preprocessing.preview?.summary.removed_rows === 1 && !window.appState.busy")
    assert evaluate(window, "window.appState.dataset.version === 1")


def test_fill_method_choices_follow_boolean_column_type(workspace_window):
    window = workspace_window
    frame = pd.DataFrame({'active': pd.Series([True, pd.NA, False, True], dtype='boolean'),
                          'outcome': ['A','B','A','B']})
    window.controller.dataset = DatasetVersions(frame)
    window.controller.refresh_data()
    window.controller.target.setCurrentText('outcome')
    window.bridge.publish()
    evaluate(window, "studioUI.navigate('preprocessing'); true")
    evaluate(window, "document.querySelector('[data-prep-section=filters]').click();true")
    wait_for(window, "!!document.querySelector('#prep-operation')")
    evaluate(window, """const operation=document.querySelector('#prep-operation');
        operation.value='Fill missing'; operation.dispatchEvent(new Event('change',{bubbles:true})); true""")
    wait_for(window, "!!document.querySelector('#prep-manual-fill-method')")
    assert evaluate(window, """[...document.querySelectorAll('#prep-manual-fill-method option')].map(x=>x.value).join(',') === 'most_frequent,constant'
        && [...document.querySelectorAll('#prep-manual-fill-constant option')].map(x=>x.value).sort().join(',') === 'false,true'""")


def test_workflow_preprocess_is_an_opt_in_recipe_like_orange(workspace_window):
    from mlstudio.workflow import Graph
    window=workspace_window
    frame=pd.DataFrame({'measurement':[1.0,2.0,None,4.0,5.0,6.0,7.0,8.0],'group':['A','B']*4})
    window.controller.dataset=DatasetVersions(frame)
    window.controller.target.setCurrentText('group')
    window.controller.refresh_data()
    graph=Graph({'1':{'type':'Dataset','position':[40,80],'params':{'source':'workspace'}},
        '2':{'type':'Prepare training','position':[220,80]}},[['1','2']])
    window.controller.canvas.restore(graph)
    window.bridge.publish()
    evaluate(window,"studioUI.navigate('workflow');true")
    wait_for(window,"window.appState.flow.outputs['2']?.status==='ready' && !window.appState.busy",timeout=20)
    evaluate(window,"flowSelect('2');true")
    wait_for(window,"!!document.querySelector('.wf-inspector .wf-preprocessor-list')")

    assert evaluate(window,"document.querySelector('.wf-inspector h2')?.textContent==='Preprocess'")
    assert evaluate(window,"document.querySelectorAll('[data-flow-preprocessor]').length===9 && [...document.querySelectorAll('[data-flow-preprocessor]')].every(x=>!x.checked)")
    assert evaluate(window,"window.appState.flow.outputs['2'].comparison.label==='No optional preprocessors selected' && window.appState.flow.outputs['2'].comparison.cells.some(x=>x.before===null&&x.after===null)")

    evaluate(window,"document.querySelector('[data-flow-preprocessor=imputation]').click();true")
    wait_for(window,"window.appState.flow.outputs['2']?.comparison.label.includes('missing-value imputation') && !window.appState.busy",timeout=20)
    assert evaluate(window,"window.appState.flow.outputs['2'].comparison.cells.some(x=>x.before===null&&x.after!==null)")
    assert int(window.controller.dataset.current.measurement.isna().sum())==1
    assert evaluate(window, "document.querySelector('.wf-inspector .wf-output')===null")
    evaluate(window, "document.querySelector('[data-flow-preprocessor=rare]').click();true")
    wait_for(window, "state.flow.outputs['2']?.preparation?.category_min_count===5 && !state.busy")
    evaluate(window, "document.querySelector('[data-inspector-tab=output]').click();true")
    assert evaluate(window, "!!document.querySelector('.wf-output .value-comparison') && !document.querySelector('.wf-settings')")


def test_empty_workspace_hides_dataset_card_but_keeps_import_action(workspace_window):
    window = workspace_window
    assert evaluate(window, "document.querySelector('#content > .page-title [data-action=remove_dataset]') !== null && document.querySelector('#content > .page-title [data-action=import]') === null")
    window.controller.dataset = None
    window.controller.source = None
    window.bridge.publish()
    wait_for(window, "window.appState.dataset === null && document.querySelector('.sidebar-dataset') === null")

    assert evaluate(window, "document.querySelector('.workspace-mode') !== null")
    assert evaluate(window, "document.querySelector('#content > .page-title [data-action=remove_dataset]') === null")
    assert evaluate(window, "document.querySelector('#content [data-action=import]') !== null")


def test_settings_is_a_compact_topbar_control_next_to_theme(workspace_window):
    window = workspace_window
    assert evaluate(window, "document.querySelector('#settings-shortcut')?.parentElement.classList.contains('topbar-actions')")
    assert evaluate(window, "document.querySelector('#settings-shortcut')?.previousElementSibling.id === 'theme-toggle'")
    assert evaluate(window, "document.querySelectorAll('[data-page=settings]').length === 1")
    evaluate(window, "document.querySelector('#settings-shortcut').click();true")
    wait_for(window, "studioUI.page === 'settings' && document.querySelector('#settings-shortcut').getAttribute('aria-current') === 'page'")
    evaluate(window, "document.querySelector('#theme-choice-contrast').click();true")
    wait_for(window, "state.preferences.theme === 'contrast' && document.querySelector('#theme-choice-contrast').checked")
    evaluate(window, "document.querySelector('#theme-toggle').click();true")
    wait_for(window, "state.preferences.theme === 'dark' && document.querySelector('#theme-choice-dark').checked")


def test_machine_learning_sidebar_hides_scrollbar_and_keeps_scroll_access(workspace_window):
    window = workspace_window
    assert evaluate(window, """(() => {
        const nav = document.querySelector('#navigation');
        nav.style.maxHeight = '80px';
        nav.scrollTop = nav.scrollHeight;
        return getComputedStyle(nav).scrollbarWidth === 'none' && nav.scrollTop > 0;
    })()""")
    evaluate(window, "document.querySelector('[data-workspace-mode=business]').click(); true")
    wait_for(window, "state.business.enabled && document.body.classList.contains('business-mode')")
    assert evaluate(window, "getComputedStyle(document.querySelector('#navigation')).scrollbarWidth !== 'none'")


def test_code_lab_editor_fits_multiline_and_wrapped_text(workspace_window):
    window = workspace_window
    window.resize(800, 640)
    evaluate(window, "studioUI.navigate('code_lab'); true")
    wait_for(window, "innerWidth <= 850 && !!document.querySelector('.python .code-editor')")
    evaluate(window, "document.querySelector('[data-code-action=add-note]').click(); true")
    wait_for(window, "!!document.querySelector('.markdown .code-editor')")

    for cell_kind in ("python", "markdown"):
        selector = f".{cell_kind} .code-editor"
        assert evaluate(window, f"""(() => {{
            const editor = document.querySelector('{selector}');
            const initialHeight = editor.offsetHeight;
            const fits = () => editor.scrollHeight <= editor.clientHeight + 1 &&
                editor.scrollWidth <= editor.clientWidth + 1;
            function edit(source) {{
                editor.value = source;
                editor.dispatchEvent(new Event('input', {{bubbles: true}}));
            }}

            edit('    example = 1\\n'.repeat(55));
            const fitsManyLines = editor.offsetHeight > initialHeight && fits();
            const longLine = 'long_source_value_'.repeat(130);
            edit(longLine);
            const fitsLongLine = editor.offsetHeight > initialHeight && fits() && editor.value === longLine;
            edit('');
            return fitsManyLines && fitsLongLine && editor.offsetHeight === initialHeight &&
                fits() && getComputedStyle(editor).overflow === 'hidden';
        }})()"""), f"{cell_kind} editor should expand, wrap, and shrink without an internal scrollbar"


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


@pytest.mark.parametrize("package,success", [("matplotlib", True), ("mlstudio-package-review-only", False)])
def test_code_lab_cell_install_displays_the_installer_result(workspace_window, monkeypatch, package, success):
    from mlstudio import desktop

    calls = []
    def installer(name):
        calls.append(name)
        return {"ok": success, "package": name, "output": "Installer finished"}

    monkeypatch.setattr(desktop, "install_python_package", installer)
    window = workspace_window
    evaluate(window, "studioUI.navigate('code_lab'); true")
    wait_for(window, "!!document.querySelector('[data-code-editor]')")
    evaluate(window, f"""const editor=document.querySelector('[data-code-editor]');
        editor.value='pip install {package}'; editor.dispatchEvent(new Event('input',{{bubbles:true}}));
        document.querySelector('[data-code-action=run]').click();true""")
    status = "installed" if success else "failed"
    wait_for(window, f"!window.appState.busy && window.appState.code_lab.installation?.status === '{status}'")
    assert calls == [package]
    assert evaluate(window, f"document.querySelector('.code-package-cell-result')?.textContent.includes('{package}')")


def test_code_lab_package_install_runs_in_background_and_reports_success(workspace_window, monkeypatch):
    from mlstudio import desktop

    window = workspace_window
    installed = []
    monkeypatch.setattr(desktop, "install_python_package", lambda package: installed.append(package) or {
        "ok": True, "package": package, "output": "Successfully installed demo-package-1.0"
    })
    evaluate(window, "studioUI.navigate('code_lab'); true")
    wait_for(window, "!!document.querySelector('[data-code-editor]')")
    assert evaluate(window, "document.querySelector('.code-package-manager, #code-package-name') === null")
    assert evaluate(window, "!document.querySelector('#content').innerText.includes('Add a Python package')")

    evaluate(window, "studioUI.command('code_install_package', {package: 'demo-package'}); true")
    wait_for(window, "!window.appState.busy && window.appState.code_lab.installation?.status === 'installed'", timeout=30)

    assert installed == ["demo-package"]


def test_code_lab_hides_the_removed_python_information_card(workspace_window):
    window = workspace_window
    evaluate(window, "studioUI.navigate('code_lab'); true")
    wait_for(window, "!!document.querySelector('[data-code-editor]')")

    assert evaluate(window, "document.querySelector('.code-safety-note') === null")
    assert evaluate(window, "!document.querySelector('#content').innerText.includes('Local Python notebook')")
    assert evaluate(window, "document.querySelector('[data-code-action=run]') !== null")


def open_notebook_tool(window, page, selector):
    evaluate(window, "document.querySelector('#tool-finder-open').click(); true")
    evaluate(window, f"document.querySelector('[data-tool-page={page}]').click(); true")
    wait_for(window, f"!!document.querySelector('{selector}')")


def test_code_lab_inserts_a_dataset_aware_preprocessing_command(workspace_window):
    window = workspace_window
    open_notebook_tool(window, "notebook_snippets", ".code-command-guide")

    assert evaluate(window, "document.querySelectorAll('.code-command-example').length >= 12")
    evaluate(window, "document.querySelector('.code-command-guide').open=true;[...document.querySelectorAll('.code-command-example')].find(button=>button.textContent.includes('Fill with median')).click();true")

    assert evaluate(window, "document.querySelector('[data-code-editor]').value === 'df = ml.fill_missing(df, \"measurement\", strategy=\"median\")'")
    assert evaluate(window, "window.appState.code_lab.cells[0].execution_count === null")


def test_every_ml_command_guide_button_inserts_without_running(workspace_window):
    window = workspace_window
    open_notebook_tool(window, "notebook_snippets", ".code-command-guide")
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
    open_notebook_tool(window, "notebook_snippets", ".code-command-guide")
    evaluate(window, "document.querySelector('.code-command-guide').open=true;[...document.querySelectorAll('.code-command-example')].find(button=>button.textContent.includes('Map Yes/No to 0/1')).click();true")

    assert evaluate(window, "document.querySelector('[data-code-editor]').value === 'df = ml.map_values(df, \"group\", {\"No\": 0, \"Yes\": 1})'")
    assert evaluate(window, "window.appState.code_lab.cells[0].execution_count === null")


def test_code_lab_creates_and_exports_a_complete_reviewable_project(workspace_window, monkeypatch, tmp_path):
    from PySide6.QtWidgets import QFileDialog

    window = workspace_window
    open_notebook_tool(window, "notebook_project", ".code-project-starter")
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
    wait_for(window, "!!state.dataset_visuals && !state.busy && !!document.querySelector('[data-dv-kind=missing]')")
    assert evaluate(window, "!document.querySelector('.dv-more-charts').open")
    evaluate(window, "document.querySelector('[data-dv-kind=missing]').click();true")
    wait_for(window, "window.appState.dataset_visuals?.kind === 'missing' && !!document.querySelector('.dv-evidence-strip')")

    assert evaluate(window, "document.querySelector('.dv-evidence-strip').textContent.includes('missing cells')")
    assert evaluate(window, "document.querySelector('.dv-outlier-rows') === null")
    assert evaluate(window, "window.appState.dataset.rows === 4 && document.querySelector('.dv-chart-tabs [data-dv-kind=missing].active') !== null")
    evaluate(window, "document.querySelector('[data-dv-kind=box]').click();true")
    wait_for(window, "state.dataset_visuals?.kind === 'box' && !state.busy")
    assert evaluate(window, "JSON.stringify(state.dataset_visuals.config.columns) === JSON.stringify(['measurement'])")
    evaluate(window, "document.querySelector('.dv-more-charts > summary').click();true")
    assert evaluate(window, "document.querySelector('[data-dv-kind=line]').getClientRects().length > 0")
    evaluate(window, "document.querySelector('[data-dv-kind=line]').click();true")
    wait_for(window, "state.dataset_visuals?.kind === 'line' && !state.busy")
    assert evaluate(window, "!document.querySelector('#dv-bins') && document.querySelector('.dv-more-charts').open")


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


def test_tool_finder_keyboard_navigation_and_workspace_scope(workspace_window):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    window = workspace_window
    window.resize(800, 640)
    window.view.setFocus()
    surface = window.view.focusProxy() or window.view
    query_focused = "document.activeElement?.id === 'tool-finder-query'"
    visible_pages = """[...document.querySelectorAll('#tool-finder-dialog [data-tool-page]')]
        .filter(item => item.getClientRects().length).map(item => item.dataset.toolPage)"""

    QTest.keyClick(surface, Qt.Key.Key_K, Qt.KeyboardModifier.ControlModifier)
    wait_for(window, query_focused)
    pages = json.loads(evaluate(window, f"JSON.stringify({visible_pages})"))
    assert 'workflow' in pages and 'business_pivot' not in pages
    assert 'model_diagnostics' in pages and 'association' in pages
    assert 'code_lab' in pages and 'toolkits' in pages and 'documentation' not in pages
    assert evaluate(window, """(() => {
        const bounds = document.querySelector('#tool-finder-dialog').getBoundingClientRect();
        return bounds.width > 0 && bounds.left >= 0 && bounds.right <= innerWidth + 1
            && bounds.top >= 0 && bounds.bottom <= innerHeight + 1;
    })()""")
    QTest.keyClick(surface, Qt.Key.Key_Escape)
    wait_for(window, "!document.querySelector('#tool-finder-dialog')?.getClientRects().length")

    evaluate(window, "document.querySelector('#tool-finder-open').click(); true")
    wait_for(window, query_focused)
    QTest.keyClicks(surface, "calibration")
    wait_for(window, f"({visible_pages}).includes('model_diagnostics')")
    QTest.keyClick(surface, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
    QTest.keyClicks(surface, "zzznosuchtool")
    wait_for(window, f"({visible_pages}).length === 0")
    QTest.keyClick(surface, Qt.Key.Key_Return)
    assert evaluate(window, query_focused)
    QTest.keyClick(surface, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
    QTest.keyClicks(surface, 'workflow')
    wait_for(window, f"({visible_pages})[0] === 'workflow'")
    QTest.keyClick(surface, Qt.Key.Key_Down)
    QTest.keyClick(surface, Qt.Key.Key_Up)
    QTest.keyClick(surface, Qt.Key.Key_Return)
    wait_for(window, "studioUI.page === 'workflow' && !document.querySelector('#tool-finder-dialog')?.getClientRects().length")

    evaluate(window, "document.querySelector('[data-workspace-mode=business]').click(); true")
    wait_for(window, "window.appState.business.enabled && !!document.querySelector('#tool-finder-open')")
    evaluate(window, "document.querySelector('#tool-finder-open').click(); true")
    wait_for(window, query_focused)
    QTest.keyClicks(surface, 'pivot')
    wait_for(window, f"document.querySelector('#tool-finder-query').value === 'pivot' && ({visible_pages}).includes('business_pivot')")
    assert not evaluate(window, f"({visible_pages}).includes('workflow')")
    evaluate(window, "document.querySelector('#tool-finder-dialog [data-tool-page=business_pivot]').click(); true")
    wait_for(window, "studioUI.page === 'business_pivot'")

def test_workflow_library_and_compatible_step_search(workspace_window):
    from mlstudio.workflow import Graph

    window = workspace_window
    window.controller.canvas.restore(Graph(
        {"1": {"type": "Dataset", "position": [40, 80], "params": {"source": "workspace"}}}, []
    ))
    window.bridge.publish()
    evaluate(window, "studioUI.navigate('workflow');true")
    assert evaluate(window, "!document.querySelector('.wf-heading .studio-file-menu').open && !!document.querySelector('.wf-heading [data-flow-action=run]')")
    evaluate(window, "document.querySelector('.wf-heading .studio-file-menu > summary').click();true")
    assert evaluate(window, "document.querySelector('[data-action=workflow_definition_load]').getClientRects().length > 0")
    evaluate(window, "document.querySelector('.wf-heading .studio-file-menu > summary').click();true")
    wait_for(window, "window.appState.flow.outputs['1']?.status==='ready' && !window.appState.busy")

    def search(field, query):
        evaluate(window, f"""(() => {{
            const input = document.getElementById('{field}');
            input.value = {json.dumps(query)};
            input.dispatchEvent(new Event('input', {{bubbles:true}}));
        }})();true""")

    search("wf-search", "fill null")
    assert evaluate(window, """document.querySelector('[data-flow-kind="Impute missing"]').offsetWidth > 0""")
    search("wf-search", "zzzz")
    assert evaluate(window, "document.querySelector('.wf-library-search-status').textContent.includes('No matching steps')")
    assert evaluate(window, "!!document.querySelector('.wf-library-search-status [data-page=toolkits]')")
    search("wf-search", "")
    evaluate(window, """(() => {
        const rect = document.querySelector('.wf-canvas').getBoundingClientRect();
        flowShowSuggestions('1', {clientX:rect.left+55, clientY:rect.top+55});
    })();true""")
    search("wf-suggest-search", "nearest neighbors")
    assert evaluate(window, "!!document.querySelector('[data-flow-suggest=KNN]')")
    search("wf-suggest-search", "zzzz")
    assert evaluate(window, "document.querySelector('.wf-suggest-list').textContent.includes('No compatible step')")
    assert len(window.controller.canvas.graph.nodes) == 1


def test_train_inputs_match_saved_feature_selection_and_fitted_model(workspace_window):
    window = workspace_window
    controller = window.controller
    frame = pd.DataFrame({
        "measurement": range(40),
        "identifier": range(100, 140),
        "group": ["A", "B"] * 20,
    })
    controller.dataset = DatasetVersions(frame)
    controller.refresh_data()
    controller.target.setCurrentText("group")
    window.bridge.publish()
    evaluate(window, "studioUI.navigate('models'); true")
    wait_for(window, "document.querySelector('.training-input-summary')?.textContent.includes('2 selected')")
    evaluate(window, "openPrepareSection('training');true")
    wait_for(window, """!!document.querySelector('[data-prep-exclude="identifier"]')""")
    evaluate(window, """document.querySelector('[data-prep-exclude="identifier"]').click();
        document.querySelector('.prep-training [data-page="models"]').click(); true""")
    wait_for(window, "studioUI.page === 'models' && document.querySelector('.training-input-summary')?.textContent.includes('1 selected · 1 excluded')")
    wait_for(window, "!state.busy && !document.querySelector('[data-action=simple_train]').disabled")
    assert evaluate(window, "document.querySelectorAll('.studio-module-bar').length === 1")
    evaluate(window, """document.querySelector('[data-action="simple_train"]').click(); true""")
    wait_for(window, "JSON.stringify(window.appState.model?.metadata.features) === JSON.stringify(['measurement'])")
    assert evaluate(window, "document.querySelector('[data-fitted-preparation]').textContent.includes('measurement')")


def test_selected_linear_regression_columns_and_saved_holdout_results(workspace_window, tmp_path, monkeypatch):
    import numpy as np
    from PySide6.QtWidgets import QFileDialog
    from sklearn.metrics import mean_squared_error, r2_score

    window = workspace_window
    x = np.arange(500, dtype=float)
    outcome = 0.7 * x + 5 * np.sin(x)
    frame = pd.DataFrame({'measurement': x, 'unused': outcome, 'amount': outcome})
    source = tmp_path / 'measurements.csv'
    frame.to_csv(source, index=False)
    original = source.read_bytes()
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *_: (str(source), ''))
    evaluate(window, "cmd('import');true")
    wait_for(window, "state.dataset?.rows===500 && !state.busy")
    saved_preparation = window.controller.preparation
    evaluate(window, """studioUI.navigate('models');
        function choose(id, value) {
            const field = document.getElementById(id);
            field.value = value;
            field.dispatchEvent(new Event('change',{bubbles:true}));
        }
        choose('minimal-task','regression');true""")
    wait_for(window, "minimalModel.task==='regression'")
    evaluate(window, "choose('minimal-target','amount');true")
    wait_for(window, "state.target==='amount'")
    evaluate(window, """choose('minimal-algorithm','Linear Regression');
        document.querySelector('[data-edit-model-inputs]').click();true""")
    wait_for(window, "document.querySelector('.model-input-picker').open")
    assert evaluate(window, """document.querySelector('.model-input-picker input[value=amount]').disabled &&
        document.activeElement.type === 'search'""")
    evaluate(window, """document.querySelector('[data-pick-none]').click();
        document.querySelector('.model-input-picker input[value=measurement]').click();
        document.querySelector('.model-input-picker [type=submit]').click();true""")
    wait_for(window, """!document.querySelector('.model-input-picker') &&
        document.querySelector('.training-input-summary').textContent.includes('1 selected · 1 excluded')""")
    evaluate(window, "document.querySelector('[data-action=simple_train]').click();true")
    wait_for(window, """studioUI.page === 'results' && document.querySelector('.run-predictions')?.tBodies[0].rows.length === 25""")
    assert evaluate(window, """document.querySelector('.run-metrics').textContent.includes('Adjusted R²') &&
        document.querySelector('.run-metrics').textContent.includes('MSE') &&
        document.querySelectorAll('.run-chart-point').length===125 &&
        document.querySelector('.run-charts').textContent.includes('All 125 test residuals') &&
        !document.querySelector('.run-classes')""")
    result = window.controller.result
    experiment_id = window.bridge.model_lab_completion['run_ids'][0]
    evidence = window.controller.store.holdout_predictions(experiment_id)
    assert result.metadata['features'] == ['measurement']
    assert len(evidence) == 125
    positions, actual, predictions = zip(*evidence)
    np.testing.assert_allclose(actual, outcome[np.asarray(positions) - 1])
    assert result.metrics['MSE'] == pytest.approx(mean_squared_error(actual, predictions))
    assert result.metrics['RMSE'] == pytest.approx(np.sqrt(result.metrics['MSE']))
    assert result.metrics['R2'] == pytest.approx(r2_score(actual, predictions))
    evaluate(window, """document.querySelector('[data-run-rows-page="1"]').click();true""")
    assert evaluate(window, "document.querySelector('.run-prediction-pages').textContent.includes('26–50 of 125')")
    window.resize(800, 620)
    wait_for(window, """getComputedStyle(document.querySelector('.run-charts'))
        .gridTemplateColumns.split(' ').length === 1""")
    window.controller.result = None
    window.bridge.publish()
    wait_for(window, "!state.model && !!document.querySelector('.run-predictions')")
    assert source.read_bytes() == original
    assert window.controller.preparation == saved_preparation


def test_results_keep_exact_integer_class_labels_in_current_and_legacy_runs(workspace_window):
    from mlstudio.training import train

    window = workspace_window
    low, high = 9007199254740992, 9007199254740993
    frame = pd.DataFrame({'measurement':range(40), 'target':[low, high]*20})
    result = train(frame, 'target', 'Baseline classifier')
    payload = {'metrics':result.metrics, 'metadata':result.metadata}
    store = window.controller.store
    legacy = store.add('Baseline classifier', payload)
    latest = store.add('Baseline classifier', payload, result.holdout_predictions)
    window.bridge.publish()
    evaluate(window, "studioUI.navigate('results');true")
    wait_for(window, "state.experiment_count === 2 && !!document.querySelector('#saved-result-run')")
    assert evaluate(window, """document.getElementById('saved-result-run').value === '' &&
        !document.querySelector('.run-metrics, .run-classes, .run-evidence')""")
    for experiment in (latest, legacy):
        evaluate(window, f"""(() => {{
          const picker = document.getElementById('saved-result-run');
          picker.value = '{experiment}';
          picker.dispatchEvent(new Event('change', {{bubbles:true}}));
        }})(); true""")
        wait_for(window, "!!document.querySelector('.run-predictions')")
        rows = json.loads(evaluate(window, """JSON.stringify(Array.from(
            document.querySelectorAll('.run-predictions tbody tr'),
            row => Array.from(row.cells, cell => cell.textContent)))"""))
        assert {row[1] for row in rows} == {str(low), str(high)}
        assert sum(row[3] == 'Incorrect' for row in rows) == 5
        assert all((row[1] == row[2]) == (row[3] == 'Correct') for row in rows)


def test_workflow_cross_validation_runs_from_canvas_and_stops_until_retried(workspace_window, monkeypatch, tmp_path):
    from threading import Event
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QFileDialog
    from mlstudio import flow_engine
    from mlstudio.jobs import checkpoint
    from mlstudio.workflow import Graph

    window = workspace_window
    controller = window.controller
    group_size = 6
    controller.dataset = DatasetVersions(pd.DataFrame({
        'measurement': range(120), 'label': ['A', 'B'] * 60,
        'entity': [f'group-{i // group_size}' for i in range(120)],
    }))
    controller.refresh_data()
    controller.target.setCurrentText('label')
    controller.canvas.restore(Graph({
        '1': {'type': 'Dataset', 'position': [40, 80], 'params': {'source': 'workspace'}},
    }, []))
    window.bridge.publish()
    evaluate(window, "studioUI.navigate('workflow'); true")
    wait_for(window, "!state.busy && state.flow.outputs['1']?.status==='ready'")
    evaluate(window, """const search=document.getElementById('wf-search'); search.value='cross validation';
        search.dispatchEvent(new Event('input',{bubbles:true})); true""")
    assert evaluate(window, """document.querySelector('[data-flow-kind="Cross-validation"]').offsetWidth > 0""")
    evaluate(window, """document.querySelector('#wf-auto').click();
        document.querySelector('[data-flow-kind="Cross-validation"]').click(); true""")
    wait_for(window, "flowGraph().nodes['2']?.type==='Cross-validation' && !state.flow.auto")
    evaluate(window, "flowConnect('1','2'); flowSelect('2'); true")
    wait_for(window, """!!document.querySelector('[data-flow-param=protocol]')""")
    for key, value in [('algorithm', 'Decision Tree'), ('compare_algorithm', 'KNN'),
                       ('protocol', 'group'), ('group', 'entity'), ('folds', '2'), ('repeats', '1')]:
        evaluate(window, f"""(() => {{
            const field=document.querySelector('[data-flow-param={key}]');
            field.value={json.dumps(value)}; field.dispatchEvent(new Event('change',{{bubbles:true}}));
        }})(); true""")
        expected = int(value) if key in ('folds', 'repeats') else value
        wait_for(window, f"flowGraph().nodes['2'].params.{key} === {json.dumps(expected)}")

    entered = Event()
    poll = Event()
    calls = []
    run = flow_engine._cross_validation

    def pause_first_run(*args):
        calls.append(True)
        if not entered.is_set():
            entered.set()
            for _ in range(1200):
                checkpoint()
                poll.wait(0.01)
            raise TimeoutError('The test did not cancel the running workflow.')
        return run(*args)

    monkeypatch.setattr(flow_engine, '_cross_validation', pause_first_run)
    evaluate(window, "document.querySelector('#wf-auto').click(); true")
    wait_for(window, "state.busy && !!document.querySelector('[data-action=cancel_job]')")
    assert entered.wait(3)
    evaluate(window, "document.querySelector('[data-action=cancel_job]').click(); true")
    wait_for(window, "!state.busy && state.flow.cancelled && !!document.querySelector('.wf-page [role=status]')")
    evaluate(window, "cmd('flow_run'); true")
    QTest.qWait(500)
    assert len(calls) == 1
    assert evaluate(window, "!state.busy && state.flow.cancelled")
    evaluate(window, "document.querySelector('[data-flow-action=run]').click(); true")
    wait_for(window, "!state.busy && state.flow.outputs['2']?.status==='ready'", timeout=30)
    evaluate(window, "document.querySelector('[data-inspector-tab=output]').click(); true")
    assert evaluate(window, """document.querySelector('.wf-output').textContent.includes('reserved unscored rows: 24')
        && document.querySelector('.wf-output table').textContent.includes('Majority-class baseline')""")

    destination = tmp_path / 'fold-scores.csv'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *args: (str(destination), 'CSV (*.csv)'))
    evaluate(window, """document.querySelector('[data-flow-export="2"]').click(); true""")
    assert set(pd.read_csv(destination)['Method']) == {'Decision Tree', 'KNN', 'Majority-class baseline'}


def test_workflow_split_prediction_and_external_scores_use_named_ports(workspace_window, monkeypatch, tmp_path):
    from PySide6.QtWidgets import QFileDialog
    from mlstudio.workflow import Graph

    window = workspace_window
    controller = window.controller
    base = pd.DataFrame({'measurement': range(120), 'label': ['low'] * 60 + ['high'] * 60})
    scoring = tmp_path / 'to-score.csv'
    pd.DataFrame({'measurement': [200, -2], 'record_id': ['new-1', 'new-2']}).to_csv(scoring, index=False)
    original_scoring = scoring.read_bytes()
    controller.dataset = DatasetVersions(base)
    controller.refresh_data()
    controller.target.setCurrentText('label')
    controller.algorithm.setCurrentText('Decision Tree')
    types = ['Dataset', 'Split data', 'Fit model', 'External evaluation', 'Dataset', 'Prediction']
    nodes = {str(i): {'type': kind, 'position': [60 + 150 * ((i - 1) % 3), 90 + 160 * ((i - 1) // 3)]}
             for i, kind in enumerate(types, 1)}
    nodes['1']['params'] = {'source': 'workspace'}
    nodes['5']['params'] = {'source': 'file', 'path': str(scoring)}
    controller.canvas.restore(Graph(nodes, []))
    window.bridge.publish()
    evaluate(window, "studioUI.navigate('workflow'); true")
    wait_for(window, "!state.busy && state.flow.outputs['1']?.status==='ready'")
    assert evaluate(window, """document.querySelector('[data-flow-out="2"][data-flow-port=train]').textContent.trim()==='Tr'
        && document.querySelector('[data-flow-out="2"][data-flow-port=test]').textContent.trim()==='Te'
        && document.querySelector('[data-flow-in="4"][data-flow-port=model]').getAttribute('aria-label').includes('Model')""")
    evaluate(window, "document.querySelector('#wf-auto').click(); true")
    wait_for(window, "!state.flow.auto")
    links = [('1', '2', 'output', 'input'), ('2', '3', 'train', 'input'),
             ('2', '4', 'test', 'data'), ('3', '4', 'output', 'model'),
             ('3', '6', 'output', 'model'), ('5', '6', 'output', 'data')]
    for count, link in enumerate(links, 1):
        evaluate(window, f"flowConnect(...{json.dumps(link)}); true")
        wait_for(window, f"flowGraph().edges.length==={count}")
    evaluate(window, "document.querySelector('[data-flow-action=run]').click(); true")
    wait_for(window, "!state.busy && state.flow.outputs['4']?.status==='ready' && state.flow.outputs['6']?.status==='ready'")
    assert evaluate(window, """state.flow.outputs['2'].counts.test===30 &&
        state.flow.outputs['3'].training_rows===90 &&
        state.flow.outputs['4'].metrics['Test records']===30 &&
        !!document.querySelector('[data-flow-edge="2:4:test:data"]')""")
    evaluate(window, "flowSelect('4'); true")
    assert evaluate(window, "document.querySelector('.wf-output').textContent.includes('Confusion matrix')")
    destination = tmp_path / 'workflow-predictions.csv'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *args: (str(destination), 'CSV (*.csv)'))
    evaluate(window, """flowSelect('6'); document.querySelector('[data-flow-export="6"]').click(); true""")
    exported = pd.read_csv(destination)
    assert exported['prediction'].tolist() == ['high', 'low']
    assert exported['record_id'].tolist() == ['new-1', 'new-2']
    assert scoring.read_bytes() == original_scoring
    project = tmp_path / 'named-workflow.mlstudio.json'
    controller.save_project(str(project))
    scoring.rename(tmp_path / 'original-to-score.csv')
    controller.canvas.restore(Graph())
    window.bridge.publish()
    wait_for(window, "flowGraph().edges.length===0")
    controller.load_project(str(project))
    wait_for(window, "!state.busy && state.flow.stale && flowGraph().edges.length===6")
    evaluate(window, "document.querySelector('[data-flow-action=run]').click(); true")
    wait_for(window, "!state.busy && !!state.flow.outputs['6']")
    assert evaluate(window, """state.flow.outputs['6'].rows===2
        && !!document.querySelector('[data-flow-edge="2:4:test:data"]')""")


def test_column_encodings_are_configurable_in_training_and_workflow(workspace_window):
    from mlstudio.workflow import Graph

    window = workspace_window
    controller = window.controller
    controller.dataset = DatasetVersions(pd.DataFrame({
        'length': range(60), 'description': ['red fruit', 'green plant'] * 30,
        'region': ['north', 'south', 'west'] * 20, 'label': ['A', 'B'] * 30,
    }))
    controller.refresh_data()
    controller.target.setCurrentText('label')
    window.bridge.publish()
    evaluate(window, """studioUI.navigate('preprocessing');
        document.querySelector('[data-prep-section=training]').click(); true""")
    wait_for(window, """!!document.querySelector('[data-plan-encoding="description"]')""")
    evaluate(window, """(() => {
        document.querySelector('#prep-group-categories').open=true;
        document.querySelector('.prep-encoding-options').open=true;
        for(const [column,mode] of [['description','tfidf'],['region','ordinal']]){
            const field=document.querySelector(`[data-plan-encoding="${column}"]`);
            field.value=mode;
            field.dispatchEvent(new Event('change',{bubbles:true}));
        }
        document.querySelector('[data-action=prep_save_training]').click();
    })(); true""")
    wait_for(window, "state.preprocessing.preparation.categorical_encodings.description==='tfidf' && !state.busy")
    assert evaluate(window, """state.preprocessing.preparation.categorical_encodings.region==='ordinal'
        && document.querySelector('[data-plan-encoding=label]')===null""")
    evaluate(window, """studioUI.navigate('models');
        document.querySelector('[data-action=simple_train]').click(); true""")
    wait_for(window, "state.model?.metadata?.fitted_preparation?.text_features?.[0]?.terms===4 && !state.busy")
    assert evaluate(window, "document.querySelector('[data-fitted-preparation]').textContent.includes('Training text vocabulary')")

    graph = Graph({
        '1': {'type': 'Dataset', 'position': [40, 80], 'params': {'source': 'workspace'}},
        '2': {'type': 'Prepare training', 'position': [190, 80]},
        '3': {'type': 'Fit model', 'position': [340, 80]},
    }, [['1', '2'], ['2', '3']])
    controller.canvas.restore(graph)
    window.bridge.publish()
    evaluate(window, "studioUI.navigate('workflow'); true")
    wait_for(window, "state.flow.outputs['3']?.status==='ready' && !state.busy")
    evaluate(window, """flowSelect('2'); (() => {
        const field=document.querySelector('[data-flow-encoding=description]');
        field.value='tfidf'; field.dispatchEvent(new Event('change',{bubbles:true}));
    })(); true""")
    wait_for(window, "state.flow.outputs['3']?.fitted_preparation?.text_features?.[0]?.terms===4 && !state.busy")
    assert controller.dataset.index == 0


def test_validation_design_stays_in_model_lab_across_navigation(workspace_window):
    window = workspace_window
    evaluate(window, "document.querySelector('#navigation [data-page=models]').click(); true")
    wait_for(window, "studioUI.page === 'models' && !!document.querySelector('.model-lab-block-heading [data-page=safety]')")

    evaluate(window, "document.querySelector('.model-lab-block-heading [data-page=safety]').click(); true")
    wait_for(window, "studioUI.page === 'safety' && !state.busy")
    assert evaluate(window, """(() => {
        const nav = document.querySelector('#navigation .nav-item.active');
        const bar = [...document.querySelectorAll('.studio-module-bar [data-page]')];
        return nav?.dataset.page === 'models'
            && document.querySelector('#breadcrumb-current')?.textContent === 'Model Lab'
            && JSON.stringify(bar.map(b => b.dataset.page)) === JSON.stringify(['models', 'safety', 'association', 'predictions'])
            && bar.find(b => b.dataset.page === 'safety')?.getAttribute('aria-current') === 'page';
    })()""")

    evaluate(window, "document.querySelector('#navigation [data-page=data]').click(); true")
    wait_for(window, "studioUI.page === 'data'")
    evaluate(window, "document.querySelector('#navigation [data-page=results]').click(); true")
    wait_for(window, "studioUI.page === 'results'")
    assert evaluate(window, """(() => {
        const bar = [...document.querySelectorAll('.studio-module-bar [data-page]')].map(b => b.dataset.page);
        return document.querySelector('#navigation .nav-item.active')?.dataset.page === 'results'
            && JSON.stringify(bar) === JSON.stringify(['results', 'history', 'reliability', 'model_diagnostics', 'reports']);
    })()""")

    evaluate(window, "document.querySelector('#navigation [data-page=models]').click(); true")
    wait_for(window, "studioUI.page === 'models'")
    assert evaluate(window, "!!document.querySelector('.studio-module-bar [data-page=safety]') && !!document.querySelector('.model-lab-block-heading [data-page=safety]')")


def test_custom_holdout_metrics_pdf_export_and_saved_model_rerun(workspace_window, tmp_path, monkeypatch):
    from PySide6.QtPdf import QPdfDocument
    from PySide6.QtWidgets import QFileDialog
    from sklearn.datasets import load_iris

    window = workspace_window
    controller = window.controller
    iris = load_iris(as_frame=True).frame
    controller.dataset = DatasetVersions(iris)
    controller.refresh_data()
    controller.target.setCurrentText("target")
    window.bridge.publish()
    wait_for(window, "state.dataset?.rows === 150 && state.target === 'target'")

    evaluate(window, """studioUI.navigate('models');
        document.querySelector('#minimal-algorithm').value='KNN';
        document.querySelector('#minimal-algorithm').dispatchEvent(new Event('change',{bubbles:true}));
        document.querySelector('[data-action=simple_train]').click(); true""")
    wait_for(window, "!state.busy && !!state.model && studioUI.page === 'results'", timeout=30)
    assert evaluate(window, "state.saved_models?.length === 1 && state.saved_models[0].active === true")

    # Customize holdout metrics via the metric picker
    evaluate(window, """(() => {
        document.querySelector('.run-metric-picker > summary').click();
        for (const cb of document.querySelectorAll('[data-holdout-metric]')) {
            cb.checked = ['Accuracy', 'Macro F1'].includes(cb.dataset.holdoutMetric);
        }
        document.querySelector('[data-holdout-metric]').dispatchEvent(new Event('change', {bubbles:true}));
    })(); true""")
    wait_for(window, "document.querySelectorAll('.run-metrics tbody tr').length === 2")
    assert evaluate(window, """(() => {
        const names = [...document.querySelectorAll('.run-metrics tbody th')].map(el => el.textContent.trim());
        return JSON.stringify(names) === JSON.stringify(['Accuracy', 'Macro F1'])
            && JSON.stringify(state.preferences.holdout_metrics.classification) === JSON.stringify(['Accuracy', 'Macro F1']);
    })()""")

    # Export tabular PDF reflecting selected metrics
    pdf_path = tmp_path / "knn-result.pdf"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(pdf_path), ""))
    evaluate(window, "document.querySelector('[data-action=result_pdf_export]').click(); true")
    wait_for(window, "document.querySelector('#toast')?.textContent.includes('PDF exported')")
    assert pdf_path.is_file() and pdf_path.stat().st_size > 1000
    pdf_doc = QPdfDocument()
    pdf_doc.load(str(pdf_path))
    assert pdf_doc.pageCount() >= 1
    pdf_doc.close()

    # Reset holdout metric selection back to all
    evaluate(window, "document.querySelector('[data-holdout-preset=all]').click(); true")
    wait_for(window, "document.querySelectorAll('.run-metrics tbody tr').length > 2")

    # Simulate next session: clear active session model, load from saved models library, and predict
    controller.result = None
    controller.active_saved_model_id = None
    window.bridge.publish()
    wait_for(window, "state.model === null")

    evaluate(window, "studioUI.navigate('predictions'); true")
    wait_for(window, "!!document.querySelector('.saved-models-panel [data-load-saved-model]')")
    evaluate(window, "document.querySelector('.saved-models-panel [data-load-saved-model]').click(); true")
    wait_for(window, "!state.busy && !!state.model && state.saved_models[0].active === true")

    evaluate(window, """(() => {
        const values = ['5.1', '3.5', '1.4', '0.2'];
        document.querySelectorAll('[data-single-feature]').forEach((input, idx) => { input.value = values[idx]; });
        doAction('student_prediction_single');
    })(); true""")
    wait_for(window, "!!window.appState.predictions?.single?.table?.data?.length")


def test_saved_result_history_persists_in_evaluation_results_and_history_tab(workspace_window, tmp_path, monkeypatch):
    from PySide6.QtPdf import QPdfDocument
    from PySide6.QtWidgets import QFileDialog
    from sklearn.datasets import load_iris

    window = workspace_window
    controller = window.controller
    iris = load_iris(as_frame=True).frame
    controller.dataset = DatasetVersions(iris)
    controller.refresh_data()
    controller.target.setCurrentText("target")
    window.bridge.publish()
    wait_for(window, "state.dataset?.rows === 150 && state.target === 'target'")

    evaluate(window, """studioUI.navigate('models');
        document.querySelector('#minimal-algorithm').value='KNN';
        document.querySelector('#minimal-algorithm').dispatchEvent(new Event('change',{bubbles:true}));
        document.querySelector('[data-action=simple_train]').click(); true""")
    wait_for(window, "!state.busy && !!state.model && studioUI.page === 'results'", timeout=30)
    run_id = int(evaluate(window, "state.experiments[0].id"))

    # Simulate next session without active in-memory session model
    controller.result = None
    controller.active_saved_model_id = None
    window.bridge.publish()
    wait_for(window, "state.model === null")
    evaluate(window, """runResults.selection = ''; runResults.evidence = null;
        studioUI.navigate('home');
        document.querySelector('#navigation [data-page=results]').click(); true""")
    wait_for(window, "studioUI.page === 'results' && !!document.querySelector('.saved-history-panel [data-open-result-run]')")

    assert evaluate(window, """(() => {
        const picker = document.getElementById('saved-result-run');
        const overviewText = document.querySelector('.run-overview')?.textContent || '';
        return picker?.value === ''
            && !document.querySelector('.run-metrics, .run-classes, .run-evidence')
            && !overviewText.includes('No result in this session')
            && overviewText.includes('Saved result history')
            && !!document.querySelector('.saved-history-panel [data-export-run-pdf]')
            && !!document.querySelector('.saved-history-panel [data-load-saved-model]');
    })()""")

    # Direct PDF export from Saved Result History without opening run first
    history_pdf = tmp_path / "history-run.pdf"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(history_pdf), ""))
    evaluate(window, f"document.querySelector('.saved-history-panel [data-export-run-pdf=\"{run_id}\"]').click(); true")
    wait_for(window, "document.querySelector('#toast')?.textContent.includes('PDF exported')")
    assert history_pdf.is_file() and history_pdf.stat().st_size > 1000
    pdf_doc = QPdfDocument()
    pdf_doc.load(str(history_pdf))
    assert pdf_doc.pageCount() >= 1
    pdf_doc.close()

    # Open dedicated Result history tab inside Evaluation bar
    evaluate(window, "document.querySelector('.studio-module-bar [data-page=history]').click(); true")
    wait_for(window, "studioUI.page === 'history' && !!document.querySelector('.saved-history-panel [data-open-result-run]')")
    assert evaluate(window, """(() => {
        const nav = document.querySelector('#navigation .nav-item.active');
        const chipText = document.querySelector('.history-metric-list')?.textContent || '';
        const headTh = document.querySelector('.saved-history-table thead th');
        const bodyTh = document.querySelector('.saved-history-table tbody th');
        return nav?.dataset.page === 'results'
            && document.querySelector('.studio-module-bar [data-page=history]')?.getAttribute('aria-current') === 'page'
            && !!document.querySelector('[data-experiment]')
            && chipText.includes('%')
            && getComputedStyle(headTh).position === 'sticky'
            && getComputedStyle(bodyTh).position === 'static';
    })()""")

    # View saved run directly from Result history
    evaluate(window, f"document.querySelector('[data-open-result-run=\"{run_id}\"]').click(); true")
    wait_for(window, "studioUI.page === 'results' && !!document.querySelector('.run-metrics') && !!document.querySelector('.run-predictions')")
    assert evaluate(window, "!!document.querySelector('.saved-history-drawer')")


def test_fix_all_clears_multiple_quality_findings_in_one_undoable_step(workspace_window, tmp_path):
    import numpy as np
    from mlstudio.analyzer import analyze

    window = workspace_window
    rng = np.random.default_rng(7)
    n = 150
    dirty = pd.DataFrame({
        "sepal_length": rng.normal(5.8, 0.7, n),
        "sepal_width": rng.normal(3.0, 0.4, n),
        "petal_length": np.exp(rng.normal(0.0, 1.35, n)),
        "petal_width": rng.uniform(0.1, 2.5, n),
        "note": [" ok " if i % 2 else "fine" for i in range(n)],
        "species": ["Iris-setosa", "Iris-versicolor", "Iris-virginica"] * 50,
    })
    dirty.loc[0, "sepal_length"] = np.nan
    dirty.loc[1, "sepal_width"] = np.nan
    dirty.loc[2, "petal_width"] = np.nan
    dirty.loc[5, "sepal_width"] = 45.0
    dirty.loc[6, "sepal_length"] = 50.0
    dirty = pd.concat([dirty, dirty.iloc[[10, 11, 12]]], ignore_index=True)

    source = tmp_path / "dirty_iris.csv"
    dirty.to_csv(source, index=False)
    controller = window.controller
    controller.source = str(source)
    controller.dataset = DatasetVersions(dirty)
    controller.target.setCurrentText("species")
    controller.issues = analyze(dirty)
    controller.refresh_data()
    window.bridge.publish()

    evaluate(window, "studioUI.navigate('preprocessing'); true")
    wait_for(window, "!!document.querySelector('[data-prep-fix-all]:not(:disabled)') && state.issues.length >= 6")
    titles_before = set(json.loads(evaluate(window, "JSON.stringify(state.issues.map(item => item.title))")))
    assert {"Repeated rows", "Missing values", "Potential outliers", "Skewed numeric distribution", "Surrounding whitespace"} <= titles_before

    evaluate(window, "document.querySelector('[data-prep-fix-all]').click(); true")
    wait_for(window, "!state.busy && state.dataset.version === 1 && state.issues.length === 0", timeout=30)

    assert evaluate(window, """(() => {
        const heading = document.querySelector('.prep-findings .panel-head')?.textContent || '';
        return heading.includes('0 open findings')
            && document.querySelectorAll('.prep-finding-complete').length >= 3
            && state.dataset.can_undo === true
            && state.dataset.rows === 150;
    })()""")
    assert set(controller.dataset.current["species"].unique()) == {"Iris-setosa", "Iris-versicolor", "Iris-virginica"}

    # Single Undo restores the dataset and all original findings cleanly
    evaluate(window, "document.querySelector('.preprocessing-page [data-action=undo]').click(); true")
    wait_for(window, "!state.busy && state.dataset.version === 0 && state.issues.length >= 6", timeout=30)
    assert controller.dataset.current.shape[0] == 153


def test_workflow_node_hover_remove_cross_deletes_node_and_supports_undo(workspace_window):
    from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtTest import QTest
    from mlstudio.workflow import Graph

    window = workspace_window
    graph = Graph(
        {
            "1": {"type": "Dataset", "position": [120, 120], "params": {"source": "workspace"}},
            "2": {"type": "Prepare training", "position": [320, 120]},
        },
        [["1", "2"]],
    )
    window.controller.canvas.restore(graph)
    window.bridge.publish()
    evaluate(window, "studioUI.navigate('workflow'); true")
    wait_for(window, "document.querySelectorAll('[data-flow-node]').length === 2 && !state.busy")

    assert evaluate(window, "getComputedStyle(document.querySelector('[data-flow-remove=\"2\"]')).opacity") == "0"
    surface = window.view.focusProxy() or window.view
    rect = json.loads(evaluate(window, "JSON.stringify(document.querySelector('[data-flow-node=\"2\"]').getBoundingClientRect())"))
    center = QPoint(int(rect["left"] + rect["width"] / 2), int(rect["top"] + rect["height"] / 2))
    QApplication.sendEvent(
        surface,
        QMouseEvent(
            QEvent.Type.MouseMove,
            QPointF(center),
            QPointF(surface.mapToGlobal(center)),
            Qt.MouseButton.NoButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        ),
    )
    wait_for(window, "Number(getComputedStyle(document.querySelector('[data-flow-remove=\"2\"]')).opacity) > 0.9")

    btn_rect = json.loads(evaluate(window, "JSON.stringify(document.querySelector('[data-flow-remove=\"2\"]').getBoundingClientRect())"))
    btn_center = QPoint(int(btn_rect["left"] + btn_rect["width"] / 2), int(btn_rect["top"] + btn_rect["height"] / 2))
    QTest.mouseClick(surface, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, btn_center)
    wait_for(window, "document.querySelectorAll('[data-flow-node]').length === 1 && !document.querySelector('[data-flow-edge]')")
    assert evaluate(window, "!document.querySelector('.wf-inspector')")

    evaluate(window, "document.querySelector('[data-flow-action=undo]').click(); true")
    wait_for(window, "document.querySelectorAll('[data-flow-node]').length === 2 && document.querySelectorAll('[data-flow-edge]').length === 1")


def test_smart_clean_shows_before_and_after_after_applying_and_supports_undo(workspace_window, tmp_path):
    from mlstudio.analyzer import analyze

    window = workspace_window
    dirty = pd.DataFrame({
        "name": [" rahim ", "KARIM", "ayesha", "RAHIM", None],
        "city": ["dhaka", "Dhaka", "sylhet", "DHAKA", "  dhaka "],
        "age": [25, "30 yrs", "abc", "25", None],
        "score": ["80", "90", "N/A", "80", "100"],
    })
    source = tmp_path / "dirty_mixed.csv"
    dirty.to_csv(source, index=False)
    controller = window.controller
    controller.source = str(source)
    controller.dataset = DatasetVersions(dirty)
    controller.issues = analyze(dirty)
    controller.refresh_data()
    window.bridge.publish()

    evaluate(window, "studioUI.navigate('preprocessing'); true")
    wait_for(window, "!!document.querySelector('[data-prep-section=clean]')")
    evaluate(window, "document.querySelector('[data-prep-section=clean]').click(); true")
    wait_for(window, "!!document.querySelector('.prep-smart-panel') && !!document.querySelector('[data-prep-smart-apply]')")

    assert evaluate(window, """(() => {
        const panel = document.querySelector('.prep-smart-panel');
        return panel.textContent.includes('age') && panel.textContent.includes('name');
    })()""")

    evaluate(window, "document.querySelector('[data-prep-smart-preview]').click(); true")
    wait_for(window, "state.preprocessing.preview?.bulk?.kind === 'smart_clean' && !state.busy")
    assert evaluate(window, "state.dataset.version === 0 && document.querySelectorAll('.prep-side-by-side table').length === 2")

    evaluate(window, "document.querySelector('[data-prep-smart-apply]').click(); true")
    wait_for(window, "state.dataset.version === 1 && !!state.preprocessing.last_result && !state.busy", timeout=30)

    assert evaluate(window, """(() => {
        const review = document.querySelector('.prep-review');
        return !!review
            && review.textContent.includes('Version 0 → Version 1')
            && review.textContent.includes('Before preprocessing (Original)')
            && review.textContent.includes('After preprocessing (Cleaned)')
            && review.querySelectorAll('.prep-cell-changed').length >= 6
            && review.querySelectorAll('.prep-row-removed').length === 1
            && document.documentElement.scrollWidth <= window.innerWidth + 1;
    })()""")

    assert controller.dataset.current.shape[0] == 4
    assert controller.dataset.current["name"].tolist() == ["Rahim", "Karim", "Ayesha", "Ayesha"]
    assert int(controller.dataset.current.isna().sum().sum()) == 0

    evaluate(window, "document.querySelector('.prep-review [data-action=undo]').click(); true")
    wait_for(window, "state.dataset.version === 0 && !state.preprocessing.last_result && !state.busy")
    assert controller.dataset.current.shape[0] == 5
