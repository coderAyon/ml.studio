"""Offline embedded web presentation over the existing desktop application engine."""
import base64
import copy
import io
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path

import pandas as pd
from PySide6.QtCore import QObject, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QMainWindow, QMessageBox, QFileDialog, QApplication
from PySide6.QtWebChannel import QWebChannel
from PySide6.QtWebEngineCore import QWebEnginePage, QWebEngineProfile, QWebEngineUrlRequestInterceptor, QWebEngineScript
from PySide6.QtWebEngineWidgets import QWebEngineView

from . import __version__
from .branding import app_icon
from .analyzer import analyze, profile
from .app import MainWindow, THEME
from .data import Transformation
from .workflow import Graph, PORTS
from .guidance import visual_summary, preprocessing_plan, explain_comparison
from .training import REGRESSION, TRAINING_LIMITS
from .research_controller import ResearchCoordinator
from .jobs import JobCancelled
from .code_lab import (MAX_CELL_CHARS, MAX_CELL_OUTPUT_BYTES, MAX_NOTEBOOK_OUTPUT_BYTES,
                       NotebookKernel, bounded_outputs, decode_ipynb, new_cell,
                       install_python_package, output_bytes, validate_cells,
                       package_install_from_cell, validate_package_name, write_ipynb)
from .code_project import (create_project_workspace, export_project_bundle,
                           open_local_project_notebook, open_project_bundle,
                           project_artifacts, save_local_project_notebook)

ASSETS = Path(__file__).parent / "web"


def _class_labels_for_web(actual, predicted):
    # Keep integer class IDs exact across the JSON to JavaScript boundary.
    return tuple(str(label) if label is not None else None for label in (actual, predicted))


def _evaluation_for_web(result):
    metadata = result.get('metadata') or {}
    evidence = metadata.get('diagnostics') or {}
    if evidence.get('task') != 'classification':
        return result
    records = []
    for row in evidence.get('records', ()):
        actual, predicted = _class_labels_for_web(row['actual'], row['predicted'])
        records.append({**row, 'actual': actual, 'predicted': predicted})
    return {**result, 'metadata': {**metadata, 'diagnostics': {**evidence, 'records': records}}}


def allowed_url(url: QUrl) -> bool:
    """Only packaged assets and inline resources may be loaded by the renderer."""
    if url.scheme() in {"qrc", "data", "blob", "about"}:
        return True
    if url.scheme() == "file":
        try:
            return Path(url.toLocalFile()).resolve().is_relative_to(ASSETS.resolve())
        except (ValueError, OSError):
            return False
    return False


class OfflineRequests(QWebEngineUrlRequestInterceptor):
    def interceptRequest(self, info):
        if not allowed_url(info.requestUrl()):
            info.block(True)


class OfflinePage(QWebEnginePage):
    def acceptNavigationRequest(self, url, navigation_type, is_main_frame):
        return allowed_url(url)

    def javaScriptConsoleMessage(self, level, message, line, source):
        logging.info("Web UI %s:%s %s", source, line, message)


class StudioBridge(QObject):
    """Explicit command allowlist; the page cannot run Python or read arbitrary files."""
    stateChanged = Signal(str)
    notice = Signal(str)

    def __init__(self, controller: MainWindow, parent=None):
        super().__init__(parent)
        self.controller = controller
        self.chart = ""
        self._chart_key = None
        self.preview = None
        self.table_options = {}
        self._table_key = self._table_pending = None
        self._table_cancelled_key = None
        self._table_value = None
        self.clustering_result = None
        self.clustering_key = None
        self._cache_key = None
        self._cache = None
        self._visual_summary_cache = None
        self._distribution_cache = None
        self.last_status = "Your workspace is ready."
        self.events = []
        self.comparison_start = None
        self.model_lab_completion = {"revision": 0, "run_ids": []}
        self._guidance_key = None
        self._guidance = None
        self.visual_choices = {}
        self.lab_result = self.lab_figure = self.lab_key = None
        self.row_detail = None
        self.visual_review = None
        self.visual_batch = []
        self.visual_results = []
        self.visual_figures = {}
        self.visual_request_key = None
        self.preprocess_key = None
        self.loaded_recipe = None
        self.recipe_preview = None
        self.preprocess_detail = self.preprocess_preview = None
        self.preprocess_result = None
        self.preprocess_result_key = None
        self.preprocess_completed = []
        self.training_preview = None
        self.training_comparison = None
        self.preparation_context = None
        self.dataset_visual_result = self.dataset_visual_figure = self.dataset_visual_key = None
        self.code_cells = [new_cell()]
        self.code_kernel = NotebookKernel()
        self.code_default_directory = self.code_kernel.working_directory
        self.code_installation = None
        self.code_project = None
        self.code_imported_file = None
        self.code_projects_root = controller.directory / "code-lab-projects"
        controller.error_handler = lambda message:self.announce(message,"error")
        controller.statusBar().messageChanged.connect(self.on_status)
        self.research=ResearchCoordinator(self)
        from .prediction_controller import PredictionWorkspace
        self.predictions=PredictionWorkspace(self)
        from .flow_controller import FlowCoordinator
        self.flow=FlowCoordinator(self)
        from .comparison_tools import ComparisonTools
        self.comparison_tools=ComparisonTools(self)
        from .business_controller import BusinessWorkspace
        self.business=BusinessWorkspace(self)
        self.toolkits = None

    def on_status(self, message):
        if message == 'Operation cancelled':
            self.flow.on_cancelled()
        if message == 'Operation cancelled' and self._table_pending is not None:
            self._table_cancelled_key = self._table_pending
            self._table_pending = None
        if message == 'Operation cancelled' and self.code_installation and self.code_installation.get("status") == "installing":
            previous = self.code_installation
            detail = "Installation was cancelled. Pip may have installed some files before stopping; check the environment before retrying."
            self.code_installation = {"status": "cancelled", "package": previous.get("package"), "output": detail}
            cell = next((item for item in self.code_cells if item["id"] == previous.get("cell_id")), None)
            if cell:
                cell["outputs"], cell["execution_count"] = [{"kind": "package_install", "status": "cancelled",
                    "package": previous.get("package"), "text": detail, "needs_restart": False}], None
            self._save_local_code_project()
            self.publish()
        self.last_status = message
        self.events.append(message)
        self.events = self.events[-15:]
        QTimer.singleShot(0, self.publish)

    def dataset_state(self):
        from .preparation_options import assert_evaluation_ready
        controller = self.controller
        if controller.dataset is None:
            return None
        key = controller.dataset.revision_id
        if key != self._cache_key:
            self.row_detail = None
            self.comparison_start = None
            frame = controller.dataset.current_view
            summary = controller.dataset.describe()
            self._outlier_masks=controller.dataset.outlier_masks()
            outlier_rows,outlier_cells=controller.dataset.outlier_counts()
            missing_cells=summary['total_cells']-sum(field['present'] for field in summary['fields'])
            numeric = frame.select_dtypes(include="number")
            distribution = None
            if self._distribution_cache and self._distribution_cache[0]==key:
                distribution=self._distribution_cache[1]
            else:
                populated = [c for c in numeric if numeric[c].notna().any()]
                if populated:
                    column = populated[0]
                    finite = numeric[column].replace([float("inf"),float("-inf")],float("nan")).dropna()
                    counts = pd.cut(finite, bins=14, duplicates="drop").value_counts(sort=False) if not finite.empty else pd.Series(dtype=int)
                    distribution = {"column": column, "values": counts.tolist()}
            visual_key=tuple(sorted(self.visual_choices.items()))
            visuals=(self._visual_summary_cache[2] if self._visual_summary_cache and
                     self._visual_summary_cache[:2]==(key,visual_key) else visual_summary(frame,**self.visual_choices))
            self._cache = {
                **summary, "name": Path(controller.source).name, "source": str(controller.source),
                'worksheet':controller.import_options.get('sheet_name'),
                'instance_key':str(id(controller.dataset)),
                'outlier_rows':outlier_rows,'outlier_cells':outlier_cells,
                "version": controller.dataset.index, "revision_id": controller.dataset.revision_id,
                "preview": json.loads(frame.head(100).to_json(orient="split", date_format="iso")),
                "missing_cells": int(missing_cells),
                "duplicates": summary['duplicate_rows'],
                "distribution": distribution,
                "transformations": controller.dataset.log[:controller.dataset.index],
                "exploratory_preprocessing": assert_evaluation_ready(controller.dataset, allow_exploratory=True),
                "can_undo": controller.dataset.index > 0,
                "can_redo": controller.dataset.index < len(controller.dataset.versions) - 1,
                "visuals": visuals,
                "smart_clean": __import__("mlstudio.quality_rules", fromlist=["inspect_smart_clean"]).inspect_smart_clean(
                    frame, missing_cells=missing_cells, duplicate_rows=summary["duplicate_rows"]
                ),
            }
            self._cache_key = key
            if self._chart_key != key:self.chart = ""
        result = dict(self._cache)
        positions=list(range(min(100,controller.dataset.row_count)))
        if self.table_options:
            from .table_query import table_page
            query_key=(key,json.dumps(self.table_options,sort_keys=True))
            if query_key!=self._table_key:
                if controller.dataset.row_count<=20000:
                    self._table_value=table_page(controller.dataset.current,self.table_options,self._outlier_masks)
                    self._table_key=query_key
                elif not controller.busy and self._table_pending!=query_key and self._table_cancelled_key!=query_key:
                    frame=controller.dataset.current_view;options=dict(self.table_options);masks=self._outlier_masks
                    self._table_pending=query_key
                    def work():
                        try:return table_page(frame,options,masks)
                        except JobCancelled:raise
                        except Exception as exc:return {'error':str(exc)}
                    def complete(value):
                        self._table_pending=None
                        active=(controller.dataset.revision_id if controller.dataset else None,json.dumps(self.table_options,sort_keys=True))
                        if active==query_key:
                            self._table_key,self._table_value=query_key,value
                            if 'error' in value:self.announce(value['error'],'error')
                        self.publish()
                    controller.background(work,complete,'Searching and sorting the full dataset…')
            if query_key==self._table_key and self._table_value and 'error' not in self._table_value:
                result.update({k:v for k,v in self._table_value.items() if k!='positions'})
                positions=self._table_value['positions']
            else:
                result['preview']={'columns':result['preview']['columns'],'index':[],'data':[]}
                result['table_cancelled']=self._table_cancelled_key==query_key
                result['table_loading']=query_key!=self._table_key and not result['table_cancelled']
                positions=[]
        result['preview']['positions']=[int(i)+1 for i in positions]
        result['outlier_filter']=bool(self.table_options.get('outliers_only'))
        result['outlier_column']=self.table_options.get('outlier_column','')
        result['outlier_marks']=[{'row':int(pos)+1,'column':c} for c,mask in self._outlier_masks.items() for pos in positions if mask[pos]]
        return result

    def snapshot(self):
        from .dataset_recipe import OPERATIONS
        from .model_settings import searchable_algorithms
        from .clustering import CLUSTER_METHODS
        controller = self.controller
        request_key = controller.dataset.revision_id if controller.dataset else None
        target = controller.target.currentText()
        algorithm = controller.algorithm.currentText()
        task = 'regression' if algorithm in REGRESSION else 'classification'
        context=(request_key,target,algorithm)
        if self.preparation_context!=context:
            previous = self.preparation_context
            if previous is not None and (previous[1] != target or (previous[2] in REGRESSION) != (task == 'regression')):
                self.preprocess_detail = self.preprocess_preview = None
            self.training_preview=self.training_comparison=None
            self.preparation_context=context
        if self.dataset_visual_key != request_key:
            self.dataset_visual_result = self.dataset_visual_figure = None
            self.dataset_visual_key = request_key
        if self.preprocess_key != request_key:
            self.preprocess_detail = self.preprocess_preview = None
            self.recipe_preview = None
            self.training_preview = None
            self.training_comparison = None
            self.preprocess_key = request_key
        if self.preprocess_result_key != request_key:
            self.preprocess_result = None
            self.preprocess_result_key = request_key
        if self.visual_request_key != request_key:
            self.visual_review = None
            self.visual_batch = []
            self.visual_results = []
            self.visual_figures = {}
            self.visual_request_key = request_key
        if self.lab_key != (controller.dataset.revision_id if controller.dataset else None):
            self.lab_result = self.lab_figure = self.lab_key = None
        if self.clustering_key != (controller.dataset.revision_id if controller.dataset else None):
            self.clustering_result = None
        saved_models_all = [item for item in controller.store.saved_models() if item["available"]]
        saved_by_experiment = {}
        for item in saved_models_all:
            exp_id = item.get("experiment_id")
            if exp_id is not None and exp_id not in saved_by_experiment:
                saved_by_experiment[exp_id] = item["id"]
        records = [
            {"id": item["id"], "created": item["created"], "algorithm": item["algorithm"],
             "saved_model_id": saved_by_experiment.get(item["id"]),
             "result": _evaluation_for_web(json.loads(item["result"]))}
            for item in controller.store.history_with_ids()
        ]
        active_saved_id = getattr(controller, "active_saved_model_id", None) if controller.result is not None else None
        saved_models_view = [
            {
                "id": item["id"],
                "created": item["created"],
                "name": item["name"],
                "file_name": item["file_name"],
                "algorithm": item["algorithm"],
                "target": item["target"],
                "task": item["task"],
                "primary_metric": item["primary_metric"],
                "primary_score": item["primary_score"],
                "source_kind": item["source_kind"],
                "experiment_id": item["experiment_id"],
                "active": item["id"] == active_saved_id,
            }
            for item in saved_models_all[:50]
        ]
        dataset = self.dataset_state()
        key = (self._cache_key, target, task)
        if dataset and key != self._guidance_key:
            self._guidance = controller.dataset.guidance(target, task)
            self._guidance_key = key
        comparison = records[:max(0,len(records)-self.comparison_start)] if self.comparison_start is not None else []
        return {
            "version": __version__, "busy": controller.busy, "status": self.last_status,
            "cancelling": controller.cancelling,
            "recovery_available": (controller.directory / 'workspace-recovery.mlstudio.json').is_file(),
            "dataset": dataset, "issues": [asdict(issue) for issue in controller.issues],
            "experiments": records[:100], "experiment_count": len(records),
            "model": _evaluation_for_web({"metrics": controller.result.metrics,
                                          "metadata": controller.result.metadata}) if controller.result else None,
            "result_brief":self.result_brief(),
            "target": controller.target.currentText(), "algorithm": controller.algorithm.currentText(),
            "algorithms": [controller.algorithm.itemText(i) for i in range(controller.algorithm.count())],
            "regression_algorithms":sorted(REGRESSION),
            "training_limits":TRAINING_LIMITS,
            "parameter_specs":self.parameter_specs(),
            "searchable_algorithms": searchable_algorithms(),
            "clustering_algorithms": list(CLUSTER_METHODS),
            "workflow": {"nodes": controller.canvas.snapshot().nodes, "edges": controller.canvas.graph.edges},
            "storage": str(controller.directory), "chart": self.chart,
            "recent_files": controller.store.recent(),
            "saved_models": saved_models_view,
            "recipe": {"preview": self.recipe_preview, "loaded": self.loaded_recipe, "catalog": OPERATIONS},
            "preview": self.preview, "events": self.events,
            "comparison": comparison,
            "model_lab_completion": self.model_lab_completion,
            "guidance": self._guidance if dataset else None,
            "comparison_explanation": explain_comparison(comparison, task),
            "research": self.research.state(),
            "clustering":self.clustering_result,
            "lab": self.lab_result,
            "row_detail": self.row_detail if dataset else None,
            "visual_requests": {"review":self.visual_review,"results":self.visual_results,"batch":self.visual_batch},
            "preprocessing": {"detail":self.preprocess_detail,"preview":self.preprocess_preview,"last_result":self.preprocess_result,"training_preview":self.training_preview,"comparison":self.training_comparison,
                              "completed":[item for item in self.preprocess_completed if dataset and item.get('instance_key')==dataset.get('instance_key')],
                              "preparation":self.training_preparation()},
            "dataset_visuals": self.dataset_visual_result,
            "predictions":self.predictions.state(),
            "flow":self.flow.state(),
            **self.comparison_tools.state(),
            "business":self.business.state(),
            "toolkits": self.toolkits.state() if self.toolkits else None,
            "code_lab": {"cells": self.code_cells, "kernel_running": self.code_kernel.running,
                         "can_install_packages": not getattr(sys, "frozen", False),
                         "installation": self.code_installation,
                         "imported_file": self.code_imported_file,
                         "can_create_project": controller.dataset is not None,
                         "project": ({**{key: value for key, value in self.code_project.items() if key != "cells"},
                                      "artifacts": project_artifacts(self.code_project)}
                                     if self.code_project else None)},
            "preferences": {"theme": controller.settings.value("referenceTheme", "pastel"), "reduce_motion": controller.settings.value("referenceReduceMotion",False,type=bool), "autosave": controller.settings.value("referenceAutosave", False, type=bool), "research_rows":controller.settings.value("researchRowBudget",20000,type=int), "next_storage":controller.settings.value("storageRoot", ""), "holdout_metrics": self._holdout_metrics_preference()},
        }

    @Slot()
    def publish(self):
        try:
            self.stateChanged.emit(json.dumps(self.snapshot(), default=str, allow_nan=False))
        except Exception as exc:
            logging.exception("Could not render workspace state")
            self.notice.emit(json.dumps({"kind": "error", "message": str(exc)}))

    def announce(self, message, kind="success"):
        self.notice.emit(json.dumps({"kind": kind, "message": message}))

    def model_lab_completed(self, run_ids):
        self.model_lab_completion = {"revision": self.model_lab_completion["revision"] + 1,
                                     "run_ids": run_ids}

    @Slot(str, str, bool, float, str, str, result=str)
    def modelHoldoutPlan(self, revision, target, regression, test_size, protocol, column):
        from .holdout import holdout_design, model_holdout_partition, model_outcome

        try:
            dataset = self.controller.dataset
            design = self.research.holdout_design()
            if dataset is None or dataset.revision_id != revision or design != {'protocol': protocol, 'column': column}:
                raise ValueError('The dataset or validation design changed. Review the current split.')
            if not TRAINING_LIMITS['min_rows'] <= dataset.row_count <= TRAINING_LIMITS['max_rows']:
                raise ValueError('Model Lab supports 8–20,000 rows.')
            if not .1 <= test_size <= .4:
                raise ValueError('Choose a test share between 10% and 40%.')
            frame = dataset.current_view
            if target not in frame or not frame.columns.is_unique:
                raise ValueError('Choose a target column and make sure column names are unique.')
            labels = model_outcome(frame[target], regression)
            train, test, _ = model_holdout_partition(frame, target, labels, regression, holdout_design(design), test_size)
            return json.dumps({'train': len(train), 'test': len(test),
                               'missing_test_classes': not regression and labels.iloc[test].nunique() < labels.nunique()})
        except ValueError as exc:
            return json.dumps({'error': str(exc)})
        except Exception:
            logging.exception('Could not preview the Model Lab holdout')
            return json.dumps({'error': 'The split could not be checked. Review the target and validation design.'})

    @Slot(int, bool, result=str)
    def runHoldout(self, experiment_id, classification):
        try:
            rows = self.controller.store.holdout_predictions(experiment_id) if experiment_id > 0 else None
            if rows is not None and classification:
                rows = [[position, *_class_labels_for_web(actual, predicted)]
                        for position, actual, predicted in rows]
            return json.dumps({"rows": rows}, allow_nan=False)
        except Exception:
            logging.exception("Could not read saved holdout predictions")
            return json.dumps({"error": "Saved predictions could not be read."})

    def _holdout_metrics_preference(self):
        raw = self.controller.settings.value("holdoutMetrics", "")
        if not raw:
            return None
        try:
            parsed = json.loads(raw) if isinstance(raw, str) else raw
        except Exception:
            return None
        if not isinstance(parsed, dict):
            return None
        clean = {}
        for task_key in ("classification", "regression"):
            val = parsed.get(task_key)
            if isinstance(val, list) and all(isinstance(item, str) and item for item in val):
                clean[task_key] = val
            elif val is None:
                clean[task_key] = None
        return clean or None

    def _resolve_experiment_result(self, experiment_id):
        controller = self.controller
        if experiment_id in (None, "", "session"):
            if controller.result is None:
                raise ValueError("Train or open a model first.")
            rows = controller.result.holdout_predictions
            if rows is not None and "RMSE" not in controller.result.metrics:
                rows = [[position, *_class_labels_for_web(actual, predicted)]
                        for position, actual, predicted in rows]
            return controller.result, rows
        if isinstance(experiment_id, bool) or not isinstance(experiment_id, int) or experiment_id <= 0:
            raise ValueError("Select a valid evaluated run.")
        entry = next((item for item in controller.store.history_with_ids() if item["id"] == experiment_id), None)
        if entry is None:
            raise ValueError("The selected evaluated run is no longer available.")
        payload = json.loads(entry["result"])
        rows = controller.store.holdout_predictions(experiment_id)
        if rows is not None and "RMSE" not in (payload.get("metrics") or {}):
            rows = [[position, *_class_labels_for_web(actual, predicted)]
                    for position, actual, predicted in rows]
        return payload, rows

    def result_brief(self):
        if self.controller.result is None:return None
        from .result_brief import result_brief
        brief=result_brief(self.controller.result)
        brief.pop('metrics',None)  # Detailed metrics already exist in state.model; avoid duplicating large matrices.
        return brief

    def training_preparation(self):
        from .preparation_options import validate_preparation
        return validate_preparation(getattr(self.controller,'preparation',None))

    def parameter_specs(self):
        from .training import ALGORITHMS
        from .model_settings import parameter_specs
        return {a:parameter_specs(a) for a in ALGORITHMS}

    def prediction_options(self,data):
        options=data.get('import',{})
        if not isinstance(options,dict) or set(options)-{'encoding','decimal','delimiter','header'}:raise ValueError('Invalid prediction import settings.')
        if options.get('encoding','utf-8-sig') not in {'utf-8-sig','cp1252','latin-1','utf-16'} or options.get('decimal','.') not in {'.',','} or options.get('delimiter') not in {None,',',';','\t','|'} or type(options.get('header',True)) is not bool:
            raise ValueError('Choose supported CSV import settings.')
        return options

    def _sync_code_cells(self, incoming):
        """Accept cell source/order only; browser payloads cannot inject saved outputs."""
        checked = self._validate_code_sources(incoming)
        old = {cell["id"]: cell for cell in self.code_cells}
        self.code_cells = []
        for cell in checked:
            previous = old.get(cell["id"], {})
            unchanged = previous.get("type") == cell["type"] and previous.get("source") == cell["source"]
            self.code_cells.append({**cell,
                                    "outputs": previous.get("outputs", []) if unchanged else [],
                                    "execution_count": previous.get("execution_count") if unchanged else None})
        return self.code_cells

    def _validate_code_sources(self, incoming):
        if not isinstance(incoming, list):
            raise ValueError("Notebook cells are missing or invalid.")
        if any(not isinstance(item, dict) for item in incoming):
            raise ValueError("Each notebook cell must be an object.")
        source_only = [{key: item.get(key) for key in ("id", "type", "source")}
                       for item in incoming]
        return validate_cells(source_only)

    def _set_code_result(self, cell, result):
        cell["outputs"] = result["outputs"]
        cell["execution_count"] = result["execution_count"]

    def _code_complete(self, results):
        cells = {cell["id"]: cell for cell in self.code_cells}
        failures = 0
        result_ids = {cell_id for cell_id, _, _ in results}
        total = sum(output_bytes(cell.get("outputs", [])) for cell_id, cell in cells.items() if cell_id not in result_ids)
        for cell_id, source, result in results:
            if cell_id in cells:
                cells[cell_id]["source"] = source
                available = max(128, MAX_NOTEBOOK_OUTPUT_BYTES - 64 * 1024 - total)
                result["outputs"] = bounded_outputs(result.get("outputs", []), min(MAX_CELL_OUTPUT_BYTES, available))
                self._set_code_result(cells[cell_id], result)
                package_output = next((item for item in result["outputs"] if item.get("kind") == "package_install"), None)
                if package_output:
                    self.code_installation = {"status": package_output["status"],
                        "package": package_output["package"], "output": package_output.get("text", ""),
                        "needs_restart": package_output.get("needs_restart", False), "cell_id": cell_id}
                total += output_bytes(result["outputs"])
                failures += not result.get("ok", False)
        self.last_status = f"Notebook run complete · {len(results)} code cell(s) · {failures} error(s)"
        if failures:
            self.announce(f"Notebook finished with {failures} cell error(s). Read the traceback below the cell.", "error")
        else:
            self.announce(f"Ran {len(results)} Python cell(s). Variables remain available in this kernel.")
        self._save_local_code_project()
        self.publish()

    def _save_local_code_project(self):
        if not self.code_project:
            return
        try:
            save_local_project_notebook(self.code_project, self.code_cells)
        except Exception:
            logging.exception("Could not autosave the local Code Lab project notebook")
            self.announce("Notebook cells ran, but the local project notebook could not be saved. Use Save project ZIP and review the path.", "error")

    def _start_code_package_install(self, package, cell=None, source=None):
        cell_id = cell.get("id") if cell else None
        self.code_installation = {"status": "installing", "package": package, "output": "", "cell_id": cell_id}
        if cell is not None:
            cell["source"] = source
            cell["outputs"], cell["execution_count"] = [{
                "kind": "package_install", "status": "installing", "package": package,
                "text": "Installation is running in ML Studio's Python environment.", "needs_restart": False,
            }], None

        def installed(result):
            needs_restart = bool(result.get("ok") and self.code_kernel.running)
            status = "installed" if result.get("ok") else "failed"
            self.code_installation = {**result, "status": status, "needs_restart": needs_restart,
                                      "cell_id": cell_id}
            output = {"kind": "package_install", "status": status, "package": package,
                      "text": result.get("output", ""), "needs_restart": needs_restart}
            active_cell = next((item for item in self.code_cells if item["id"] == cell_id), None)
            if active_cell:
                active_cell["outputs"], active_cell["execution_count"] = [output], None
            if result.get("ok"):
                detail = f"{package} installed. Restart the Code Lab kernel to load it." if needs_restart else f"{package} installed and will load when the kernel starts."
                self.announce(detail)
            else:
                self.announce(f"Could not install {package}. Review the pip output and try again.", "error")
            self._save_local_code_project()
            self.publish()

        def run_install():
            try:
                return install_python_package(package)
            except JobCancelled:
                raise
            except Exception as exc:
                return {"ok": False, "package": package, "output": f"{type(exc).__name__}: {exc}"}

        self.controller.background(run_install, installed, f"Installing {package} into ML Studio…")

    def code_command(self, action, data):
        if action == "code_project_create":
            if self.controller.dataset is None:
                raise ValueError("Import a dataset before creating a complete Code Lab project.")
            frame = self.controller.dataset.current_view
            name = data.get("name")
            task = data.get("task")
            target = data.get("target")
            if task == "clustering":
                target = None
            revision = self.controller.dataset.revision_id

            def create():
                return create_project_workspace(self.code_projects_root, frame, name, task, target,
                                                Path(self.controller.source).name if self.controller.source else "dataset.csv")

            def created(project):
                if not self.controller.dataset or self.controller.dataset.revision_id != revision:
                    raise ValueError("The active dataset changed while the Code Lab project was being created. Try again.")
                self.code_kernel.set_working_directory(project["directory"])
                self.code_cells = project.pop("cells")
                self.code_project = project
                self.code_imported_file = None
                self.announce(f"Created {project['name']} with a private dataset snapshot. Review the notebook cells, then choose Run.")
                self.publish()

            self.controller.background(create, created, "Creating a guided ML project and copying the active dataset…")
            return
        if action == "code_project_open":
            path, _ = QFileDialog.getOpenFileName(self.parent(), "Open ML Studio Code Lab project", "",
                                                  "ML Studio project bundle (*.mlproject.zip)")
            if not path:
                return

            def opened(project):
                self.code_kernel.set_working_directory(project["directory"])
                self.code_cells = project.pop("cells")
                self.code_project = project
                self.code_imported_file = {"name": Path(path).name, "kind": "Project ZIP"}
                self.announce(f"Opened {project['name']}. Dataset and notebook are local; no cell was run.")
                self.publish()

            self.controller.background(lambda: open_project_bundle(path, self.code_projects_root), opened,
                                       "Checking and opening the local project bundle…")
            return
        if action == "code_remove_imported_file":
            imported = self.code_imported_file
            if not imported:
                return
            answer = QMessageBox.question(
                self.parent(), "Remove imported file from Code Lab?",
                f"Remove {imported['name']} from Code Lab? This clears its notebook cells and kernel variables. The original file on disk will not be deleted.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
            self.code_kernel.restart()
            self.code_kernel.set_working_directory(self.code_default_directory)
            self.code_cells = [new_cell()]
            self.code_project = None
            self.code_imported_file = None
            self.announce("Removed the imported file from Code Lab. Its original file remains on disk.")
            return
        if action == "code_project_export":
            if not self.code_project:
                raise ValueError("Create or open a guided Code Lab project before saving a project bundle.")
            if "cells" in data:
                self._sync_code_cells(data["cells"])
            suggested = self.code_project["name"] + ".mlproject.zip"
            path, _ = QFileDialog.getSaveFileName(self.parent(), "Save complete Code Lab project", suggested,
                                                  "ML Studio project bundle (*.mlproject.zip)")
            if not path:
                return
            destination = Path(path)
            if not destination.name.lower().endswith(".mlproject.zip"):
                destination = destination.with_suffix(".mlproject.zip")
            self.controller.protect_output(str(destination))
            self.controller.background(lambda: export_project_bundle(destination, self.code_project, self.code_cells),
                                       lambda saved: self.announce(f"Saved project bundle: {saved.name}. It includes the notebook, active dataset snapshot, and pinned runtime versions."),
                                       "Packaging the notebook, dataset snapshot, and project notes…")
            return
        if action == "code_add_cell":
            if len(self.code_cells) >= 100:
                raise ValueError("A notebook can contain at most 100 cells.")
            cell_type = data.get("type", "code")
            self.code_cells.append(new_cell(cell_type))
            self.announce("Added a Python cell." if cell_type == "code" else "Added a note cell.")
            return
        if action == "code_delete_cell":
            cell_id = data.get("id")
            if not isinstance(cell_id, str) or not any(cell["id"] == cell_id for cell in self.code_cells):
                raise ValueError("Choose a notebook cell to remove.")
            if len(self.code_cells) == 1:
                raise ValueError("Keep at least one notebook cell.")
            self.code_cells = [cell for cell in self.code_cells if cell["id"] != cell_id]
            self.announce("Removed the notebook cell.")
            return
        if action == "code_move_cell":
            cell_id, direction = data.get("id"), data.get("direction")
            if direction not in {"up", "down"}:
                raise ValueError("Choose whether to move the cell up or down.")
            index = next((i for i, cell in enumerate(self.code_cells) if cell["id"] == cell_id), None)
            destination = index + (-1 if direction == "up" else 1) if index is not None else -1
            if index is None or not 0 <= destination < len(self.code_cells):
                return
            self.code_cells[index], self.code_cells[destination] = self.code_cells[destination], self.code_cells[index]
            return
        if action == "code_clear_outputs":
            for cell in self.code_cells:
                cell["outputs"], cell["execution_count"] = [], None
            self.announce("Notebook outputs cleared. Kernel variables are unchanged.")
            return
        if action == "code_restart_kernel":
            self.code_kernel.restart()
            for cell in self.code_cells:
                cell["outputs"], cell["execution_count"] = [], None
            if self.code_installation and self.code_installation.get("status") == "installed":
                self.code_installation["needs_restart"] = False
            self.announce("Kernel restarted. Variables were cleared and outputs were reset.")
            return
        if action == "code_install_package":
            package = validate_package_name(data.get("package"))
            self._start_code_package_install(package)
            return
        if action == "code_run_cell":
            cell_id, source = data.get("id"), data.get("source")
            cell = next((item for item in self.code_cells if item["id"] == cell_id), None)
            if cell is None:
                raise ValueError("Choose a notebook cell to run.")
            if not isinstance(source, str):
                raise ValueError("Python cell source must be text.")
            if len(source) > MAX_CELL_CHARS:
                raise ValueError("A cell must contain at most 100,000 characters.")
            if cell["type"] != "code":
                raise ValueError("Only Python code cells can be run.")
            try:
                package = package_install_from_cell(source)
            except ValueError as exc:
                cell["source"] = source
                cell["outputs"], cell["execution_count"] = [{"kind": "error", "name": "Package install command",
                    "text": str(exc), "suggestion": "Use one package name in a cell, such as `!pip install seaborn`."}], None
                self.announce(str(exc), "error")
                return
            if package is not None:
                cell["outputs"], cell["execution_count"] = [], None
                self._start_code_package_install(package, cell, source)
                return
            self.controller.background(lambda: [(cell_id, source, self.code_kernel.execute(source))],
                                       self._code_complete, "Running Python cell locally…")
            return
        if action == "code_run_all":
            pending_cells = self._validate_code_sources(data.get("cells"))
            if {cell["id"] for cell in pending_cells} != {cell["id"] for cell in self.code_cells}:
                raise ValueError("The notebook changed while it was being edited. Refresh the notebook and try again.")
            work_cells = [(cell["id"], cell["source"]) for cell in pending_cells if cell["type"] == "code"]
            if not work_cells:
                raise ValueError("Add a Python code cell before running the notebook.")
            sources = [(cell["id"], cell["source"]) for cell in pending_cells]
            def run_all():
                results = []
                used = 0
                for cell_id, source in work_cells:
                    try:
                        package = package_install_from_cell(source)
                    except ValueError as exc:
                        result = {"ok": False, "execution_count": None, "outputs": [{"kind": "error", "name": "Package install command",
                            "text": str(exc), "suggestion": "Use one package name in a cell, such as `!pip install seaborn`."}]}
                        package = None
                        stop = True
                    else:
                        stop = False
                    if package is not None:
                        try:
                            installed = install_python_package(package)
                        except JobCancelled:
                            raise
                        except Exception as exc:
                            installed = {"ok": False, "output": f"{type(exc).__name__}: {exc}"}
                        result = {"ok": bool(installed.get("ok")), "execution_count": None, "outputs": [{
                            "kind": "package_install", "status": "installed" if installed.get("ok") else "failed",
                            "package": package, "text": installed.get("output", ""),
                            "needs_restart": bool(installed.get("ok") and self.code_kernel.running),
                        }]}
                        stop = not result["ok"]
                    elif stop:
                        pass
                    else:
                        result = self.code_kernel.execute(source)
                    available = max(128, MAX_NOTEBOOK_OUTPUT_BYTES - 64 * 1024 - used)
                    result["outputs"] = bounded_outputs(result.get("outputs", []), min(MAX_CELL_OUTPUT_BYTES, available))
                    used += output_bytes(result["outputs"])
                    results.append((cell_id, source, result))
                    if stop:
                        break
                return {"results": results, "sources": sources}
            def complete(outcome):
                result_sources = dict(outcome["sources"])
                for cell in self.code_cells:
                    if cell["id"] in result_sources:
                        cell["source"] = result_sources[cell["id"]]
                self._code_complete(outcome["results"])
            self.controller.background(run_all, complete,
                                       f"Running {len(work_cells)} Python notebook cell(s)…")
            return
        if action == "code_import":
            path, _ = QFileDialog.getOpenFileName(self.parent(), "Open Jupyter notebook", "", "Jupyter notebook (*.ipynb)")
            if not path:
                return
            source_path = Path(path)
            def read_notebook():
                if not source_path.is_file() or source_path.stat().st_size > 8 * 1024 * 1024:
                    raise ValueError("Notebook file must exist and be smaller than 8 MB.")
                cells = decode_ipynb(source_path.read_bytes())
                project = open_local_project_notebook(source_path, cells)
                return cells, project

            def loaded_notebook(result):
                cells, project = result
                self.code_kernel.restart()
                self.code_kernel.set_working_directory(project["directory"] if project else source_path.parent)
                self.code_cells = cells
                self.code_project = project
                self.code_imported_file = {"name": source_path.name, "kind": "Notebook"}
                if project:
                    self.announce(f"Opened local project {project['name']}. Dataset and results are available; notebook cells were not run.")
                else:
                    self.announce(f"Imported {source_path.name}. Existing outputs were ignored; code was not run.")
                self.publish()

            self.controller.background(read_notebook, loaded_notebook, "Opening notebook and checking for its local project data…")
            return
        if action == "code_export":
            if "cells" in data:
                self._sync_code_cells(data["cells"])
            path, _ = QFileDialog.getSaveFileName(self.parent(), "Save Jupyter notebook", "mlstudio-notebook.ipynb", "Jupyter notebook (*.ipynb)")
            if not path:
                return
            destination = Path(path)
            if destination.suffix.lower() != ".ipynb":
                destination = destination.with_suffix(".ipynb")
            write_ipynb(destination, self.code_cells)
            self._save_local_code_project()
            self.announce(f"Saved notebook: {destination.name}")
            return
        raise ValueError("That Code Lab action is not available.")

    def close(self):
        if self.toolkits:
            self.toolkits.close()
        self.code_kernel.close()

    def remove_dataset(self):
        controller = self.controller
        if controller.dataset is None:
            return
        answer = QMessageBox.question(
            self.parent(), "Remove dataset?",
            "Remove the imported dataset from this workspace? Unsaved cleaning changes "
            "and current model/research results will be cleared. Your original CSV, "
            "saved projects and experiment history will remain on disk.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        controller.dataset = controller.source = controller.result = None
        controller.active_project_path = None
        controller.preparation = None
        controller.validation_options = None
        controller.business_config = {}
        controller.import_options = {}
        controller.issues = []
        controller.table.setModel(None)
        for combo in [controller.target, controller.clean_column, controller.chart_x, controller.chart_y]:
            combo.clear()
        for widget in [controller.schema, controller.issue_list, controller.issue_detail,
                       controller.metrics, controller.model_info]:
            widget.clear()
        controller.overview.setText("No dataset imported. Import a CSV to get started.")
        self.chart, self.preview = "", None
        self._chart_key = self._cache_key = self._cache = None
        self._table_key = self._table_pending = self._table_cancelled_key = None
        self._guidance_key = self._guidance = None
        self.clustering_result = self.clustering_key = self.comparison_start = None
        self.visual_choices, self.table_options = {}, {}
        self.lab_result = self.lab_figure = self.lab_key = None
        old_research = self.research
        self.research = ResearchCoordinator(self)
        old_research.deleteLater()
        self.announce("Dataset removed from workspace. Original CSV and saved files preserved.")

    @Slot(str, str)
    def command(self, action, payload="{}"):
        controller = self.controller
        try:
            data = json.loads(payload)
            if not isinstance(data, dict):
                raise ValueError("Invalid command payload.")
            if action == "ready":
                self.publish()
                return
            if action == "cancel_job":
                controller.cancel_background()
                self.publish()
                return
            if action == "table_retry":
                self._table_cancelled_key=None
                self._table_key=None
                self.publish()
                return
            appearance_only=action=="preferences" and bool(data) and set(data)<={"theme","reduce_motion","holdout_metrics"}
            if controller.busy and not appearance_only and action not in {"toolkits_discover", "business_mode"}:
                raise ValueError("An operation is running. Wait for it to finish.")
            if action == "open_recent":
                from .workbench_files import open_recent
                open_recent(self, data)
                self.publish()
                return
            if action == "rename_model":
                name = data.get("name")
                if not isinstance(name, str) or not name.strip() or len(name.strip()) > 120:
                    raise ValueError("Enter a model name between 1 and 120 characters.")
                if controller.result is None:
                    raise ValueError("Train or open a model first.")
                clean_name = name.strip()
                controller.result.metadata["display_name"] = clean_name
                saved_id = getattr(controller, "active_saved_model_id", None)
                if saved_id:
                    entry = controller.store.get_saved_model(saved_id)
                    if entry:
                        controller.store.update_saved_model_name(saved_id, clean_name)
                        if entry["source_kind"] == "auto" and entry["available"]:
                            from .model_io import save_model
                            save_model(entry["path"], controller.result)
                self.publish()
                return
            if action == "load_saved_model":
                model_id = data.get("id")
                if isinstance(model_id, bool) or not isinstance(model_id, int) or model_id <= 0:
                    raise ValueError("Choose a saved model to load.")
                entry = controller.store.get_saved_model(model_id)
                if not entry or not entry["available"]:
                    raise ValueError("This saved model file could not be found.")
                controller.load_model(
                    path=entry["path"],
                    remember_recent=(entry["source_kind"] == "file"),
                    experiment_id=entry["experiment_id"],
                )
                self.publish()
                return
            if action == "export_saved_model":
                model_id = data.get("id")
                if isinstance(model_id, bool) or not isinstance(model_id, int) or model_id <= 0:
                    raise ValueError("Choose a saved model to export.")
                entry = controller.store.get_saved_model(model_id)
                if not entry or not entry["available"]:
                    raise ValueError("This saved model file could not be found.")
                from .model_io import load_model
                loaded = controller.result if (
                    controller.result is not None and model_id == getattr(controller, "active_saved_model_id", None)
                ) else load_model(entry["path"])
                if controller.save_model_bundle(loaded, experiment_id=entry["experiment_id"]):
                    self.announce("Model bundle exported. You can reopen it anytime for predictions.")
                self.publish()
                return
            if action == "delete_saved_model":
                model_id = data.get("id")
                if isinstance(model_id, bool) or not isinstance(model_id, int) or model_id <= 0:
                    raise ValueError("Choose a saved model to remove.")
                if not controller.store.delete_saved_model(model_id):
                    raise ValueError("That saved model entry was already removed.")
                if getattr(controller, "active_saved_model_id", None) == model_id:
                    controller.active_saved_model_id = None
                self.announce("Saved model removed from your model library.")
                self.publish()
                return
            if action in {"recipe_save", "recipe_load", "workflow_definition_save", "workflow_definition_load"}:
                from .workbench_files import document_command
                document_command(self, action, data)
                self.publish()
                return
            if action == "recipe_review":
                from .dataset_recipe import review_recipe
                if controller.dataset is None:
                    raise ValueError("Import a dataset first.")
                frame = controller.dataset.current_view
                self.snapshot()
                target = controller.target.currentText()
                task = "regression" if controller.algorithm.currentText() in REGRESSION else "classification"
                steps, selected = data.get("steps"), data.get("selected")
                revision = controller.dataset.revision_id
                self.recipe_preview = self.preprocess_preview = None
                def reviewed(result):
                    self.recipe_preview = {"steps": steps, "selected": selected, "result": result,
                                           "revision": revision, "target": target, "task": task}
                self.research._background(lambda: review_recipe(frame, steps, target, task, selected),
                                           "Preprocessing preview ready.", reviewed)
                self.publish()
                return
            if action == "recipe_apply":
                self.snapshot()
                recipe = self.recipe_preview
                task = "regression" if controller.algorithm.currentText() in REGRESSION else "classification"
                if not recipe or recipe["selected"] is not None or recipe["steps"] != data.get("steps") or (
                    recipe["target"], recipe["task"]
                ) != (controller.target.currentText(), task):
                    raise ValueError("Preview the complete pipeline with the current settings before applying.")
                self.preprocess_detail = None
                self.preprocess_preview = recipe["result"]
                action = "preprocess_apply"
            if action.startswith("code_"):
                self.code_command(action, data)
                if action not in {"code_project_create", "code_project_open", "code_project_export", "code_import"}:
                    self._save_local_code_project()
                self.publish()
                return
            if action.startswith("research_"):
                self.research.command(action,data)
                self.publish()
                return
            if action.startswith('business_'):
                self.business.command(action,data);self.publish();return
            if action.startswith('toolkits_'):
                if self.toolkits is None:
                    from .toolkit_host import ToolkitHost
                    self.toolkits = ToolkitHost(self)
                if action != "toolkits_discover":
                    self.toolkits.command(action, data)
                self.publish()
                return
            if action.startswith('prediction_'):
                self.predictions.command(action,data);self.publish();return
            if action.startswith('flow_'):
                self.flow.command(action,data);self.publish();return
            if action in {'association_run','association_export','model_diagnostics_build','model_diagnostics_export','model_diagnostics_image','export_arff'}:
                self.comparison_tools.command(action,data);self.publish();return
            if action == "delete_experiment":
                experiment_id = data.get("id")
                if isinstance(experiment_id, bool) or not isinstance(experiment_id, int) or experiment_id <= 0:
                    raise ValueError("Choose a saved experiment to delete.")
                if not controller.store.delete_experiment(experiment_id):
                    raise ValueError("That saved experiment was already removed or is no longer available.")
                controller.refresh_history()
                self.announce("Saved experiment removed from history. The active session model is unchanged.")
                self.publish()
                return
            if action in {"simple_train","simple_compare"}:
                from .training import ALGORITHMS, compare
                from .preparation_options import assert_evaluation_ready,validate_preparation
                if controller.dataset is not None and controller.dataset.row_count > TRAINING_LIMITS['max_rows']:
                    raise ValueError('Training supports up to 20,000 rows. Choose a reviewed smaller dataset before training; the active data has not changed.')
                frame=controller.require_data()
                target=data.get('target');task=data.get('task')
                if target not in frame or task not in {'classification','regression'}:
                    raise ValueError("Choose what you want to predict and whether it is a category or number.")
                allow_exploratory=data.get('allow_exploratory_cleaning') is True
                exploratory_cleaning=assert_evaluation_ready(controller.dataset,allow_exploratory=allow_exploratory)
                prep=validate_preparation(controller.preparation,frame.columns,target)
                validation = self.research.holdout_design()
                prep['excluded'] = list(dict.fromkeys([*prep['excluded'], *self.research.options['excluded']]))
                if 'features' in data:
                    features = data['features']
                    excluded = {target, validation['column'], *prep['excluded']}
                    available = set(frame.columns) - excluded
                    if (not isinstance(features, list) or not 1 <= len(features) <= TRAINING_LIMITS['max_inputs']
                            or any(not isinstance(name, str) or name not in available for name in features)
                            or len(features) != len(set(features))):
                        raise ValueError("Choose valid input columns in Model Lab. The outcome and validation columns are reserved.")
                    chosen = set(features)
                    prep['excluded'].extend(name for name in frame.columns
                                            if name in available and name not in chosen)
                prep=validate_preparation(prep,frame.columns,target)
                test_size=data.get('test_size',.25)
                if isinstance(test_size,bool) or not isinstance(test_size,(int,float)) or not .1<=test_size<=.4:
                    raise ValueError("Choose a test share between 10% and 40%.")
                algorithm=data.get('algorithm') or ('Linear Regression' if task=='regression' else 'Logistic Regression')
                if algorithm not in ALGORITHMS or (algorithm in REGRESSION)!=(task=='regression'):
                    raise ValueError("Choose an algorithm that matches your task.")
                controller.target.setCurrentText(target);controller.algorithm.setCurrentText(algorithm)
                if action=='simple_train':
                    self.comparison_start=None
                    controller.train_with_split(test_size=test_size,parameters=data.get('parameters'),tune=data.get('tune',False),allow_exploratory_cleaning=allow_exploratory,validation=validation,preparation=prep,
                                                on_complete=lambda experiment_id: self.model_lab_completed([experiment_id]))
                else:
                    algorithms=data.get('algorithms') or (['Linear Regression','Decision Tree Regressor','Random Forest Regressor'] if task=='regression' else ['Logistic Regression','Decision Tree','Random Forest'])
                    if not isinstance(algorithms,list) or not 1<=len(algorithms)<=6 or len(set(algorithms))!=len(algorithms) or any(a not in ALGORITHMS or (a in REGRESSION)!=(task=='regression') for a in algorithms):
                        raise ValueError('Choose 1–6 distinct methods for the same task.')
                    self.comparison_start=len(controller.store.history())
                    controller.result=None
                    def complete(results):
                        run_ids = [controller.store.add(
                            result.metadata['algorithm'], {'metrics': result.metrics, 'metadata': result.metadata},
                            result.holdout_predictions) for result in results]
                        for result, run_id in zip(results, run_ids):
                            controller._archive_trained_model(result, run_id)
                        controller.refresh_history()
                        self.model_lab_completed(run_ids)
                    self.research._background(lambda:compare(frame,target,algorithms,preparation=prep,test_size=test_size,exploratory_cleaning=exploratory_cleaning,validation=validation),
                                              "Models compared on the same holdout split.",complete)
                self.publish()
                return
            methods = {
                "remove_dataset": self.remove_dataset,
                "import": controller.import_csv, "open": controller.open_project,
                "import_advanced": lambda: controller.import_csv(advanced=True),
                "save": controller.save_project, "export_csv": controller.export_csv,
                "analyze": controller.analyze_current, "train": controller.train_model,
                "compare": controller.compare_models, "predict": controller.predict_csv,
                "report": controller.report, "export_log": controller.export_log,
                "save_model":controller.save_model,"load_model":controller.load_model,
                "predict_configured":lambda:controller.predict_csv(options=self.prediction_options(data)),
                "run_workflow": controller.run_graph,
            }
            if action in methods:
                if action == "compare":
                    self.comparison_start = len(controller.store.history())
                elif action=='run_workflow' and any(n['type']=='Compare models' for n in controller.canvas.graph.nodes.values()):
                    self.comparison_start=len(controller.store.history())
                elif action in {"import", "open", "train", "run_workflow"}:
                    self.comparison_start = None
                if action in {"import", "import_advanced", "open"}:
                    self.preview, self.chart = None, ""
                    self.visual_choices = {}
                    self.table_options = {}
                methods[action]()
            elif action == "configure":
                self.training_preview=None
                self.comparison_start = None
                if data.get("target") in [controller.target.itemText(i) for i in range(controller.target.count())]:
                    controller.target.setCurrentText(data["target"])
                if data.get("algorithm") in [controller.algorithm.itemText(i) for i in range(controller.algorithm.count())]:
                    controller.algorithm.setCurrentText(data["algorithm"])
            elif action == "preprocess_inspect":
                self.training_preview=None
                from .preprocessing import inspect_finding
                if controller.dataset is None:raise ValueError("Import a dataset first.")
                frame=controller.dataset.current_view;self.snapshot()
                key=controller.dataset.revision_id
                issue=next((i for i in controller.issues if i.id==str(data.get('id'))),None)
                if issue is None:raise ValueError("Select a current finding to inspect.")
                position=data.get('row')
                if position is not None:
                    if type(position) is not int or not 1<=position<=len(frame):raise ValueError('Choose a valid active row.')
                issue_data=asdict(issue);target=controller.target.currentText()
                if data.get('all_outliers') and issue.title=='Potential outliers':
                    grouped=[item for item in controller.issues if item.title=='Potential outliers']
                    outlier_columns={column for item in grouped for column in item.columns}
                    issue_data['columns']=[column for column in frame.columns if column in outlier_columns]
                    issue_data['count']=sum(int(item.count or 0) for item in grouped)
                    issue_data['all_columns']=True
                self.preprocess_detail=self.preprocess_preview=self.preprocess_result=None
                def inspect():
                    detail=inspect_finding(frame,issue_data)
                    if position is not None:
                        from .preprocessing import _finding_mask,_preview
                        mask,_,_,_,_=_finding_mask(frame,issue_data)
                        if not mask[position-1]:raise ValueError('This row does not match the selected finding. Refresh the table.')
                        detail['preview']=_preview(frame,[position-1],issue.columns)
                        detail['preview_note']=f'Selected active row {position}. The count above still covers all matching rows.'
                    if target in issue.columns:
                        detail['target_column']=True
                        if issue.title=='Missing values':
                            detail['actions']=[action for action in detail['actions'] if action!='Fill missing']
                    return detail
                def inspected(detail):
                    if controller.dataset and controller.dataset.revision_id==key:self.preprocess_detail=detail
                self.research._background(inspect,'Finding evidence is ready.',inspected)
            elif action == "preprocess_apply_selected":
                self.training_preview=None
                from .preprocessing import preview_change
                if controller.dataset is None:raise ValueError("Import a dataset first.")
                operation=data.get('operation')
                if operation!='Fill missing':raise ValueError('This direct apply action is only available for filling missing values.')
                dataset=controller.dataset;frame=dataset.current_view;key=dataset.revision_id
                column=data.get('column','');value=str(data.get('value',''))
                target=controller.target.currentText();task='regression' if controller.algorithm.currentText() in REGRESSION else 'classification'
                if column==target:raise ValueError('Do not fill missing outcome labels automatically; review or remove those rows instead.')
                def build_selected_preview():
                    result=preview_change(frame,operation,column,value,target=target,task=task)
                    if not result.get('summary',{}).get('affected_rows'):
                        raise ValueError('No missing values were found in this column; nothing was changed.')
                    return result
                def apply_selected_preview(result):
                    if not controller.dataset or controller.dataset.revision_id!=key:return
                    self.preprocess_preview=result;self.preprocess_key=key
                    QTimer.singleShot(0,lambda:self.command('preprocess_apply','{}'))
                self.research._background(build_selected_preview,'Applying the selected fill method…',apply_selected_preview)
            elif action == "preprocess_bulk_preview":
                self.training_preview=None
                from .preprocessing import preview_bulk_change
                if controller.dataset is None:raise ValueError("Import a dataset first.")
                frame=controller.dataset.current_view;self.snapshot();key=controller.dataset.revision_id
                kind=data.get('kind');operation=data.get('operation','');method=data.get('method','median')
                target=controller.target.currentText();task='regression' if controller.algorithm.currentText() in REGRESSION else 'classification'
                self.preprocess_preview=self.preprocess_result=None
                def bulk_preview():
                    return preview_bulk_change(frame,kind,operation,method,target,task)
                def bulk_previewed(result):
                    if controller.dataset and controller.dataset.revision_id==key:
                        self.preprocess_preview=result;self.preprocess_key=key
                        if data.get('apply_now'):
                            if not result.get('summary',{}).get('affected_rows'):
                                self.announce('No matching values remain; nothing was changed.')
                                return
                            QTimer.singleShot(0,lambda:self.command('preprocess_apply','{}'))
                preview_note=('Applying fixes to all eligible findings…'
                              if kind=='all' and data.get('apply_now') else 'Bulk cleaning preview is ready.')
                self.research._background(bulk_preview,preview_note,bulk_previewed)
            elif action == "preprocess_preview":
                self.training_preview=None
                from .preprocessing import preview_change
                if controller.dataset is None:raise ValueError("Import a dataset first.")
                frame=controller.dataset.current_view;self.snapshot()
                key=controller.dataset.revision_id
                operation,column,value=data.get('operation'),data.get('column',''),str(data.get('value',''))
                target=controller.target.currentText();task='regression' if controller.algorithm.currentText() in REGRESSION else 'classification'
                feature_transforms={"Normalize feature", "De-normalize feature", "Discretize feature", "One-hot encode", "Remove sparse feature", "Remove constant feature"}
                if operation in feature_transforms and column==target:
                    raise ValueError("Keep the answer column unchanged. Apply this transformation to an input feature instead.")
                if operation == "De-normalize feature":
                    from .preprocessing import _operation_settings, active_normalizations
                    saved=active_normalizations(controller.dataset.log[:controller.dataset.index]).get(column)
                    if saved is None or saved != _operation_settings(value):
                        raise ValueError("No matching active normalization is saved for this feature. Undo or normalize it first.")
                self.preprocess_preview=self.preprocess_result=None
                def preview():return preview_change(frame,operation,column,value,target=target,task=task)
                def previewed(result):
                    if controller.dataset and controller.dataset.revision_id==key:self.preprocess_preview=result
                self.research._background(preview,'Before-and-after preview is ready.',previewed)
            elif action == "preprocess_smart_preview":
                self.training_preview=None
                from .preprocessing import preview_smart_clean
                if controller.dataset is None:raise ValueError("Import a dataset first.")
                frame=controller.dataset.current_view;self.snapshot();key=controller.dataset.revision_id
                options=data.get('options') if isinstance(data.get('options'),dict) else data
                target=controller.target.currentText();task='regression' if controller.algorithm.currentText() in REGRESSION else 'classification'
                self.preprocess_preview=self.preprocess_result=None
                def smart_preview():
                    return preview_smart_clean(frame,options,target=target,task=task)
                def smart_previewed(result):
                    if controller.dataset and controller.dataset.revision_id==key:
                        self.preprocess_preview=result;self.preprocess_key=key
                        if data.get('apply_now'):
                            QTimer.singleShot(0,lambda:self.command('preprocess_apply','{}'))
                msg=('Applying Smart Clean to this dataset…' if data.get('apply_now') else 'Smart Clean Before & After preview is ready.')
                self.research._background(smart_preview,msg,smart_previewed)
            elif action == "preprocess_result_dismiss":
                self.preprocess_result=None
                self.preprocess_result_key=None
            elif action == 'cleaning_receipt_export':
                self.snapshot()
                p=self.preprocess_preview
                if not p or not p.get('receipt') or self.preprocess_key!=controller.dataset.revision_id:
                    raise ValueError('Preview a change on the current dataset before exporting its receipt.')
                path,_=QFileDialog.getSaveFileName(self.parent(),'Save cleaning receipt','mlstudio-cleaning-receipt.json','JSON (*.json)')
                if path:
                    controller.protect_output(path)
                    payload={k:p[k] for k in ['receipt','summary','operation','type_changes']}
                    Path(path).write_text(json.dumps(payload,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
                    self.announce('Cleaning receipt exported. The proposed change has not been applied.')
            elif action in {"preprocess_cancel", "preprocess_close"}:
                self.preprocess_preview=None
                if action == "preprocess_close":
                    self.preprocess_detail=None
            elif action == "preprocess_apply":
                if controller.dataset is None:raise ValueError("Import a dataset first.")
                dataset=controller.dataset;frame=dataset.current_view
                self.snapshot()
                key=dataset.revision_id
                if self.preprocess_key!=key or not self.preprocess_preview:
                    raise ValueError("Preview the change on the current dataset first.")
                operations=copy.deepcopy(self.preprocess_preview['operations'])
                preview_snapshot=copy.deepcopy(self.preprocess_preview)
                selected_detail=copy.deepcopy(self.preprocess_detail)
                visual_choices=dict(self.visual_choices)
                target=controller.target.currentText()
                task='regression' if controller.algorithm.currentText() in REGRESSION else 'classification'
                def apply_and_profile():
                    import numpy as np
                    proposed=frame;versions=[]
                    for payload in operations:
                        operation=Transformation(**payload)
                        proposed=operation.preview(proposed)
                        if proposed.empty:raise ValueError("Keep at least one row and one column.")
                        versions.append((operation,proposed))
                    issues=analyze(proposed)
                    masks={};description=profile(proposed,_outlier_masks=masks)
                    guidance=preprocessing_plan(proposed,target if target in proposed else '',task,summary=description)
                    combined=np.zeros(len(proposed),dtype=bool)
                    for mask in masks.values():np.logical_or(combined,mask,out=combined)
                    outlier_counts=(int(combined.sum()),sum(f['outliers']['outlier_count'] for f in description['fields']
                        if f.get('outliers',{}).get('outlier_count') is not None))
                    visuals=visual_summary(proposed,**visual_choices)
                    numeric=proposed.select_dtypes(include='number')
                    populated=[c for c in numeric if numeric[c].notna().any()]
                    distribution=None
                    if populated:
                        column=populated[0]
                        finite=numeric[column].replace([float('inf'),float('-inf')],float('nan')).dropna()
                        counts=pd.cut(finite,bins=14,duplicates='drop').value_counts(sort=False) if not finite.empty else pd.Series(dtype=int)
                        distribution={'column':column,'values':counts.tolist()}
                    return {'versions':versions,'issues':issues,'description':description,'masks':masks,'guidance':guidance,
                            'outlier_counts':outlier_counts,'visuals':visuals,'distribution':distribution}
                def applied(result):
                    if not controller.dataset or controller.dataset.revision_id!=key:return
                    bulk_meta=(self.preprocess_preview or {}).get('bulk')
                    def _mark_completed(issue_title, cols, fixed_by):
                        for column in cols:
                            still_flagged=any(issue.title==issue_title and (not column or column in issue.columns) for issue in result['issues'])
                            if still_flagged:continue
                            entry={'instance_key':str(id(controller.dataset)),'title':issue_title,
                                   'columns':[column] if column else [],'fixed_by':fixed_by}
                            existing=next((item for item in self.preprocess_completed
                                           if item['instance_key']==entry['instance_key'] and item['title']==entry['title']
                                           and item.get('columns',[])==entry['columns']),None)
                            if existing:self.preprocess_completed.remove(existing)
                            self.preprocess_completed.append(entry)
                    if bulk_meta and bulk_meta.get('resolved_items'):
                        for resolved in bulk_meta['resolved_items']:
                            issue_title=resolved.get('title','')
                            cols=[''] if issue_title=='Repeated rows' else (resolved.get('columns') or [''])
                            fixed_by=resolved.get('fixed_by',', '.join(sorted(bulk_meta.get('applied_operations',[]))))
                            _mark_completed(issue_title,cols,fixed_by)
                    elif bulk_meta or selected_detail:
                        issue_title=bulk_meta.get('title','') if bulk_meta else selected_detail.get('title','')
                        supported={
                            'Missing values':{'Fill missing','Drop missing rows'},
                            'Potential outliers':{'Cap outliers (IQR)','Remove outlier rows (IQR)'},
                            'Repeated rows':{'Remove duplicates'},
                            'Surrounding whitespace':{'Trim whitespace','Standardize text case'},
                            'Equivalent category labels':{'Trim whitespace','Lowercase labels','Standardize text case'},
                            'Infinite numeric values':{'Replace infinity with missing'},
                            'Possibly mixed numeric values':{'Convert to numeric','Clean mixed numeric'},
                        }
                        applied_operations=set(bulk_meta.get('applied_operations',[])) if bulk_meta else {payload.get('operation') for payload in operations}
                        if applied_operations & supported.get(issue_title,set()):
                            columns=([''] if issue_title=='Repeated rows' else (bulk_meta.get('columns') or [])) if bulk_meta else ([''] if issue_title=='Repeated rows' else (selected_detail.get('columns') or ['']))
                            _mark_completed(issue_title,columns,', '.join(sorted(applied_operations)))
                    versions=result['versions']
                    version_before=controller.dataset.index
                    for index,(operation,proposed) in enumerate(versions):
                        final=index==len(versions)-1
                        controller.dataset.apply_precomputed(operation,proposed,
                            description=result['description'] if final else None,
                            outlier_masks=result['masks'] if final else None,
                            outlier_counts=result['outlier_counts'] if final else None)
                    controller.issues=result['issues'];controller.result=None
                    self.comparison_start=None;self.preview=None
                    steps=list(preview_snapshot.get('steps_applied') or [])
                    if not steps and bulk_meta and bulk_meta.get('resolved_items'):
                        steps=[f"{item.get('title','')}: {item.get('fixed_by','')}" for item in bulk_meta['resolved_items']]
                    self.preprocess_result={
                        'label':preview_snapshot.get('operation',{}).get('label') or preview_snapshot.get('operation',{}).get('operation','Preprocessing'),
                        'version_before':version_before,'version_after':controller.dataset.index,
                        'before':preview_snapshot.get('before'),'after':preview_snapshot.get('after'),
                        'summary':preview_snapshot.get('summary') or {},'diff':preview_snapshot.get('diff') or {},
                        'steps_applied':steps,'column_comparison':preview_snapshot.get('column_comparison') or [],
                        'type_changes':preview_snapshot.get('type_changes') or [],
                        'aligned_rows':preview_snapshot.get('aligned_rows',True),
                        'after_scope':preview_snapshot.get('after_scope',''),
                        'exploratory':bool(preview_snapshot.get('exploratory')),
                        'kind':(bulk_meta or {}).get('kind','single'),
                    }
                    self.preprocess_result_key=controller.dataset.revision_id
                    self.preprocess_key=controller.dataset.revision_id
                    self.preprocess_detail=self.preprocess_preview=None
                    revision=controller.dataset.revision_id;choice_key=tuple(sorted(visual_choices.items()))
                    self._cache_key=None
                    self._visual_summary_cache=(revision,choice_key,result['visuals'])
                    self._distribution_cache=(revision,result['distribution'])
                    controller.refresh_data()
                    controller.dataset.cache_guidance(controller.target.currentText(),task,result['guidance'])
                bulk_kind=((self.preprocess_preview or {}).get('bulk') or {}).get('kind')
                apply_msg=('Smart Clean applied in a new dataset version. Before & After results are ready below; Undo is available.'
                           if bulk_kind=='smart_clean' else
                           'Fixed all eligible data-quality issues in a new dataset version. Undo is available; the original CSV is preserved.'
                           if bulk_kind=='all' else
                           'Cleaning applied as a new version. Undo is available; the original CSV is preserved.')
                self.research._background(apply_and_profile,apply_msg,applied)
            elif action == 'result_brief_export':
                from .result_brief import brief_html
                target_result, _ = self._resolve_experiment_result(data.get('experiment_id'))
                content=brief_html(target_result)
                path,_=QFileDialog.getSaveFileName(self.parent(),'Save result brief','result-brief.html','HTML (*.html)')
                if path:controller.protect_output(path);Path(path).write_text(content,encoding='utf-8');self.announce('Result brief exported from the fitted run’s actual evidence.')
            elif action == 'result_pdf_export':
                from .result_brief import export_result_pdf
                target_result, holdout_rows = self._resolve_experiment_result(data.get('experiment_id'))
                selected_metrics = data.get('selected_metrics')
                if selected_metrics is not None:
                    if (not isinstance(selected_metrics, list) or len(selected_metrics) > 40
                            or any(not isinstance(item, str) or not item for item in selected_metrics)):
                        raise ValueError('Invalid selected holdout metrics.')
                meta = target_result['metadata'] if isinstance(target_result, dict) else target_result.metadata
                label = (meta.get('display_name') or '').strip() or meta.get('algorithm') or 'evaluation-result'
                stem = ''.join(ch if ch.isalnum() or ch in '-_ ' else '_' for ch in label).strip() or 'evaluation-result'
                path, _ = QFileDialog.getSaveFileName(
                    self.parent(), 'Export evaluation result PDF', f'{stem}-results.pdf', 'PDF (*.pdf)'
                )
                if path:
                    controller.protect_output(path)
                    export_result_pdf(
                        path,
                        target_result,
                        selected_metrics=selected_metrics,
                        holdout_rows=holdout_rows,
                    )
                    self.announce('Evaluation result PDF exported.')
            elif action in {"training_preview","training_compare_preview"}:
                from .flow_engine import FlowEngine,Packet
                from .preparation_options import validate_preparation
                if controller.dataset is None:raise ValueError("Import a dataset first.")
                frame=controller.dataset.current_view;self.snapshot()
                if len(frame)>20000 or len(frame.columns)>300:
                    raise ValueError('Preparation preview supports up to 20,000 rows and 300 columns. Use a smaller extract.')
                plan=validate_preparation(data.get('preparation',{}),frame.columns,controller.target.currentText())
                target,algorithm=controller.target.currentText(),controller.algorithm.currentText()
                share = data.get('test_size', .25)
                if type(share) not in (int, float) or not .1 <= share <= .4:
                    raise ValueError('Choose a test share between 10% and 40%.')
                validation = self.research.holdout_design()
                excluded = self.research.options['excluded']
                def preview_plan(value):
                    effective = {**value, 'excluded':list(dict.fromkeys([*value['excluded'], *excluded]))}
                    return FlowEngine().prepared(Packet(frame,effective),target,algorithm,data,
                                                 validation=validation,test_size=share)[1]['comparison']
                self.training_preview=None
                if action=='training_preview':
                    def done(value):self.training_preview=value
                    self.research._background(lambda:preview_plan(plan),'Preparation preview ready. Your dataset is unchanged.',done)
                else:
                    candidate=validate_preparation(data.get('candidate',{}),frame.columns,target);self.training_comparison=None
                    def work():
                        return {'baseline_plan':plan,'candidate_plan':candidate,'baseline':preview_plan(plan),'candidate':preview_plan(candidate)}
                    def done(value):self.training_comparison=value
                    self.research._background(work,'Preparation alternatives compared on the same split. No data or saved plan changed.',done)
            elif action == "training_preparation":
                from .preparation_options import validate_preparation
                if controller.dataset is None:raise ValueError("Import a dataset first.")
                quiet = bool(data.pop("_silent", False))
                had_dependent = any(x is not None for x in (controller.result, self.comparison_start, self.training_preview, self.training_comparison))
                prev_prep = controller.preparation
                controller.preparation=validate_preparation(data,controller.dataset.current_view.columns,controller.target.currentText())
                controller.result=None;self.comparison_start=None
                self.training_preview=None
                self.training_comparison=None
                if quiet and not had_dependent and controller.preparation == prev_prep:
                    return
                if quiet and not had_dependent and controller.preparation == data:
                    return
                if not quiet:
                    self.announce("Training preparation saved. It will be fitted only on training rows; your dataset is unchanged.")
            elif action == "visuals":
                frame = controller.require_data()
                self.visual_choices = {k:v for k,v in data.items() if k in {"x","y","category"} and v in frame}
                self._cache_key = None
            elif action == "inspect_row":
                frame = controller.require_data()
                position = data.get("row")
                if not isinstance(position,int) or isinstance(position,bool) or not 1<=position<=len(frame):
                    raise ValueError("Choose an active row number between 1 and "+str(len(frame))+".")
                row = frame.iloc[position-1]
                values = json.loads(frame.iloc[[position-1]].to_json(orient="records",date_format="iso"))[0]
                self.row_detail = {"position":position,"index":str(frame.index[position-1]),
                    "missing":int(row.isna().sum()),"present":int(row.notna().sum()),
                    "values":[{"column":str(col),"value":values[col],"type":str(frame[col].dtype),
                               "missing":bool(pd.isna(row[col])),
                               "infinite":bool(pd.api.types.is_numeric_dtype(frame[col]) and not pd.isna(row[col]) and row[col] in [float('inf'),float('-inf')])} for col in frame]}
            elif action == "table_query":
                self.table_options = {k:v for k,v in data.items() if k in {"search", "sort", "descending", "page","outliers_only","outlier_column"}}
            elif action == "preferences":
                if "theme" in data and data["theme"] not in {"pastel","contrast","dark"}:
                    raise ValueError("Choose Light, Dark or High contrast light.")
                if "reduce_motion" in data and not isinstance(data["reduce_motion"],bool):
                    raise ValueError("Reduce motion must be on or off.")
                if "research_rows" in data:
                    limit = int(data["research_rows"])
                    if not 100<=limit<=20000:
                        raise ValueError("Research row budget must be between 100 and 20,000.")
                    controller.settings.setValue("researchRowBudget", limit)
                if data.get("theme") in {"pastel", "contrast", "dark"}:
                    controller.settings.setValue("referenceTheme", data["theme"])
                    owner=self.parent()
                    if hasattr(owner,"update_native_theme"):owner.update_native_theme(data["theme"])
                    if self.chart:self.render_chart()
                    if self.lab_figure is not None:self.render_lab()
                    for result in self.visual_results:self.render_visual_result(result)
                    if self.dataset_visual_figure is not None:self.render_dataset_visual()
                if "reduce_motion" in data:
                    controller.settings.setValue("referenceReduceMotion",data["reduce_motion"])
                if "autosave" in data:
                    controller.settings.setValue("referenceAutosave", bool(data["autosave"]))
                if "holdout_metrics" in data:
                    hm = data["holdout_metrics"]
                    if hm is None:
                        controller.settings.remove("holdoutMetrics")
                    else:
                        if (not isinstance(hm, dict) or not set(hm) <= {"classification", "regression"}
                                or any(v is not None and (
                                    not isinstance(v, list) or len(v) > 40
                                    or any(not isinstance(item, str) or not item for item in v)
                                    or len(v) != len(set(v))
                                ) for v in hm.values())):
                            raise ValueError("Invalid custom holdout metrics selection.")
                        controller.settings.setValue("holdoutMetrics", json.dumps(hm))
            elif action == "storage_location":
                location = QFileDialog.getExistingDirectory(self.parent(), "Local storage location (takes effect after restart)", str(controller.directory))
                if location:
                    controller.settings.setValue("storageRoot", location)
                    self.announce("New local storage location saved for next launch. Existing files remain in their current folder.")
            elif action == "autosave":
                if controller.dataset is not None:
                    path = controller.directory / 'workspace-recovery.mlstudio.json'
                    controller.save_project(path, recovery=True)
            elif action == "restore_recovery":
                path = controller.directory / 'workspace-recovery.mlstudio.json'
                if not path.is_file():
                    raise ValueError("There is no local recovery copy.")
                if controller.dataset is not None:
                    choice = QMessageBox.question(self.parent(), 'Restore recovery copy',
                        'Restore the recovery copy in this workspace? Save any current changes first.')
                    if choice != QMessageBox.StandardButton.Yes:
                        return
                controller.load_project(path, recovered=True)
            elif action == "health_export":
                import html
                from PySide6.QtGui import QTextDocument, QPdfWriter
                frame = controller.require_data()
                path, _ = QFileDialog.getSaveFileName(self.parent(), "Export dataset health report", "dataset-health."+data.get("format", "html"), "Reports (*.html *.csv *.pdf)")
                if path:
                    controller.protect_output(path)
                    if Path(path).resolve() == Path(controller.source).resolve():
                        raise ValueError("Choose a new output path to preserve the original dataset.")
                    records = [asdict(i) for i in controller.issues]
                    if path.lower().endswith(".csv"):
                        pd.DataFrame(records).to_csv(path, index=False)
                    else:
                        completeness = 100*(1-frame.isna().sum().sum()/max(1,frame.size))
                        uniqueness = 100*(1-frame.duplicated().sum()/max(1,len(frame)))
                        body = "<h1>Dataset health report</h1><p>"+html.escape(str(controller.source))+"</p><p>Dataset version: "+str(controller.dataset.index)+f"</p><p>Health indicator: {(completeness+uniqueness)/2:.2f}/100. Mean of completeness ({completeness:.2f}%) and exact-row uniqueness ({uniqueness:.2f}%). This is not a measure of predictive accuracy or validity.</p>"+pd.DataFrame(records).to_html(index=False, escape=True)
                        if path.lower().endswith(".pdf"):
                            document = QTextDocument()
                            document.setHtml(body)
                            writer = QPdfWriter(path)
                            document.print_(writer)
                        else:
                            Path(path).write_text("<!doctype html><meta charset='utf-8'>"+body, encoding="utf-8")
                    self.announce("Dataset health report exported.")
            elif action == "bulk_preview":
                frame = controller.require_data()
                operations = data.get("operations", [])
                if not operations or len(operations)>100:
                    raise ValueError("Select between 1 and 100 cleaning steps.")
                proposed = frame
                for operation in operations:
                    proposed = Transformation(**operation).preview(proposed)
                    if proposed.empty:raise ValueError("This cleaning plan would remove every row or column. Keep at least one row and column.")
                self.preview = {"operation": {"operation":"Reviewed cleaning plan", "columns":[]}, "operations":operations, "before_rows":len(frame), "after_rows":len(proposed), "before":json.loads(frame.head(8).to_json(orient="split",date_format="iso")), "after":json.loads(proposed.head(8).to_json(orient="split",date_format="iso"))}
                self.preview["quality"] = {"before_missing":int(frame.isna().sum().sum()), "after_missing":int(proposed.isna().sum().sum()), "before_duplicates":int(frame.duplicated().sum()), "after_duplicates":int(proposed.duplicated().sum())}
            elif action == "task":
                self.comparison_start = None
                controller.algorithm.setCurrentText("Linear Regression" if data.get("task")=="regression" else "Logistic Regression")
            elif action == "undo":
                controller.change_version(False)
                self.preprocess_result = self.preprocess_result_key = None
                self.chart = ""
            elif action == "redo":
                controller.change_version(True)
                self.preprocess_result = self.preprocess_result_key = None
                self.chart = ""
            elif action == "preview":
                frame = controller.require_data()
                transform = Transformation(data["operation"], [data["column"]], str(data.get("value", "")))
                proposed = transform.preview(frame)
                self.preview = {"operation": asdict(transform), "before_rows": len(frame), "after_rows": len(proposed), "before": json.loads(frame.head(8).to_json(orient="split")), "after": json.loads(proposed.head(8).to_json(orient="split"))}
                self.preview["quality"] = {"before_missing":int(frame.isna().sum().sum()), "after_missing":int(proposed.isna().sum().sum()), "before_duplicates":int(frame.duplicated().sum()), "after_duplicates":int(proposed.duplicated().sum())}
            elif action == "cancel_preview":
                self.preview = None
            elif action == "apply_preview":
                if not self.preview:
                    raise ValueError("Preview a transformation before applying it.")
                operations = self.preview.get("operations", [self.preview["operation"]])
                # Validate the whole plan before creating any dataset versions.
                proposed = controller.require_data()
                for operation in operations:
                    proposed = Transformation(**operation).preview(proposed)
                    if proposed.empty:raise ValueError("This change would remove every row or column. Keep at least one row and column.")
                for operation in operations:
                    controller.dataset.apply(Transformation(**operation))
                controller.result = None
                self.preview, self.chart = None, ""
                controller.analyze_current()
                self.announce("New dataset version created. Your original file is preserved.")
            elif action == "dataset_visual_chart":
                from .dataset_visuals import build_chart
                frame=controller.require_data();self.snapshot()
                result,figure=build_chart(frame,data)
                result['dataset']={'name':Path(controller.source).name,'version':controller.dataset.index}
                old_result,old_figure=self.dataset_visual_result,self.dataset_visual_figure
                try:
                    self.dataset_visual_result,self.dataset_visual_figure=result,figure
                    self.render_dataset_visual()
                except Exception:
                    self.dataset_visual_result,self.dataset_visual_figure=old_result,old_figure
                    raise
            elif action in {'dataset_visual_select','dataset_visual_selection_export','dataset_visual_selection_apply'}:
                from .dataset_visuals import select_region
                frame=controller.require_data();self.snapshot();result=self.dataset_visual_result
                if result is None or result['kind']!='scatter':raise ValueError('Create a scatter plot first.')
                if action=='dataset_visual_select':
                    self.dataset_visual_result['selection']=select_region(frame,{**data,'columns':result['config']['columns']})
                else:
                    selection=result.get('selection')
                    if not selection or not selection['count']:raise ValueError('Select some points first.')
                    if action.endswith('export'):
                        path,_=QFileDialog.getSaveFileName(self.parent(),'Save selected rows','selected-rows.csv','CSV (*.csv)')
                        if path:controller.protect_output(path);frame.iloc[selection['positions']].to_csv(path,index=False)
                    else:
                        controller.dataset.apply(Transformation('Select row positions',[],json.dumps(selection['positions'])))
                        controller.result=None;controller.analyze_current()
                        self.announce('Selected records are now the active version. Undo restores the previous dataset.')
            elif action == "dataset_visual_export":
                from .dataset_visuals import detect_outliers
                frame=controller.require_data();self.snapshot()
                result=self.dataset_visual_result
                if result is None:raise ValueError('Create a dataset chart before exporting it.')
                format=data.get('format','png')
                if format not in {'png','svg','csv','outliers','correlation_pairs'}:raise ValueError('Choose a supported chart export.')
                suffix='csv' if format in {'outliers','correlation_pairs'} else format
                path,_=QFileDialog.getSaveFileName(self.parent(),'Export dataset visualization','dataset-visual.'+suffix,suffix.upper()+' files (*.'+suffix+')')
                if path:
                    controller.protect_output(path)
                    if format in {'png','svg'}:
                        self.dataset_visual_figure.savefig(path,format=format,dpi=180,bbox_inches='tight',facecolor=self.dataset_visual_figure.get_facecolor())
                    elif format=='outliers':
                        columns=result['config'].get('columns',[])
                        mask,_=detect_outliers(frame,columns,result['config'].get('outlier_method','iqr'))
                        export=frame.iloc[[i for i,value in enumerate(mask) if value]].copy()
                        import numpy as np
                        name='active_row'
                        while name in export:name='_'+name
                        export.insert(0,name,(np.flatnonzero(mask)+1).tolist())
                        export.to_csv(path,index=False)
                    else:
                        table=result['pairs'] if format=='correlation_pairs' else result['table']
                        if table is None:raise ValueError('Create a correlation chart first.')
                        pd.DataFrame(table['data'],columns=table['columns']).to_csv(path,index=False)
            elif action == "visual_prepare":
                from .visual_requests import parse_request
                controller.require_data()
                self.snapshot()  # Invalidate results from a previous dataset before preparing.
                self.visual_review = parse_request(controller.dataset.current,data.get("question"))
                self.visual_batch = []
            elif action == "visual_prepare_batch":
                from .visual_requests import parse_requests
                frame=controller.require_data();self.snapshot()
                self.visual_batch=parse_requests(frame,data.get('question'))
                self.visual_review=self.visual_batch[0]
            elif action == "visual_select_review":
                self.snapshot()
                index=data.get('index')
                if type(index) is not int or not 0<=index<len(self.visual_batch):raise ValueError("Choose a question from the current list.")
                self.visual_review=self.visual_batch[index]
            elif action == "visual_execute":
                from .visual_requests import execute_request
                import uuid
                frame = controller.require_data()
                self.snapshot()
                result, figure = execute_request(frame,data.get("plan"))
                result["id"] = uuid.uuid4().hex
                result["question"] = str(data.get("question", "Custom visual plan"))[:4000]
                result["dataset"] = {"name":Path(controller.source).name,"version":controller.dataset.index}
                self.visual_figures[result["id"]] = figure
                try:self.render_visual_result(result)
                except Exception:
                    self.visual_figures.pop(result["id"],None)
                    raise
                self.visual_results.insert(0,result)
                for old in self.visual_results[6:]:self.visual_figures.pop(old["id"],None)
                self.visual_results = self.visual_results[:6]
                self.announce("Visual result ready. Review the findings and calculation details below.")
            elif action in {"visual_remove", "visual_export"}:
                self.snapshot()
                result = next((r for r in self.visual_results if r["id"]==data.get("id")),None)
                if result is None:raise ValueError("Choose a current visual result.")
                if action=="visual_remove":
                    self.visual_results.remove(result)
                    self.visual_figures.pop(result["id"],None)
                else:
                    format=data.get("format","csv")
                    if format not in {"csv","png","svg","html","json"}:raise ValueError("Choose a supported export format.")
                    path,_=QFileDialog.getSaveFileName(self.parent(),"Export visual result","visual-result."+format,format.upper()+" files (*."+format+")")
                    if path:
                        controller.protect_output(path)
                        table=result["table"]
                        if format=="csv":pd.DataFrame(table["data"],columns=table["columns"]).to_csv(path,index=False)
                        elif format in {"png","svg"}:
                            figure=self.visual_figures[result["id"]]
                            figure.savefig(path,format=format,dpi=180,bbox_inches="tight",facecolor=figure.get_facecolor())
                        elif format=="json":
                            payload={k:v for k,v in result.items() if k not in {"chart","id"}}
                            Path(path).write_text(json.dumps(payload,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
                        else:
                            import html
                            body="<!doctype html><meta charset='utf-8'><title>ML Studio visual result</title><style>body{font:16px system-ui;max-width:1100px;margin:40px auto;padding:20px;color:#1d2946}table{border-collapse:collapse}td,th{border:1px solid #ccd3df;padding:8px}img{max-width:100%}</style>"
                            body+="<h1>"+html.escape(result["title"])+"</h1><p>"+html.escape(result["question"])+"</p><p>Dataset: "+html.escape(result["dataset"]["name"])+" · version "+str(result["dataset"]["version"])+"</p>"
                            body+="<ul>"+"".join("<li>"+html.escape(t)+"</li>" for t in result["insights"])+"</ul><p>"+html.escape(result["protocol"])+"</p>"
                            body+='<img alt="Calculated chart" src="'+result["chart"]+'">'+pd.DataFrame(table["data"],columns=table["columns"]).to_html(index=False,escape=True)
                            if result.get("support"):
                                support=result["support"]
                                body+="<h2>Group sizes and finite measurement counts</h2>"+pd.DataFrame(support["data"],columns=support["columns"]).to_html(index=False,escape=True)
                            body+="<h2>Calculation plan</h2><pre>"+html.escape(json.dumps(result["plan"],indent=2,ensure_ascii=False))+"</pre>"
                            Path(path).write_text(body,encoding="utf-8")
                        self.announce("Visual result exported.")
            elif action == "lab_analyze":
                from .lab import grouped_analysis
                result, figure = grouped_analysis(controller.require_data(), **{
                    k:v for k,v in data.items() if k in {"group", "columns", "statistic", "layout", "title", "xlabel", "ylabel"}})
                self.lab_result, self.lab_figure = result, figure
                self.lab_key = controller.dataset.revision_id
                self.render_lab()
                self.announce("Grouped summary and chart ready. All dataset rows were included.")
            elif action == "lab_export":
                if self.lab_result is None or self.lab_key != (controller.dataset.revision_id if controller.dataset else None):
                    raise ValueError("Create a grouped summary before exporting.")
                format = data.get("format", "csv")
                if format not in {"csv", "svg", "png"}:raise ValueError("Choose CSV, SVG or PNG.")
                path,_ = QFileDialog.getSaveFileName(self.parent(), "Export lab result", "grouped-summary."+format, format.upper()+" files (*."+format+")")
                if path:
                    controller.protect_output(path)
                    if format == "csv":
                        table = self.lab_result["table"]
                        pd.DataFrame(table["data"], columns=table["columns"]).to_csv(path, index=False)
                    else:self.lab_figure.savefig(path, format=format, dpi=180, bbox_inches="tight", facecolor=self.lab_figure.get_facecolor())
                    self.announce("Lab result exported.")
            elif action == "chart":
                for widget, key in [(controller.chart_type, "type"), (controller.chart_x, "x"), (controller.chart_y, "y")]:
                    widget.setCurrentText(data[key])
                controller.draw_chart()
                self.render_chart(update_key=True)
            elif action == "cluster_study":
                from .clustering import study
                frame = controller.require_data()
                key = controller.dataset.revision_id
                def complete(result):
                    self.clustering_result,self.clustering_key=result,key
                    controller.store.add(result["algorithm"]+" clustering",{"metrics":result["metrics"],"clustering":result})
                    controller.refresh_history()
                self.research._background(lambda:study(frame,**{k:v for k,v in data.items() if k in {"columns","algorithm","clusters","eps","min_samples","scale","compare"}}),"Groups are ready. Inspect the plot and group summaries.",complete)
            elif action == "cluster_export":
                if not self.clustering_result:
                    raise ValueError("Find groups before exporting labels.")
                path,_=QFileDialog.getSaveFileName(self.parent(),"Export grouped data","grouped-data.csv","CSV (*.csv)")
                if path:
                    controller.protect_output(path)
                    if Path(path).resolve()==Path(controller.source).resolve():raise ValueError("Choose a new file to preserve your source CSV.")
                    frame=controller.require_data()
                    name="cluster"
                    while name in frame:name="_"+name
                    frame.assign(**{name:self.clustering_result["labels"]}).to_csv(path,index=False)
                    self.announce("Grouped data exported. Label -1 means DBSCAN noise.")
            elif action == "cluster":
                self.comparison_start = None
                controller.clustering_algorithm.setCurrentText(data["algorithm"])
                controller.cluster_data()
                # The existing clustering implementation reports structured results.
                self.announce("Clustering results are recorded in Experiment History.")
            elif action == "workflow":
                nodes, edges = data.get("nodes"), data.get("edges")
                if not isinstance(nodes, dict) or not isinstance(edges, list) or len(nodes) > 100:
                    raise ValueError("Invalid workflow graph.")
                for key, node in nodes.items():
                    if not str(key).isdigit() or node.get("type") not in set(PORTS)-{'Fill missing'}:
                        raise ValueError("Unavailable workflow node.")
                    position = node.get("position")
                    if not isinstance(position, list) or len(position) != 2 or not all(isinstance(v, (float, int)) and abs(v) <= 10000 for v in position):
                        raise ValueError("Invalid node position.")
                for a, b in edges:
                    if a not in nodes or b not in nodes or a == b or PORTS[nodes[a]["type"]][1] != PORTS[nodes[b]["type"]][0]:
                        raise ValueError("Incompatible connection.")
                graph = Graph(nodes, edges)
                controller.canvas.restore(graph)
            elif action == "validate":
                controller.canvas.graph.order()
                self.announce("Workflow validated. Connections and execution order are valid.")
            else:
                raise ValueError("Unknown workspace command.")
            self.publish()
        except Exception as exc:
            logging.exception("Workspace command failed: %s", action)
            self.announce(str(exc), "error")
            self.publish()

    def render_dataset_visual(self):
        previous_figure,previous_chart=self.controller.figure,self.chart
        rasterized=[]
        try:
            self.controller.figure=self.dataset_visual_figure
            if self.dataset_visual_result and self.dataset_visual_result.get('kind')=='scatter':
                for axis in self.dataset_visual_figure.axes:
                    for coll in axis.collections:
                        if not coll.get_rasterized():
                            coll.set_rasterized(True)
                            rasterized.append(coll)
            self.render_chart()
            self.dataset_visual_result['chart']=self.chart
        finally:
            for coll in rasterized:
                coll.set_rasterized(False)
            self.controller.figure,self.chart=previous_figure,previous_chart

    def render_visual_result(self, result):
        previous_figure, previous_chart = self.controller.figure, self.chart
        try:
            self.controller.figure = self.visual_figures[result["id"]]
            self.render_chart()
            result["chart"] = self.chart
        finally:
            self.controller.figure, self.chart = previous_figure, previous_chart

    def render_lab(self):
        previous_figure, previous_chart = self.controller.figure, self.chart
        try:
            self.controller.figure = self.lab_figure
            self.render_chart()
            self.lab_result["chart"] = self.chart
        finally:
            self.controller.figure, self.chart = previous_figure, previous_chart

    def render_chart(self,update_key=False):
        """Theme plotting paper and labels without inverting data colors."""
        from matplotlib.colors import to_rgba
        dark=self.controller.settings.value("referenceTheme","pastel")=="dark"
        paper,ink,edge=("#1a2133","#e9eef9","#46536e") if dark else ("#ffffff","#27334e","#c3ccdd")
        figure=self.controller.figure
        from .chart_style import style_figure
        style_figure(figure,dark=dark)
        if figure._suptitle is not None:figure._suptitle.set_color(ink)
        figure.set_facecolor(paper)
        for axis in figure.axes:
            axis.set_facecolor(paper)
            axis.tick_params(colors=ink)
            for item in [axis.title,axis.xaxis.label,axis.yaxis.label,axis.xaxis.get_offset_text(),axis.yaxis.get_offset_text(),*axis.texts]:
                if item.get_gid()!='correlation-cell-label':item.set_color(ink)
            for spine in axis.spines.values():spine.set_color(edge)
            if axis.get_legend() is not None:
                legend = axis.get_legend()
                legend.get_frame().set_facecolor(paper)
                legend.get_frame().set_edgecolor(edge)
                for text in legend.get_texts():text.set_color(ink)
            for line in axis.get_lines():
                if to_rgba(line.get_color()) in {to_rgba("black"),to_rgba("#e9eef9"),to_rgba("#27334e")}:
                    line.set_color(ink)
                    if line.get_markeredgecolor()!="auto":line.set_markeredgecolor(ink)
        output=io.BytesIO()
        figure.savefig(output,format="svg",bbox_inches="tight",facecolor=paper)
        self.chart="data:image/svg+xml;base64,"+base64.b64encode(output.getvalue()).decode()
        if update_key:self._chart_key=self.controller.dataset.revision_id


class ModernWindow(QMainWindow):
    def __init__(self, directory=None):
        super().__init__()
        self.setWindowTitle("Machine Learning Studio")
        self.setWindowIcon(app_icon())
        self.resize(1460, 940)
        self.setMinimumSize(800, 600)
        self.controller = MainWindow(directory)
        self.bridge = StudioBridge(self.controller, self)
        self.profile = QWebEngineProfile(self)  # off-the-record; no web cookies or disk cache
        self.interceptor = OfflineRequests(self.profile)
        self.profile.setUrlRequestInterceptor(self.interceptor)
        self.view = QWebEngineView(self)
        self.web_page = OfflinePage(self.profile, self.view)
        theme=self.controller.settings.value("referenceTheme","pastel")
        if theme not in {"pastel","contrast","dark"}:theme="pastel"
        self.web_page.setBackgroundColor(QColor({"pastel":"#e9e5f3","dark":"#12151e","contrast":"#f5f6f9"}[theme]))
        self.update_native_theme(theme)
        boot=QWebEngineScript()
        boot.setName("ML Studio appearance")
        boot.setInjectionPoint(QWebEngineScript.InjectionPoint.DocumentCreation)
        boot.setWorldId(QWebEngineScript.ScriptWorldId.MainWorld)
        boot.setRunsOnSubFrames(False)
        boot.setSourceCode("(()=>{const apply=()=>{if(!document.documentElement)return false;document.documentElement.dataset.theme="+json.dumps(theme)+";return true;};if(!apply()){const observer=new MutationObserver(()=>{if(apply())observer.disconnect();});observer.observe(document,{childList:true});}})();")
        self.web_page.scripts().insert(boot)
        self.view.setPage(self.web_page)
        self.channel = QWebChannel(self.web_page)
        self.channel.registerObject("studio", self.bridge)
        self.web_page.setWebChannel(self.channel)
        self.setCentralWidget(self.view)
        if self.layout():
            self.layout().activate()
        self.view.setGeometry(self.contentsRect())
        self.view.setUrl(QUrl.fromLocalFile(str(ASSETS / "index.html")))

    def update_native_theme(self,theme):
        paper,ink,border=("#1a2133","#edf2fc","#46536e") if theme=="dark" else ("#f7f9fc","#24324b","#cbd4e6")
        controls=("#232d43" if theme=="dark" else "#ffffff")
        rules=f"""
        QDialog {{ background: {paper}; }}
        QDialog QWidget {{ color: {ink}; }}
        QDialog QLabel {{ background: transparent; color: {ink}; }}
        QDialog QComboBox, QDialog QLineEdit, QDialog QTextEdit {{ background: {controls}; color: {ink}; border: 1px solid {border}; }}
        QComboBox QAbstractItemView {{ background: {controls}; color: {ink}; selection-background-color: #6740ca; selection-color: white; }}
        QDialog QPushButton {{ background: #6740ca; color: white; }}
        """
        QApplication.instance().setStyleSheet(THEME+rules)

    def closeEvent(self, event):
        if self.controller.busy:
            QMessageBox.information(self, "Operation running", "Wait for the current operation to finish before closing.")
            event.ignore()
            return
        self.controller.settings.setValue("modernGeometry", self.saveGeometry())
        self.bridge.close()
        self.controller.close()
        event.accept()
