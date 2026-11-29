"""Exercise optional installed desktop tools in a real Windows/WebEngine session."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))

from PySide6.QtCore import Qt, QSettings, QEventLoop, QTimer
from PySide6.QtWidgets import QApplication
from sklearn.datasets import load_iris

QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
from mlstudio.analyzer import analyze
from mlstudio.data import DatasetVersions
from mlstudio.desktop import ModernWindow
from mlstudio.toolkit_runtime import TOOLS, launch_spec
from mlstudio.ui_smoke import evaluate, wait_for


ORANGE_WIDGET_PROBE = """
import runpy, sys
adapter, dataset = sys.argv[1:]
sys.argv = ['Orange', '--no-welcome', '--no-splash', '--force-discovery']
StudioCanvas = runpy.run_path(adapter)['StudioCanvas']
from AnyQt.QtCore import QTimer
from Orange.classification import TreeLearner

class Check(StudioCanvas):
    verified = False
    def setup_main_window(self):
        window = super().setup_main_window()
        scheme = window.current_document().scheme()
        assert len(scheme.nodes) == 2 and len(scheme.links) == 1
        def inspect():
            widget = scheme.widget_for_node(scheme.links[0].sink_node)
            if widget.input is None:
                QTimer.singleShot(150, inspect)
                return
            table = widget.input.table
            assert len(table) == 150 and len(table.domain.attributes) == 4
            assert table.domain.class_var.values == ('0', '1', '2')
            assert table.X[0, 0] == 5.1
            assert len(TreeLearner()(table)(table[:3])) == 3
            self.verified = True
            print('Orange widgets discovered:', len(self.registry.widgets()), file=sys.__stdout__, flush=True)
            self.application.quit()
        QTimer.singleShot(100, inspect)
        QTimer.singleShot(30000, self.application.quit)
        return window
check = Check(dataset)
check.run(sys.argv)
assert check.verified, 'File did not deliver the dataset to the Orange Data Table widget.'
"""


def until(predicate, seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if predicate():
            return
        loop = QEventLoop()
        QTimer.singleShot(100, loop.quit)
        loop.exec()
    raise AssertionError("Timed out waiting for the installed workbench.")


def run(directory, selected):
    directory.mkdir(parents=True, exist_ok=True)
    app = QApplication([])
    w = ModernWindow(directory/"storage")
    c, b = w.controller, w.bridge
    c.settings = QSettings(str(directory/"prefs.ini"), QSettings.Format.IniFormat)
    w.resize(1320, 860)
    w.show()
    frame = load_iris(as_frame=True).frame
    source = directory/"acceptance-iris.csv"
    frame.to_csv(source, index=False)
    original = source.read_bytes()
    children, checks = [], []
    js = lambda script: evaluate(w, script + ";true")
    try:
        wait_for(w, "document.body.dataset.ready==='true'")
        c.source, c.dataset, c.issues = str(source), DatasetVersions(frame), analyze(frame)
        c.refresh_data()
        c.target.setCurrentText("target")
        b.publish()
        wait_for(w, "state.dataset?.rows === 150")
        js("navigate('models')")
        for learner in ("SGD Classifier", "Neural Network"):
            value = json.dumps(learner)
            js(f"document.querySelector('#minimal-algorithm').value={value};document.querySelector('#minimal-algorithm').dispatchEvent(new Event('change',{{bubbles:true}}))")
            js("document.querySelector('[data-action=simple_train]').click()")
            wait_for(w, f"state.model?.metadata.algorithm === {value} && !state.busy")
        assert evaluate(w, "['SGD Classifier','Neural Network'].every(a => state.experiments.some(e => e.algorithm === a))")
        checks.append("Two native training runs and retained results")
        js("navigate('workflow');document.querySelector('#wf-search').value='perceptron';document.querySelector('#wf-search').dispatchEvent(new Event('input',{bubbles:true}))")
        assert evaluate(w, "document.querySelectorAll('.wf-library-item:not([hidden])').length === 2")
        assert evaluate(w, "document.querySelector('[data-flow-kind=\"Neural Network Regressor\"]').hidden === false")
        checks.append("Native learner search in Workflow")
        js("document.querySelector('#wf-search').value='J48';document.querySelector('#wf-search').dispatchEvent(new Event('input',{bubbles:true}));document.querySelector('.wf-library-search-status [data-page=toolkits]').click()")
        wait_for(w, "!!document.querySelector('[data-toolkit-open=weka]')")
        checks.append("Unmatched native workflow search opens installed tools")
        js("navigate('advanced');document.querySelector('[data-page=toolkits]').click()")
        wait_for(w, "!!document.querySelector('[data-toolkit-open=weka]')")
        assert evaluate(w, "document.getElementById('breadcrumb-current').textContent") == "Weka & Orange"
        js("document.querySelector('#tool-finder-open').click();let q=document.querySelector('#tool-finder-query');q.value='knowledgeflow';q.dispatchEvent(new Event('input'))")
        assert evaluate(w, "!!document.querySelector('[data-tool-page=toolkits]')")
        js("document.querySelector('#tool-finder-dialog').close()")
        for width in (800, 1320):
            w.resize(width, 860)
            assert evaluate(w, "document.documentElement.scrollWidth <= innerWidth + 1")
        b.toolkits.discover()
        for tool in selected:
            engine, label, _, data = TOOLS[tool]
            assert b.toolkits.installations[engine], f"Install {engine} to run its desktop acceptance."
            if engine == "weka":
                js(f"document.querySelector('[data-toolkit-select=weka]').value='{tool}';document.querySelector('[data-toolkit-select=weka]').dispatchEvent(new Event('change',{{bubbles:true}}))")
            if data:
                js(f"if (!document.querySelector('[data-toolkit-send={engine}]').checked) document.querySelector('[data-toolkit-send={engine}]').click()")
            js(f"document.querySelector('[data-toolkit-open={engine}]').click()")
            host = b.toolkits
            until(lambda: tool in host.sessions, 12)
            session = host.sessions[tool]
            children.append(session.process)
            try:
                until(lambda: session.status == "open" or session.process.poll() is not None, 75)
                assert session.status == "open"
                assert host.windows.api.IsChild(int(w.winId()), session.hwnd)
                host.back()
                wait_for(w, f"document.querySelector('[data-toolkit-open={engine}]').textContent.includes('Resume')")
                js(f"document.querySelector('[data-toolkit-open={engine}]').click()")
                assert host.stack.currentWidget() is session
                checks.append(label)
                print("Embedded, returned and resumed: " + label, flush=True)
            except Exception:
                print("Workbench log: " + str(session.log), flush=True)
                print(session.log.read_bytes()[-2500:].decode(errors="replace"), flush=True)
                raise
            if tool == selected[-1]:
                hwnd, owner = session.hwnd, int(w.winId())
                w.close()
                assert host.windows.owned(hwnd, session.process.pid)
                assert not host.windows.api.IsChild(owner, hwnd) and host.windows.api.IsWindowVisible(hwnd)
                checks.append("Live workbench returned to the desktop on ML Studio exit")
                session.process.terminate()
                until(lambda: session.process.poll() is not None, 10)
                break
            elif tool in {"explorer", "experimenter"}:
                session.request_close()
            else:
                # These disposable acceptance sessions may prompt to save a project.
                session.process.terminate()
            until(lambda: tool not in host.sessions, 10)
        snapshots = directory/"storage/workbench-data"
        if any(TOOLS[k][0] == "weka" and TOOLS[k][3] for k in selected):
            weka = b.toolkits.installations["weka"]
            data = next(snapshots.glob("*/*.arff"))
            args, env = launch_spec(weka, "explorer")
            args[0] = str(weka.executable.with_name("java.exe"))
            output = subprocess.run([*args[:-1], "weka.classifiers.trees.J48", "-t", str(data), "-x", "3"],
                                    env=env, capture_output=True, encoding="utf-8", errors="replace", timeout=60, check=True)
            assert "Correctly Classified Instances" in output.stdout and "150" in output.stdout
            checks.append("Weka J48 cross-validation on ARFF")
        if "canvas" in selected:
            orange = b.toolkits.installations["orange"]
            data = next(snapshots.glob("*/*.tab"))
            args, env = launch_spec(orange, "canvas")
            subprocess.run([*args[:2], "-c", ORANGE_WIDGET_PROBE, args[2], str(data)],
                           env=env, cwd=directory, check=True, timeout=75)
            checks.append("Orange File to Data Table, class schema and Tree predictions on TAB")
        assert source.read_bytes() == original
        print(json.dumps(checks, ensure_ascii=True), flush=True)
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
            child.wait(timeout=10)
        w.close()
        app.processEvents()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("tools", nargs="*")
    args = parser.parse_args()
    run(args.output.resolve(), args.tools or list(TOOLS))
