"""Host the installed desktop workbenches on demand using Qt's foreign window container."""
import ctypes
from contextlib import contextmanager
from ctypes import wintypes
import os
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

from PySide6.QtCore import QObject, Qt, QTimer
from PySide6.QtGui import QWindow
from PySide6.QtWidgets import (QFileDialog, QHBoxLayout, QLabel, QPushButton,
                               QStackedWidget, QVBoxLayout, QWidget)

from .toolkit_runtime import TOOLS, find_installation, launch_spec, snapshot_dataset


@contextmanager
def external_dll_search():
    """Keep a frozen Qt runtime out of the child loader's DLL search path."""
    bundle = getattr(sys, "_MEIPASS", None)
    if not bundle:
        yield
        return
    set_directory = ctypes.WinDLL("kernel32", use_last_error=True).SetDllDirectoryW
    set_directory.argtypes = [wintypes.LPCWSTR]
    set_directory.restype = wintypes.BOOL
    if not set_directory(None):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        yield
    finally:
        set_directory(str(bundle))


class Windows:
    """Only accept top-level windows belonging to the particular process we started."""
    def __init__(self):
        api = ctypes.WinDLL("user32", use_last_error=True)
        self.callback = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        signatures = {
            "EnumWindows": ([self.callback, wintypes.LPARAM], wintypes.BOOL),
            "GetWindowThreadProcessId": ([wintypes.HWND, ctypes.POINTER(wintypes.DWORD)], wintypes.DWORD),
            "IsWindowVisible": ([wintypes.HWND], wintypes.BOOL),
            "IsWindow": ([wintypes.HWND], wintypes.BOOL),
            "GetWindowTextW": ([wintypes.HWND, wintypes.LPWSTR, ctypes.c_int], ctypes.c_int),
            "GetClassNameW": ([wintypes.HWND, wintypes.LPWSTR, ctypes.c_int], ctypes.c_int),
            "PostMessageW": ([wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM], wintypes.BOOL),
            "IsChild": ([wintypes.HWND, wintypes.HWND], wintypes.BOOL),
        }
        for name, (args, result) in signatures.items():
            fn = getattr(api, name)
            fn.argtypes, fn.restype = args, result
        self.api = api

    def owned(self, hwnd, pid):
        found = wintypes.DWORD()
        self.api.GetWindowThreadProcessId(hwnd, ctypes.byref(found))
        return found.value == pid

    def main_window(self, pid, tool):
        matches = []
        tokens = {"explorer": "explorer", "experimenter": "experiment",
                  "knowledgeflow": "knowledgeflow", "workbench": "workbench",
                  "chooser": "chooser", "canvas": "orange"}

        @self.callback
        def visit(hwnd, _):
            if self.api.IsWindowVisible(hwnd) and self.owned(hwnd, pid):
                name, kind = ctypes.create_unicode_buffer(512), ctypes.create_unicode_buffer(128)
                self.api.GetWindowTextW(hwnd, name, len(name))
                self.api.GetClassNameW(hwnd, kind, len(kind))
                is_main = kind.value.startswith("Qt") if tool == "canvas" else kind.value == "SunAwtFrame"
                title = "".join(name.value.casefold().split())
                if is_main and tokens[tool] in title:
                    matches.append(hwnd)
            return not matches

        self.api.EnumWindows(visit, 0)
        return matches[0] if matches else None


class ToolSession(QWidget):
    def __init__(self, host, tool, installation, snapshot, log):
        super().__init__()
        self.host, self.tool, self.log = host, tool, log
        self.process = self.wrapper = self.hwnd = None
        self.started = time.monotonic()
        self.slow_launch = False
        self.status = "starting"
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        bar = QHBoxLayout()
        back = QPushButton("←  ML Studio")
        back.clicked.connect(host.back)
        bar.addWidget(back)
        bar.addWidget(QLabel(TOOLS[tool][1]))
        bar.addStretch()
        self.close_button = QPushButton("Close tool")
        self.close_button.setEnabled(False)
        self.close_button.clicked.connect(self.request_close)
        bar.addWidget(self.close_button)
        self.separate = QPushButton("Continue in a separate window")
        self.separate.hide()
        self.separate.clicked.connect(lambda: host.remove(tool))
        bar.addWidget(self.separate)
        bar.setContentsMargins(8, 3, 8, 3)
        layout.addLayout(bar)
        self.message = QLabel("Opening " + TOOLS[tool][1] + "…")
        self.message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.message, 1)
        argv, env = launch_spec(installation, tool, snapshot)
        with log.open("wb") as output, external_dll_search():
            self.process = subprocess.Popen(argv, cwd=log.parent.parent, env=env, stdin=subprocess.DEVNULL,
                                            stdout=output, stderr=subprocess.STDOUT,
                                            creationflags=subprocess.CREATE_NO_WINDOW)

    def request_close(self):
        if self.hwnd and self.host.windows.owned(self.hwnd, self.process.pid):
            # The external application retains control of its save/cancel prompts.
            self.host.windows.api.PostMessageW(self.hwnd, 0x0010, 0, 0)

    def attach(self, hwnd):
        self.hwnd = hwnd
        self.wrapper = QWindow.fromWinId(hwnd)
        if self.wrapper is None:
            return False
        container = QWidget.createWindowContainer(self.wrapper, self)
        container.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.message.hide()
        self.layout().addWidget(container, 1)
        container.show()
        self.close_button.setEnabled(True)
        self.separate.hide()
        self.status = "open"
        return True

    def release(self):
        if self.wrapper is not None and self.host.windows.owned(self.hwnd, self.process.pid):
            self.wrapper.setParent(None)
            self.wrapper.show()
        self.wrapper = None


class ToolkitHost(QObject):
    def __init__(self, bridge):
        super().__init__(bridge)
        self.bridge = bridge
        self.stack = self.windows = None
        self.installations, self.sessions = {}, {}
        self.timer = QTimer(self)
        self.timer.setInterval(250)
        self.timer.timeout.connect(self.poll)
        self.discover()

    def discover(self):
        settings = self.bridge.controller.settings
        for engine in ("weka", "orange"):
            root = settings.value("workbenches/" + engine, "")
            located = find_installation(engine, [root]) if root else None
            self.installations[engine] = located or (find_installation(engine) if os.name == "nt" else None)

    def state(self):
        return {"supported": os.name == "nt", "installations": {
            engine: {"root": str(i.root), "version": i.version} if i else None
            for engine, i in self.installations.items()},
            "sessions": {key: session.status for key, session in self.sessions.items()}}

    def command(self, action, data):
        if os.name != "nt":
            raise ValueError("Installed workbench hosting requires Windows.")
        if action == "toolkits_locate":
            engine = data.get("engine")
            if engine not in self.installations:
                raise ValueError("Choose Weka or Orange.")
            folder = QFileDialog.getExistingDirectory(self.bridge.parent(), "Select the installed " + engine + " folder")
            if not folder:
                return
            installation = find_installation(engine, [folder])
            if not installation:
                raise ValueError("This folder does not contain the selected workbench and its runtime.")
            self.bridge.controller.settings.setValue("workbenches/" + engine, str(installation.root))
            self.installations[engine] = installation
            return
        tool = data.get("tool")
        if action != "toolkits_open" or tool not in TOOLS:
            raise ValueError("Choose a supported workbench tool.")
        if tool in self.sessions:
            self.stack.setCurrentWidget(self.sessions[tool])
            return
        engine = TOOLS[tool][0]
        installation = self.installations.get(engine)
        if not installation:
            raise ValueError("Locate the installed " + engine + " folder first.")
        controller = self.bridge.controller
        if not data.get("with_data", False):
            self.start(tool, installation)
            return
        if not TOOLS[tool][3] or controller.dataset is None:
            raise ValueError("This tool needs an active dataset or an empty launch.")
        from .training import REGRESSION
        dataset = controller.dataset
        frame, revision = dataset.current_view, dataset.revision_id
        name = Path(controller.source).name
        target = data.get("target", controller.target.currentText() or None)
        if target is not None and (not isinstance(target, str) or target not in frame):
            raise ValueError("Select an outcome from the current dataset.")
        default_task = "regression" if controller.algorithm.currentText() in REGRESSION else "classification"
        task = data.get("task", default_task)
        folder = controller.directory/"workbench-data"

        def ready(path):
            if controller.dataset is not dataset or dataset.revision_id != revision:
                raise ValueError("The active dataset changed. Open the workbench again to send its current version.")
            self.start(tool, installation, path)
            self.bridge.publish()

        controller.background(lambda: snapshot_dataset(frame, folder, name, engine, target, task),
                              ready, "Preparing a dataset copy for " + TOOLS[tool][1] + "…")

    def start(self, tool, installation, snapshot=None):
        if self.stack is None:
            window = self.bridge.parent()
            current = window.takeCentralWidget()
            self.stack = QStackedWidget(window)
            self.stack.addWidget(current)
            window.setCentralWidget(self.stack)
            self.windows = Windows()
        logs = self.bridge.controller.directory/"workbench-logs"
        logs.mkdir(parents=True, exist_ok=True)
        session = ToolSession(self, tool, installation, snapshot, logs/(tool + "-" + uuid4().hex + ".log"))
        self.sessions[tool] = session
        self.stack.addWidget(session)
        self.stack.setCurrentWidget(session)
        self.timer.start(250)

    def back(self):
        self.stack.setCurrentIndex(0)
        self.bridge.publish()

    def poll(self):
        for tool, session in list(self.sessions.items()):
            code = session.process.poll()
            if code is not None or session.hwnd and not self.windows.owned(session.hwnd, session.process.pid):
                if code not in (None, 0) or session.status == "starting":
                    self.bridge.announce(f"{TOOLS[tool][1]} closed during launch. See {session.log}", "error")
                self.remove(tool)
            elif session.status == "starting":
                hwnd = self.windows.main_window(session.process.pid, tool)
                if hwnd and session.attach(hwnd):
                    self.bridge.publish()
                elif not session.slow_launch and time.monotonic() - session.started > 30:
                    session.slow_launch = True
                    session.message.setText(f"Waiting for {TOOLS[tool][1]} to open. You can return to ML Studio while it starts.")
                    session.separate.show()
        if not self.sessions:
            self.timer.stop()
        elif all(session.status == "open" for session in self.sessions.values()):
            self.timer.setInterval(1000)

    def remove(self, tool):
        session = self.sessions.pop(tool)
        if self.stack.currentWidget() is session:
            self.stack.setCurrentIndex(0)
        session.release()
        self.stack.removeWidget(session)
        session.deleteLater()
        self.bridge.publish()

    def close(self):
        # Return live work to its native desktop window when ML Studio exits.
        self.timer.stop()
        for session in self.sessions.values():
            session.release()
