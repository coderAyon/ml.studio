"""Frozen startup must dispatch the real helper without Python/script dependencies."""
import sys
import os
import subprocess
from pathlib import Path

import pytest

from mlstudio import startup


def test_empty_workspace_can_publish_without_importing_sklearn(tmp_path):
    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, 'PYTHONPATH': str(root / 'src'), 'QT_QPA_PLATFORM': 'offscreen'}
    program = """
import sys
from PySide6.QtWidgets import QApplication
from mlstudio.desktop import ModernWindow
app = QApplication([])
window = ModernWindow(sys.argv[1])
snapshot = window.bridge.snapshot()
assert 'Linear Regression' in snapshot['algorithms']
assert snapshot['parameter_specs']['KNN']['n_neighbors']['default'] == 5
assert 'sklearn' not in sys.modules, 'Learners were imported before workspace readiness'
window.close()
"""
    result = subprocess.run([sys.executable, '-B', '-c', program, str(tmp_path)],
                            env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


def test_model_setting_defaults_match_the_locked_estimators():
    from mlstudio.model_settings import parameter_specs, model_parameters
    from mlstudio.training import ALGORITHMS

    for name, estimator in ALGORITHMS.items():
        shown = {key: spec['default'] for key, spec in parameter_specs(name).items()}
        default_model = estimator(**model_parameters(name)).get_params()
        assert shown == {key: default_model[key] for key in shown}, name
        configured_model = estimator(**model_parameters(name, shown)).get_params()
        assert configured_model == default_model, name


def test_frozen_splash_command_uses_bundled_entrypoint(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, 'frozen', True, raising=False)
    executable = str(tmp_path / 'ML Studio' / 'MLStudio.exe')
    monkeypatch.setattr(sys, 'executable', executable)
    assert hasattr(startup, 'splash_command'), 'No frozen-safe splash dispatch'
    assert startup.splash_command(tmp_path, 'private-channel') == [
        executable, '--launch-splash', '--splash-channel', 'private-channel']


def test_source_splash_command_uses_same_entrypoint(monkeypatch, tmp_path):
    monkeypatch.delattr(sys, 'frozen', raising=False)
    assert hasattr(startup, 'splash_command'), 'No source/frozen shared helper dispatch'
    assert startup.splash_command(tmp_path, 'private-channel') == [
        sys.executable, str(tmp_path / 'main.py'), '--launch-splash', '--splash-channel', 'private-channel']


def test_splash_entrypoint_dispatches_only_helper(monkeypatch):
    from mlstudio import launch_splash
    calls = []
    monkeypatch.setattr(launch_splash, 'main', lambda channel=None: calls.append(channel))
    assert hasattr(startup, 'run_helper'), 'Helper arguments currently enter the main IDE'
    assert startup.run_helper(['--launch-splash', '--splash-channel', 'private-channel']) is True
    assert calls == ['private-channel']
    assert startup.run_helper([]) is False


@pytest.mark.parametrize('arguments', [
    ['--launch-splash'], ['--launch-splash', '--splash-channel', ''],
    ['--launch-splash', '--splash-channel', 'x', 'unexpected'],
])
def test_incomplete_helper_command_rejected(arguments):
    assert hasattr(startup, 'run_helper'), 'No helper argument validation'
    with pytest.raises(ValueError): startup.run_helper(arguments)


def test_reveal_main_window_restores_minimized_state_and_maximizes():
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QMainWindow

    app = QApplication.instance() or QApplication([])
    window = QMainWindow()
    window.setWindowState(Qt.WindowState.WindowMinimized)
    window.show()

    startup.reveal_main_window(window)
    app.processEvents()

    assert not window.isMinimized()
    assert window.isMaximized()
    window.close()


def test_launch_splash_displays_current_startup_stage():
    from mlstudio.launch_splash import LaunchSplash
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    splash = LaunchSplash(reduced_motion=True)
    splash.messages.put('stage:Loading machine-learning tools')
    splash.tick()
    assert splash.stage == 'Loading machine-learning tools'
    splash.messages.put('ready')
    splash.tick()
    assert splash.stage == 'Your workspace is ready'
    assert splash.ready_received is not None
    splash.timer.stop()
    splash.close()


def test_launch_chart_bars_keep_breathing_until_readiness():
    from mlstudio.launch_splash import chart_bar_height

    early = chart_bar_height(30, 3, 3.0)
    later = chart_bar_height(30, 3, 3.5)
    assert early != later
    assert chart_bar_height(30, 3, 3.0, reduced_motion=True) == 30


@pytest.mark.parametrize('reduced_motion', [False, True])
def test_expanded_launch_splash_paints_motion_only_when_enabled(monkeypatch, reduced_motion):
    import mlstudio.launch_splash as launch_splash
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    now = [10.0]
    monkeypatch.setattr(launch_splash.time, 'monotonic', lambda: now[0])
    splash = launch_splash.LaunchSplash(reduced_motion=reduced_motion, theme='dark')
    splash.timer.stop()
    try:
        screen = app.primaryScreen().availableGeometry()
        assert screen.contains(splash.geometry())
        if screen.width() >= 600 and screen.height() >= 350:
            assert splash.width() >= 520
            assert splash.height() >= 290
        start = splash.grab().toImage()
        now[0] += 1.2
        settled = splash.grab().toImage()
        assert (start == settled) is reduced_motion
    finally:
        splash.close()


def test_splash_waits_for_readiness_but_does_not_add_a_fixed_startup_delay(monkeypatch):
    import mlstudio.launch_splash as launch_splash
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    splash = launch_splash.LaunchSplash(reduced_motion=True)
    clock = [splash.minimum_visible_seconds / 2]
    monkeypatch.setattr(launch_splash.time, 'monotonic', lambda: clock[0])
    splash.started = 0.0
    splash.messages.put('ready')
    splash.tick()
    assert splash.closing is None

    clock[0] = splash.minimum_visible_seconds + 0.01
    splash.tick()
    assert splash.closing == clock[0]
    splash.timer.stop()
    splash.close()


def test_ready_maximizes_before_paint_so_webview_fills_window(tmp_path):
    import subprocess

    root = Path(__file__).resolve().parents[1]
    program = """
import sys
import time as time_mod
from pathlib import Path
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QApplication
from mlstudio import startup
from mlstudio.desktop import ModernWindow

class DummySplash:
    pid = 99999
    alive = True
    def poll(self):
        return None if self.alive else 0
    def terminate(self):
        self.alive = False

if QApplication.instance() is None:
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
app = QApplication.instance() or QApplication([])
app.mlstudio_splash = DummySplash()
app.mlstudio_splash_messages = []
app.mlstudio_started = 0.0
app.mlstudio_startup_phases = {}
win = ModernWindow(Path(sys.argv[1]) / "store")
scr = win.screen() or app.primaryScreen()
if scr:
    win.setGeometry(scr.availableGeometry())
startup.ready(win)

# Immediately maximized while hidden under splash so Chromium never locks to 100x30
assert win.isVisible() and win.isMaximized()
assert app.mlstudio_hidden_for_first_frame is True

def check():
    if getattr(app, "mlstudio_startup_complete", False):
        timer.stop()
        assert app.mlstudio_frame_prepared is True, "First maximized frame did not paint before handoff"
        # Clear dummy splash so finish_handoff completes
        app.mlstudio_splash = None
        verify_deadline = [time_mod.monotonic() + 5.0]
        def poll_pixels():
            try:
                assert win.windowOpacity() == 1.0
                assert win.view.width() == win.width() > 600
                assert win.view.height() == win.height() > 400
                win.view.update()
                img = win.grab().toImage()
                # Sample outside the top-left 100x30 corner to confirm full-window painting
                colors = set()
                for x in range(180, win.width() - 20, max(1, (win.width() - 200) // 16)):
                    for y in range(80, win.height() - 20, max(1, (win.height() - 100) // 12)):
                        colors.add(img.pixel(x, y))
                if len(colors) > 5:
                    pixel_timer.stop()
                    win.close()
                    app.quit()
                elif time_mod.monotonic() >= verify_deadline[0]:
                    pixel_timer.stop()
                    app._error = f"Expected full-window painted UI, found {len(colors)} colors"
                    win.close()
                    app.quit()
            except Exception as exc:
                pixel_timer.stop()
                app._error = repr(exc)
                win.close()
                app.quit()
        pixel_timer = QTimer()
        pixel_timer.setInterval(250)
        pixel_timer.timeout.connect(poll_pixels)
        pixel_timer.start()

timer = QTimer()
timer.setInterval(50)
timer.timeout.connect(check)
timer.start()
QTimer.singleShot(35000, lambda: (setattr(app, "_failed", True), app.quit()))
app.exec()
assert not getattr(app, "_error", None), getattr(app, "_error", None)
assert not getattr(app, "_failed", False), "Startup did not complete in time"
"""
    env = {**os.environ, 'PYTHONPATH': str(root / 'src')}
    if sys.platform == 'win32' and env.get('QT_QPA_PLATFORM') == 'offscreen':
        # Sibling widget tests (e.g. test_ui) set QT_QPA_PLATFORM=offscreen at import time;
        # clear it here so the subprocess paints against the real desktop WebEngine surface.
        env.pop('QT_QPA_PLATFORM', None)
    result = subprocess.run(
        [sys.executable, '-B', '-c', program, str(tmp_path)],
        env=env, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
