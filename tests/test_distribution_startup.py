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

    editable = {'n_neighbors', 'max_depth', 'n_estimators', 'C', 'alpha', 'l1_ratio'}
    for name, estimator in ALGORITHMS.items():
        overrides = model_parameters(name)
        defaults = estimator().get_params()
        expected = {key: defaults[key] for key in editable & defaults.keys()}
        if 'max_iter' in overrides:
            expected.pop('l1_ratio', None)
            expected.update({key: overrides[key] for key in ('max_iter', 'hidden_layer_sizes')
                             if key in overrides})
        if name in {'Random Forest', 'Random Forest Regressor'}:
            expected.update({key: defaults[key] for key in ('min_samples_split', 'min_samples_leaf')})
        assert {key: spec['default'] for key, spec in parameter_specs(name).items()} == expected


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
