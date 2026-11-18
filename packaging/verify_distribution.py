"""Verify a real Windows source/frozen launch with Python removed from PATH.

This checks a relocated runtime on the build machine, not a clean Windows VM.
Only processes created by this verifier are stopped.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import uuid


def read_when_ready(path, process, timeout, launcher=False):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.is_file():
            try:
                return json.loads(path.read_text(encoding='utf-8'))
            except json.JSONDecodeError:
                pass  # A file may be observed between open and close.
        if process.poll() is not None and not (launcher and process.returncode == 0):
            raise RuntimeError(f'Application exited with {process.returncode} before {path.name}.')
        time.sleep(.1)
    raise TimeoutError(f'No {path.name} within {timeout} seconds.')


def verify(executable, output, frozen, timeout=120):
    executable, output = Path(executable).resolve(), Path(output).resolve()
    if not executable.is_file():
        raise ValueError('Choose an existing MLStudio.exe.')
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ['ready.json', 'activation.json', 'animation.json']):
        raise ValueError('Use a fresh acceptance directory to avoid stale evidence.')
    environment = os.environ.copy()
    for name in ['PYTHONHOME', 'PYTHONPATH', 'VIRTUAL_ENV', 'QT_PLUGIN_PATH', 'QT_QPA_PLATFORM_PLUGIN_PATH']:
        environment.pop(name, None)
    windows = Path(os.environ['SystemRoot'])
    environment['PATH'] = str(windows / 'System32') + os.pathsep + str(windows)
    environment['MLSTUDIO_TEST_INSTANCE'] = '-' + uuid.uuid4().hex
    environment['MLSTUDIO_HOME'] = str(output / 'storage')
    environment['MLSTUDIO_STARTUP_EVIDENCE'] = str(output)
    environment['MLSTUDIO_SPLASH_EVIDENCE'] = str(output)
    process = None
    try:
        started = time.monotonic()
        process = subprocess.Popen([str(executable)], cwd=output, env=environment,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
        ready = read_when_ready(output / 'ready.json', process, timeout, launcher=not frozen)
        animation = read_when_ready(output / 'animation.json', process, timeout, launcher=not frozen)
        assert ready['splash_closed_at_ready'], 'Splash still covers the usable IDE.'
        assert ready['main_window_maximized'] and not ready['main_window_minimized'], (
            f"Workspace was not revealed maximized: {ready.get('main_window_size')}"
        )
        assert animation['frames'] > 10, 'Animated helper did not render its frames.'
        assert ready['frozen'] == frozen
        if frozen:
            assert Path(ready['executable']).resolve() == executable
            internal = executable.parent / '_internal'
            assert all(Path(path).resolve().is_relative_to(internal) for path in ready['module_paths'].values()), ready
        second = subprocess.Popen([str(executable)], cwd=output, env=environment,
                                  creationflags=subprocess.CREATE_NO_WINDOW)
        second.wait(timeout=30)
        assert second.returncode == 0
        activated = read_when_ready(output / 'activation.json', process, 30, launcher=not frozen)
        assert activated['pid'] == ready['pid'], 'Second launch did not focus the original process.'
        result = {'passed': True, 'frozen': frozen, 'runtime': str(executable),
            'startup_seconds': round(ready['seconds_after_splash'], 2),
            'main_window_maximized': ready['main_window_maximized'],
            'main_window_size': ready['main_window_size'],
            'splash_frames': animation['frames'], 'splash_closed_before_reveal': True,
            'second_launch_activated_same_process': True, 'python_removed_from_path': True,
            'bundled_module_paths': ready['module_paths'] if frozen else None,
            'scope': 'Build-machine relocated runtime with sanitized PATH; not clean-machine or physical-disconnection acceptance.'}
        (output / 'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(json.dumps(result), flush=True)
        return result
    finally:
        # The launched source shim can exit before its owned Python child. Read
        # only this run's isolated evidence; never enumerate/kill other IDEs.
        ready_file = output / 'ready.json'
        if ready_file.is_file():
            pid = json.loads(ready_file.read_text(encoding='utf-8'))['pid']
            subprocess.run(['taskkill', '/PID', str(pid), '/T', '/F'], capture_output=True)
        if process is not None and process.poll() is None:
            subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'], capture_output=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--executable', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--frozen', action='store_true')
    parser.add_argument('--timeout', type=int, default=120)
    args = parser.parse_args()
    verify(args.executable, args.output, args.frozen, args.timeout)
