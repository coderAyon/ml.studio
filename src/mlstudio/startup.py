"""Show launch feedback before ML imports and forward repeat launches to one window."""
import hashlib
import os
import sys
import time
import subprocess
from pathlib import Path
from PySide6.QtCore import Qt, QTimer
from PySide6.QtNetwork import QLocalServer,QLocalSocket
from PySide6.QtWidgets import QApplication
from .branding import app_icon, set_windows_app_user_model_id


def splash_command(root, channel):
    """A frozen EXE must re-enter its bundled helper, not execute a loose .py file."""
    arguments = ['--launch-splash', '--splash-channel', channel]
    if getattr(sys, 'frozen', False):
        return [sys.executable, *arguments]
    return [sys.executable, str(Path(root) / 'main.py'), *arguments]


def run_helper(arguments):
    if not arguments or arguments[0] != '--launch-splash':
        return False
    if (len(arguments) != 3 or arguments[1] != '--splash-channel'
            or not isinstance(arguments[2], str) or not arguments[2]):
        raise ValueError('The launch helper requires a private splash channel.')
    from .launch_splash import main
    main(channel=arguments[2])
    return True


def splash_message(app, message):
    process = getattr(app, 'mlstudio_splash', None)
    if process and process.poll() is None:
        if hasattr(app, 'mlstudio_splash_messages'):
            client = getattr(app, 'mlstudio_splash_socket', None)
            if client and client.state() == QLocalSocket.LocalSocketState.ConnectedState:
                client.write((message + '\n').encode('utf-8'))
                client.flush()
            else:
                app.mlstudio_splash_messages.append(message)
            return
        try:
            process.stdin.write(message + '\n')
            process.stdin.flush()
        except (BrokenPipeError, OSError):
            pass


def close_splash_if_running(app):
    process = getattr(app, 'mlstudio_splash', None)
    if process is None or process.poll() is not None:
        return
    splash_message(app, 'close')
    # The child owns the fade. This is only a recovery path if it misses IPC.
    QTimer.singleShot(350, lambda: process.terminate() if process.poll() is None else None)


def reveal_main_window(window):
    """Bring the workspace back from a saved minimized state and maximize it."""
    state = window.windowState()
    state = (state & ~Qt.WindowState.WindowMinimized) | Qt.WindowState.WindowMaximized
    window.setWindowState(state)
    window.showMaximized()
    window.raise_()
    window.activateWindow()


def reveal_after_splash(app, window, *, record=True):
    reveal = QTimer(window)
    reveal.setInterval(40)

    def show_when_closed():
        process = getattr(app, 'mlstudio_splash', None)
        if process is not None and process.poll() is None:
            return
        reveal.stop()
        reveal_main_window(window)
        if record:
            record_ready(app)

    reveal.timeout.connect(show_when_closed)
    app.mlstudio_reveal_timer = reveal
    reveal.start()
    show_when_closed()
    return reveal


def bootstrap(root):
    # Set Windows taskbar identity before QApplication starts.
    set_windows_app_user_model_id()
    if QApplication.instance() is None:QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
    app=QApplication.instance() or QApplication(sys.argv)
    app.setWindowIcon(app_icon())
    name='MLStudio-'+hashlib.sha256(str(Path(root).resolve()).lower().encode()).hexdigest()[:20]+os.environ.get('MLSTUDIO_TEST_INSTANCE','')
    socket=QLocalSocket();socket.connectToServer(name)
    if socket.waitForConnected(250):
        socket.write(b'activate');socket.waitForBytesWritten(500);socket.disconnectFromServer();return None
    server=QLocalServer(app);server.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)
    if not server.listen(name):
        socket.connectToServer(name)
        if socket.waitForConnected(1000):socket.write(b'activate');socket.waitForBytesWritten(500)
        return None
    # Windowed frozen Python has no sys.stdin. A private Qt local socket keeps
    # this helper independent of console handles and alive during ML imports.
    from uuid import uuid4
    channel = name + '-splash-' + uuid4().hex
    splash_server = QLocalServer(app)
    splash_server.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)
    if not splash_server.listen(channel):
        raise RuntimeError('Could not open the private launch channel.')
    app.mlstudio_splash_messages = []
    app.mlstudio_splash_socket = None
    def attach_splash():
        client = splash_server.nextPendingConnection()
        app.mlstudio_splash_socket = client
        splash_server.close()
        for message in app.mlstudio_splash_messages:
            client.write((message + '\n').encode('utf-8'))
        app.mlstudio_splash_messages.clear()
        client.flush()
    splash_server.newConnection.connect(attach_splash)
    app.mlstudio_splash_server = splash_server
    options = {'creationflags': subprocess.CREATE_NO_WINDOW} if sys.platform == 'win32' else {}
    splash = subprocess.Popen(splash_command(root, channel), stdin=subprocess.DEVNULL,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **options)
    app.mlstudio_splash = splash
    app.aboutToQuit.connect(lambda: splash_message(app, 'close'))
    def activate():
        while server.hasPendingConnections():
            client=server.nextPendingConnection();client.disconnectFromServer();client.deleteLater()
        windows=[w for w in app.topLevelWidgets() if w.objectName()=='MLStudioMain']
        if windows:
            reveal_main_window(windows[0])
        else:splash_message(app, 'activate')
        directory=os.environ.get('MLSTUDIO_STARTUP_EVIDENCE')
        if directory:
            import json
            path=Path(directory);path.mkdir(parents=True,exist_ok=True)
            (path/'activation.json').write_text(json.dumps({'pid':os.getpid(),'activated':True}))
    server.newConnection.connect(activate)
    app.mlstudio_server=server;app.mlstudio_splash=splash;app.mlstudio_started=time.perf_counter()
    splash_message(app, 'stage:Starting ML Studio')
    return app


def ready(window):
    app=QApplication.instance();window.setObjectName('MLStudioMain')
    splash = getattr(app, 'mlstudio_splash', None)
    if splash is not None and splash.poll() is None:
        # Do not reveal the IDE behind its launch cover.
        window.hide()
    splash_message(app, 'stage:Preparing your workspace')
    # Wait for the actual first UI render, including its local WebChannel data.
    timer = QTimer(window)
    timer.setInterval(250)
    app.mlstudio_ready_timer = timer
    query_pending = [False]

    def reveal_on_timeout():
        timer.stop()
        splash_message(app, 'stage:Taking longer than usual · opening your workspace')
        close_splash_if_running(app)
        reveal_after_splash(app, window, record=False)

    deadline = QTimer(window)
    deadline.setSingleShot(True)
    deadline.timeout.connect(reveal_on_timeout)
    app.mlstudio_ready_deadline = deadline
    deadline.start(45000)

    def check():
        if query_pending[0]:return
        query_pending[0] = True
        window.view.page().runJavaScript("document.body?.dataset.ready === 'true'", loaded)
    def loaded(ok):
        query_pending[0] = False
        if not timer.isActive():return
        if ok:
            timer.stop()
            deadline.stop()
            app.mlstudio_page_ready_at = time.perf_counter()
            splash_message(app, 'ready')
            # The helper closes with a short fade as soon as it has received
            # readiness. Keep a delayed recovery in case its IPC loop stalls.
            QTimer.singleShot(2500, lambda: close_splash_if_running(app))
            reveal_after_splash(app, window)
    timer.timeout.connect(check)
    timer.start()


def record_ready(app):
    directory=os.environ.get('MLSTUDIO_STARTUP_EVIDENCE')
    if directory:
        import json
        path=Path(directory);path.mkdir(parents=True,exist_ok=True)
        splash = getattr(app, 'mlstudio_splash', None)
        windows=[window for window in app.topLevelWidgets() if window.objectName()=='MLStudioMain']
        window=windows[0] if windows else None
        (path/'ready.json').write_text(json.dumps({
            'pid': os.getpid(), 'splash_pid': splash.pid if splash else None,
            'splash_closed_at_ready': splash is None or splash.poll() is not None,
            'main_window_maximized': bool(window and window.isMaximized()),
            'main_window_minimized': bool(window and window.isMinimized()),
            'main_window_size': [window.width(), window.height()] if window else None,
            'seconds_after_splash': time.perf_counter()-app.mlstudio_started,
            'page_ready_seconds': (getattr(app, 'mlstudio_page_ready_at', None)-app.mlstudio_started
                                   if getattr(app, 'mlstudio_page_ready_at', None) is not None else None),
            'frozen': bool(getattr(sys, 'frozen', False)), 'executable': sys.executable,
            'module_paths': {name: str(getattr(sys.modules.get(name), '__file__', ''))
                             for name in ['mlstudio', 'numpy', 'pandas', 'sklearn', 'PySide6']}
        }))
