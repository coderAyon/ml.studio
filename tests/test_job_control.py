import time
from threading import Event

from PySide6.QtWidgets import QApplication

from mlstudio.app import MainWindow


def test_cancelled_job_does_not_publish_a_result_and_next_job_can_run(tmp_path):
    from mlstudio.jobs import checkpoint

    app = QApplication.instance() or QApplication([])
    window = MainWindow(tmp_path)
    started = Event()
    resume = Event()
    completed = []

    def work():
        started.set()
        resume.wait(3)
        checkpoint()
        return 'stale result'

    def until(condition):
        deadline = time.monotonic() + 5
        while not condition() and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(.005)
        assert condition()

    try:
        window.background(work, completed.append, 'Test task')
        until(started.is_set)
        window.cancel_background()
        resume.set()
        until(lambda: not window.busy)
        assert completed == []
        assert 'cancel' in window.statusBar().currentMessage().lower()
        window.background(lambda: 'next result', completed.append, 'Next task')
        until(lambda: not window.busy)
        assert completed == ['next result']
    finally:
        resume.set()
        window.pool.waitForDone(3000)
        app.processEvents()
        window.close()
