"""A lightweight, independently animated launch window (no ML imports)."""
import math
import json
import os
from pathlib import Path
import queue
import sys
import threading
import time

from PySide6.QtCore import QRect, QRectF, QSettings, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QIcon, QLinearGradient, QPainter, QPen
from PySide6.QtWidgets import QApplication, QWidget


def chart_bar_height(final_height, index, elapsed, reduced_motion=False):
    """Ease in immediately and keep moving until the workspace is ready."""
    if reduced_motion:
        return float(final_height)
    progress = min(1., max(0., (elapsed - index * .065) / .34))
    rise = 1. - (1. - progress) ** 3
    wave = .8 + .2 * math.cos(elapsed * 4.8 - index * 1.05)
    return max(2., final_height * rise * wave)


_SPLASH_COLORS = {
    'pastel': ('#fcf9ff', '#eee5fe', '#c9b7ec', '#281c3b', '#554369', '#6c45c8', '#ad91e7'),
    'dark': ('#292036', '#1d1828', '#604882', '#f4eafd', '#c6bada', '#b99aff', '#7757ad'),
    'contrast': ('#ffffff', '#ffffff', '#3f255c', '#1c1228', '#38244d', '#482696', '#6d4ead'),
}


class LaunchSplash(QWidget):
    def __init__(self, reduced_motion=False, theme='pastel'):
        super().__init__()
        self.setWindowTitle('ML Studio')
        self.setWindowFlags(Qt.WindowType.SplashScreen | Qt.WindowType.FramelessWindowHint
                            | Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setFixedSize(368, 228)
        screen = QApplication.primaryScreen().availableGeometry()
        self.move(screen.center() - self.rect().center())
        self.started = time.monotonic()
        self.stage = 'Opening your workspace'
        self.frames = 0
        self.reduced_motion = reduced_motion
        self.closing = None
        self.ready_received = None
        self.minimum_visible_seconds = .28
        self.messages = queue.Queue()
        self.colors = _SPLASH_COLORS.get(theme, _SPLASH_COLORS['pastel'])
        self.mark = QIcon(str(Path(__file__).parent / 'assets' / 'app.ico'))
        self.title_font = QFont('Segoe UI')
        self.title_font.setPixelSize(29)
        self.title_font.setWeight(QFont.Weight.DemiBold)
        self.status_font = QFont('Segoe UI')
        self.status_font.setPixelSize(13)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(33)

    def tick(self):
        while not self.messages.empty():
            message = self.messages.get_nowait()
            if message == 'ready':
                self.stage = 'Your workspace is ready'
                if self.ready_received is None:
                    self.ready_received = time.monotonic()
            elif message == 'close':
                QApplication.quit()
                return
            elif message == 'activate':
                self.raise_()
            elif message.startswith('stage:'):
                self.stage = message[6:]
        now = time.monotonic()
        if (self.ready_received is not None and self.closing is None
                and now - self.started >= self.minimum_visible_seconds):
            self.closing = now
        if self.closing is not None:
            opacity = max(0., 1. - (now - self.closing) / .13)
            if not opacity or self.reduced_motion:
                QApplication.quit()
                return
            self.setWindowOpacity(opacity)
        self.frames += 1
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        fill, shade, border, ink, muted, accent, accent_soft = map(QColor, self.colors)
        painter.setPen(Qt.PenStyle.NoPen)
        for inset in range(7):
            painter.setBrush(QColor(33, 16, 54, 4 + inset))
            painter.drawRoundedRect(QRectF(4+inset, 5+inset, 360-2*inset, 220-2*inset), 16, 16)
        gradient = QLinearGradient(12, 10, 354, 218)
        gradient.setColorAt(0, fill)
        gradient.setColorAt(1, shade)
        painter.setPen(QPen(border, 1))
        painter.setBrush(gradient)
        painter.drawRoundedRect(QRectF(9, 8, 350, 211), 14, 14)

        painter.setBrush(Qt.BrushStyle.NoBrush)
        for radius, alpha in [(47, .25), (38, .38)]:
            line = QColor(accent_soft)
            line.setAlphaF(alpha)
            painter.setPen(QPen(line, 1))
            painter.drawRoundedRect(QRectF(184-radius, 69-radius, radius*2, radius*2), 15, 15)
        self.mark.paint(painter, QRect(153, 38, 62, 62))
        painter.setFont(self.title_font)
        painter.setPen(ink)
        painter.drawText(QRectF(17, 111, 334, 37), Qt.AlignmentFlag.AlignCenter, 'ML Studio')
        painter.setFont(self.status_font)
        painter.setPen(muted)
        painter.drawText(QRectF(17, 150, 334, 26), Qt.AlignmentFlag.AlignCenter, self.stage)

        elapsed = time.monotonic() - self.started
        painter.setPen(Qt.PenStyle.NoPen)
        for index, final in enumerate((8, 13, 19, 13, 8)):
            height = chart_bar_height(final, index, elapsed, self.reduced_motion)
            painter.setBrush(accent if index == 2 else accent_soft)
            painter.drawRoundedRect(QRectF(162 + index*9, 201-height, 6, height), 2, 2)
        painter.end()


def main(channel=None):
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(True)
    reduced = False
    if sys.platform == 'win32':
        import ctypes
        enabled = ctypes.c_int(1)
        if ctypes.windll.user32.SystemParametersInfoW(0x1042, 0, ctypes.byref(enabled), 0):
            reduced = not enabled.value
    settings = QSettings("MLStudio", "MLStudio")
    reduced = reduced or settings.value("referenceReduceMotion", False, type=bool)
    splash = LaunchSplash(reduced, settings.value("referenceTheme", "pastel"))
    evidence = os.environ.get('MLSTUDIO_SPLASH_EVIDENCE')
    if evidence:
        destination = Path(evidence)
        destination.mkdir(parents=True, exist_ok=True)
        QTimer.singleShot(450, lambda: splash.grab().save(str(destination / 'launch-first.png')))
        def capture():
            if (destination / 'animation.json').exists():
                return
            splash.grab().save(str(destination / 'launch-animated.png'))
            (destination / 'animation.json').write_text(json.dumps({
                'pid': os.getpid(), 'frames': splash.frames,
                'reduced_motion': reduced, 'elapsed_seconds': round(time.monotonic()-splash.started, 2),
                'splash_size': [splash.width(), splash.height()]
            }))
        QTimer.singleShot(3200, capture)
        app.aboutToQuit.connect(capture)

    if channel:
        from PySide6.QtNetwork import QLocalSocket
        connection = QLocalSocket(app)
        buffer = bytearray()
        def receive():
            buffer.extend(bytes(connection.readAll()))
            while b'\n' in buffer:
                line, _, rest = buffer.partition(b'\n')
                buffer[:] = rest
                splash.messages.put(line.decode('utf-8', errors='replace').strip())
        connection.connected.connect(receive)
        connection.readyRead.connect(receive)
        connection.disconnected.connect(lambda: splash.messages.put('close'))
        connection.connectToServer(channel)
    else:
        def read_commands():
            try:
                for line in sys.stdin:
                    splash.messages.put(line.strip())
            finally:
                # Source-only animation checks also exercise pipe owner exit.
                splash.messages.put('close')
        threading.Thread(target=read_commands, daemon=True).start()
    splash.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
