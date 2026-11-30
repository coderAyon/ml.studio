"""A lightweight, independently animated launch window (no ML imports)."""
import json
import math
import os
from pathlib import Path
import queue
import sys
import threading
import time

from PySide6.QtCore import QPointF, QRect, QRectF, QSettings, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QConicalGradient,
    QFont,
    QIcon,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
)
from PySide6.QtWidgets import QApplication, QWidget


def _clamp01(value):
    return min(1.0, max(0.0, value))


def _ease_out_cubic(progress):
    p = _clamp01(progress)
    return 1.0 - (1.0 - p) ** 3


def _bar_entrance(index, elapsed):
    return _ease_out_cubic((elapsed - index * 0.06) / 0.45)


def chart_bar_height(final_height, index, elapsed, reduced_motion=False):
    """Ease the bars into the chart and keep them moving while the app loads."""
    if reduced_motion:
        return float(final_height)
    rise = 0.16 + 0.84 * _bar_entrance(index, elapsed)
    wave = 0.86 + 0.14 * math.cos(elapsed * 3.6 - index * 0.95)
    return final_height * rise * wave


def _catmull_rom_segments(points, tension=0.45):
    """Return cubic Bezier segments [(p0, c1, c2, p3), ...] passing smoothly through points."""
    segments = []
    count = len(points)
    for i in range(count - 1):
        p_prev = points[i - 1] if i > 0 else points[i]
        p0 = points[i]
        p3 = points[i + 1]
        p_next = points[i + 2] if i + 2 < count else points[i + 1]
        c1 = QPointF(
            p0.x() + (p3.x() - p_prev.x()) * tension / 3.0,
            p0.y() + (p3.y() - p_prev.y()) * tension / 3.0,
        )
        c2 = QPointF(
            p3.x() - (p_next.x() - p0.x()) * tension / 3.0,
            p3.y() - (p_next.y() - p0.y()) * tension / 3.0,
        )
        segments.append((p0, c1, c2, p3))
    return segments


def _eval_bezier(segment, t):
    """Evaluate a cubic Bezier segment at parameter t in [0, 1]."""
    p0, c1, c2, p3 = segment
    u = 1.0 - t
    b0 = u * u * u
    b1 = 3.0 * u * u * t
    b2 = 3.0 * u * t * t
    b3 = t * t * t
    return QPointF(
        b0 * p0.x() + b1 * c1.x() + b2 * c2.x() + b3 * p3.x(),
        b0 * p0.y() + b1 * c1.y() + b2 * c2.y() + b3 * p3.y(),
    )


def _sample_spline(segments, u):
    """Sample a multi-segment spline at normalized position u in [0, 1]."""
    if not segments:
        return QPointF()
    u = _clamp01(u)
    scaled = u * len(segments)
    idx = min(len(segments) - 1, int(scaled))
    local_t = scaled - idx
    if u >= 1.0:
        idx = len(segments) - 1
        local_t = 1.0
    return _eval_bezier(segments[idx], local_t)


_SPLASH_THEMES = {
    'pastel': {
        'bg_top': '#ffffff',
        'bg_bottom': '#f2ecff',
        'card_border': '#ddd2f7',
        'panel_bg': '#fbf9ff',
        'panel_border': '#e3daf8',
        'ink': '#192140',
        'muted': '#6d7394',
        'pill_bg': '#efeafd',
        'pill_ink': '#5c3ec9',
        'accent': '#7456e8',
        'accent_soft': '#a890f9',
        'mint': '#24b893',
        'glow_a': '#9d7dff',
        'glow_b': '#48d3af',
        'shadow': (32, 19, 64),
        'grid': '#dad0f2',
        'track': '#e6dff7',
        'inner_highlight': (255, 255, 255, 190),
    },
    'dark': {
        'bg_top': '#211b33',
        'bg_bottom': '#141122',
        'card_border': '#3e3361',
        'panel_bg': '#191429',
        'panel_border': '#332952',
        'ink': '#f4efff',
        'muted': '#a79ec7',
        'pill_bg': '#2b2245',
        'pill_ink': '#c8b6ff',
        'accent': '#9c82ff',
        'accent_soft': '#6c50cc',
        'mint': '#3ad4ad',
        'glow_a': '#7a5af8',
        'glow_b': '#2bc49d',
        'shadow': (6, 4, 14),
        'grid': '#362c54',
        'track': '#2d2447',
        'inner_highlight': (255, 255, 255, 28),
    },
    'contrast': {
        'bg_top': '#ffffff',
        'bg_bottom': '#f6f4fc',
        'card_border': '#3e2768',
        'panel_bg': '#ffffff',
        'panel_border': '#523882',
        'ink': '#0e162e',
        'muted': '#363f5c',
        'pill_bg': '#ebe4fc',
        'pill_ink': '#3c1f8c',
        'accent': '#4d28b5',
        'accent_soft': '#7959d9',
        'mint': '#138a6d',
        'glow_a': '#7959d9',
        'glow_b': '#138a6d',
        'shadow': (18, 12, 34),
        'grid': '#b6a8d6',
        'track': '#ddd5f0',
        'inner_highlight': (255, 255, 255, 220),
    },
}

_SPLASH_WIDTH, _SPLASH_HEIGHT = 568, 316


class LaunchSplash(QWidget):
    def __init__(self, reduced_motion=False, theme='pastel'):
        super().__init__()
        self.setWindowTitle('Machine Learning Studio')
        self.setWindowFlags(
            Qt.WindowType.SplashScreen
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        screen = QApplication.primaryScreen().availableGeometry()
        scale = min(1.0, (screen.width() - 24) / _SPLASH_WIDTH, (screen.height() - 24) / _SPLASH_HEIGHT)
        self.setFixedSize(max(1, round(_SPLASH_WIDTH * scale)), max(1, round(_SPLASH_HEIGHT * scale)))
        self.move(screen.center() - self.rect().center())
        self.started = time.monotonic()
        self.stage = 'Opening your workspace'
        self.frames = 0
        self.reduced_motion = reduced_motion
        self.closing = None
        self.ready_received = None
        self.minimum_visible_seconds = 0.28
        self.messages = queue.Queue()
        self.theme_name = theme if theme in _SPLASH_THEMES else 'pastel'
        self.palette_colors = _SPLASH_THEMES[self.theme_name]
        self.mark = QIcon(str(Path(__file__).parent / 'assets' / 'app.ico'))

        self.eyebrow_font = QFont('Segoe UI')
        self.eyebrow_font.setPixelSize(10)
        self.eyebrow_font.setWeight(QFont.Weight.DemiBold)
        self.eyebrow_font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.9)

        self.title_font = QFont('Segoe UI')
        self.title_font.setPixelSize(31)
        self.title_font.setWeight(QFont.Weight.Bold)
        self.title_font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, -0.4)

        self.status_font = QFont('Segoe UI')
        self.status_font.setPixelSize(12)
        self.status_font.setWeight(QFont.Weight.Medium)

        self.caption_font = QFont('Segoe UI')
        self.caption_font.setPixelSize(9)
        self.caption_font.setWeight(QFont.Weight.DemiBold)
        self.caption_font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.8)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(16)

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
        if (
            self.ready_received is not None
            and self.closing is None
            and now - self.started >= self.minimum_visible_seconds
        ):
            self.closing = now
        if self.closing is not None:
            opacity = max(0.0, 1.0 - (now - self.closing) / 0.16)
            if not opacity or self.reduced_motion:
                QApplication.quit()
                return
            self.setWindowOpacity(opacity)
        self.frames += 1
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.scale(self.width() / _SPLASH_WIDTH, self.height() / _SPLASH_HEIGHT)

        pal = self.palette_colors
        elapsed = 0.0 if self.reduced_motion else max(0.0, time.monotonic() - self.started)
        entrance = 1.0 if self.reduced_motion else _ease_out_cubic(elapsed / 0.48)
        is_ready = self.ready_received is not None

        # Soft layered drop shadow
        sr, sg, sb = pal['shadow']
        painter.setPen(Qt.PenStyle.NoPen)
        for inset in range(6):
            alpha = 4 + inset * 3
            painter.setBrush(QColor(sr, sg, sb, alpha))
            painter.drawRoundedRect(
                QRectF(4 + inset, 6 + inset, 560 - 2 * inset, 304 - 2 * inset),
                24,
                24,
            )

        # Card body clipped for ambient glows
        card_rect = QRectF(10, 8, 548, 296)
        card_path = QPainterPath()
        card_path.addRoundedRect(card_rect, 22, 22)

        painter.save()
        painter.setClipPath(card_path)

        bg_grad = QLinearGradient(10, 8, 558, 304)
        bg_grad.setColorAt(0.0, QColor(pal['bg_top']))
        bg_grad.setColorAt(1.0, QColor(pal['bg_bottom']))
        painter.fillPath(card_path, bg_grad)

        # Subtle drifting ambient auras inside the card
        drift_x = 0.0 if self.reduced_motion else math.sin(elapsed * 1.1) * 14.0
        drift_y = 0.0 if self.reduced_motion else math.cos(elapsed * 0.9) * 10.0

        aura_a = QRadialGradient(QPointF(465 + drift_x, 58 + drift_y), 210)
        c_a = QColor(pal['glow_a'])
        c_a.setAlphaF(0.14 if self.theme_name != 'dark' else 0.22)
        c_a_zero = QColor(c_a)
        c_a_zero.setAlphaF(0.0)
        aura_a.setColorAt(0.0, c_a)
        aura_a.setColorAt(1.0, c_a_zero)
        painter.fillRect(card_rect, aura_a)

        aura_b = QRadialGradient(QPointF(300 - drift_x * 0.7, 285 - drift_y * 0.6), 190)
        c_b = QColor(pal['glow_b'])
        c_b.setAlphaF(0.11 if self.theme_name != 'dark' else 0.16)
        c_b_zero = QColor(c_b)
        c_b_zero.setAlphaF(0.0)
        aura_b.setColorAt(0.0, c_b)
        aura_b.setColorAt(1.0, c_b_zero)
        painter.fillRect(card_rect, aura_b)

        painter.restore()

        # Crisp card border & subtle top inner highlight
        painter.setPen(QPen(QColor(pal['card_border']), 1.1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(card_rect, 22, 22)

        hr, hg, hb, ha = pal['inner_highlight']
        painter.setPen(QPen(QColor(hr, hg, hb, ha), 1.0))
        painter.drawRoundedRect(card_rect.adjusted(1.0, 1.0, -1.0, -1.0), 21, 21)

        # Left column: brand identity, status pill, and progress shimmer
        self._paint_brand_column(painter, pal, elapsed, entrance, is_ready)

        # Right panel: live ML workspace visualization
        self._paint_canvas(painter, pal, elapsed, entrance, is_ready)

        painter.end()

    def _paint_brand_column(self, painter, pal, elapsed, entrance, is_ready):
        accent = QColor(pal['accent'])
        mint = QColor(pal['mint'])
        ink = QColor(pal['ink'])
        muted = QColor(pal['muted'])

        # Gentle vertical entrance settle for the brand group
        y_shift = 0.0 if self.reduced_motion else (1.0 - entrance) * 6.0
        content_alpha = 0.72 + 0.28 * entrance

        painter.save()
        painter.translate(0.0, y_shift)

        # Breathing radial halo behind app icon
        icon_cx, icon_cy = 132.0, 86.0
        pulse = 0.5 if self.reduced_motion else 0.5 + 0.5 * math.sin(elapsed * 2.6)
        halo_radius = 48.0 + 7.0 * pulse
        halo = QRadialGradient(QPointF(icon_cx, icon_cy), halo_radius)
        halo_inner = QColor(accent)
        halo_inner.setAlphaF((0.20 + 0.12 * pulse) * content_alpha)
        halo_outer = QColor(accent)
        halo_outer.setAlphaF(0.0)
        halo.setColorAt(0.0, halo_inner)
        halo.setColorAt(1.0, halo_outer)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(halo)
        painter.drawEllipse(QPointF(icon_cx, icon_cy), halo_radius, halo_radius)

        # Rotating subtle orbital ring around icon
        ring_rect = QRectF(icon_cx - 39.0, icon_cy - 39.0, 78.0, 78.0)
        ring_grad = QConicalGradient(QPointF(icon_cx, icon_cy), 35.0 if self.reduced_motion else (elapsed * 65.0) % 360.0)
        ring_hi = QColor(mint if is_ready else accent)
        ring_hi.setAlphaF(0.55 * content_alpha)
        ring_lo = QColor(accent)
        ring_lo.setAlphaF(0.08 * content_alpha)
        ring_grad.setColorAt(0.0, ring_lo)
        ring_grad.setColorAt(0.18, ring_hi)
        ring_grad.setColorAt(0.45, ring_lo)
        ring_grad.setColorAt(1.0, ring_lo)
        painter.setPen(QPen(ring_grad, 1.5))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(ring_rect, 20, 20)

        # App icon
        self.mark.paint(painter, QRect(98, 52, 68, 68))

        # Title
        title_color = QColor(ink)
        title_color.setAlphaF(content_alpha)
        painter.setFont(self.title_font)
        painter.setPen(title_color)
        painter.drawText(QRectF(26, 134, 212, 38), Qt.AlignmentFlag.AlignCenter, 'ML Studio')

        # Pill badge: Local Workbench
        pill_rect = QRectF(57, 177, 150, 22)
        pill_bg = QColor(pal['pill_bg'])
        pill_bg.setAlphaF(0.95 * content_alpha)
        painter.setPen(QPen(QColor(pal['panel_border']), 0.8))
        painter.setBrush(pill_bg)
        painter.drawRoundedRect(pill_rect, 11, 11)

        dot_pulse = 1.0 if self.reduced_motion else 0.55 + 0.45 * math.sin(elapsed * 4.0)
        dot_color = QColor(mint)
        dot_color.setAlphaF(0.65 + 0.35 * dot_pulse)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(dot_color)
        painter.drawEllipse(QPointF(71.5, 188.0), 3.1, 3.1)

        pill_ink = QColor(pal['pill_ink'])
        pill_ink.setAlphaF(content_alpha)
        painter.setFont(self.eyebrow_font)
        painter.setPen(pill_ink)
        painter.drawText(QRectF(77, 177, 124, 22), Qt.AlignmentFlag.AlignCenter, 'LOCAL WORKBENCH')

        # Current startup stage text
        status_color = QColor(ink if is_ready else muted)
        status_color.setAlphaF(content_alpha)
        painter.setFont(self.status_font)
        painter.setPen(status_color)
        status = painter.fontMetrics().elidedText(self.stage, Qt.TextElideMode.ElideRight, 212)
        painter.drawText(QRectF(26, 215, 212, 22), Qt.AlignmentFlag.AlignCenter, status)

        # Sleek animated progress track
        track_rect = QRectF(54, 245, 156, 4.5)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(pal['track']))
        painter.drawRoundedRect(track_rect, 2.25, 2.25)

        if self.reduced_motion or is_ready:
            fill_ratio = 1.0 if is_ready else 0.62
            fill_rect = QRectF(track_rect.left(), track_rect.top(), track_rect.width() * fill_ratio, track_rect.height())
            fill_grad = QLinearGradient(fill_rect.left(), 0, fill_rect.right(), 0)
            fill_grad.setColorAt(0.0, accent)
            fill_grad.setColorAt(1.0, mint)
            painter.setBrush(fill_grad)
            painter.drawRoundedRect(fill_rect, 2.25, 2.25)
        else:
            # Smooth looping luminous capsule sweeping across the track
            cycle = (elapsed * 0.72) % 1.0
            capsule_w = 64.0
            travel = track_rect.width() + capsule_w
            cx = track_rect.left() - capsule_w + travel * cycle
            visible_left = max(track_rect.left(), cx)
            visible_right = min(track_rect.right(), cx + capsule_w)
            if visible_right > visible_left:
                cap_rect = QRectF(visible_left, track_rect.top(), visible_right - visible_left, track_rect.height())
                cap_grad = QLinearGradient(cx, 0, cx + capsule_w, 0)
                c_edge = QColor(accent)
                c_edge.setAlphaF(0.25)
                c_mid = QColor(mint)
                cap_grad.setColorAt(0.0, c_edge)
                cap_grad.setColorAt(0.55, accent)
                cap_grad.setColorAt(1.0, c_mid)
                painter.setBrush(cap_grad)
                painter.drawRoundedRect(cap_rect, 2.25, 2.25)

        painter.restore()

    def _paint_canvas(self, painter, pal, elapsed, entrance, is_ready):
        panel_rect = QRectF(252, 32, 282, 248)
        panel_bg = QColor(pal['panel_bg'])
        panel_bg.setAlphaF(0.76 if self.theme_name != 'dark' else 0.82)
        panel_border = QColor(pal['panel_border'])

        panel_path = QPainterPath()
        panel_path.addRoundedRect(panel_rect, 17, 17)

        painter.setPen(QPen(panel_border, 1.0))
        painter.setBrush(panel_bg)
        painter.drawPath(panel_path)

        painter.save()
        painter.setClipPath(panel_path)

        accent = QColor(pal['accent'])
        accent_soft = QColor(pal['accent_soft'])
        mint = QColor(pal['mint'])
        muted = QColor(pal['muted'])
        grid_color = QColor(pal['grid'])

        # Header inside the visualization card
        painter.setFont(self.caption_font)
        header_ink = QColor(muted)
        header_ink.setAlphaF(0.85)
        painter.setPen(header_ink)
        painter.drawText(QRectF(270, 44, 180, 16), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, 'PIPELINE TELEMETRY')

        # Mini animated equalizer indicator in top-right of panel
        for idx in range(3):
            eq_phase = 0.7 if self.reduced_motion else 0.4 + 0.6 * (0.5 + 0.5 * math.sin(elapsed * 5.2 - idx * 1.1))
            eq_h = 3.5 + 7.5 * eq_phase
            eq_color = QColor(mint if idx == 2 or is_ready else accent)
            eq_color.setAlphaF(0.85)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(eq_color)
            painter.drawRoundedRect(QRectF(502 + idx * 5.5, 57.5 - eq_h, 3.2, eq_h), 1.6, 1.6)

        # Hairline divider under card header
        divider = QColor(panel_border)
        divider.setAlphaF(0.65)
        painter.setPen(QPen(divider, 0.9))
        painter.drawLine(QPointF(268, 67), QPointF(518, 67))

        # Plot geometry
        plot_left, plot_right = 274.0, 512.0
        plot_top, plot_bottom = 86.0, 242.0

        # Subtle dot matrix grid inside plot area
        dot_grid = QColor(grid_color)
        dot_grid.setAlphaF(0.65)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(dot_grid)
        for gx in range(282, 510, 22):
            for gy in range(94, 238, 22):
                painter.drawEllipse(QPointF(gx, gy), 0.9, 0.9)

        # Horizontal guide lines + baseline
        line_grid = QColor(grid_color)
        line_grid.setAlphaF(0.42)
        painter.setPen(QPen(line_grid, 0.8))
        for gy in (116, 158, 200):
            painter.drawLine(QPointF(plot_left, gy), QPointF(plot_right, gy))
        base_pen = QColor(panel_border)
        base_pen.setAlphaF(0.9)
        painter.setPen(QPen(base_pen, 1.0))
        painter.drawLine(QPointF(plot_left, plot_bottom), QPointF(plot_right, plot_bottom))

        # Layer 1: 5 slender background feature bars strictly anchored to baseline
        bar_specs = (
            (296.0, 44.0),
            (344.0, 74.0),
            (392.0, 58.0),
            (440.0, 96.0),
            (488.0, 80.0),
        )
        for idx, (bx, final_h) in enumerate(bar_specs):
            h = chart_bar_height(final_h, idx, elapsed, self.reduced_motion)
            top = plot_bottom - h
            bar_rect = QRectF(bx - 10.0, top, 20.0, h)
            bar_grad = QLinearGradient(bx, top, bx, plot_bottom)
            top_c = QColor(mint if idx == 3 else accent_soft)
            bot_c = QColor(accent)
            top_c.setAlphaF(0.32 if self.theme_name != 'dark' else 0.42)
            bot_c.setAlphaF(0.08 if self.theme_name != 'dark' else 0.12)
            bar_grad.setColorAt(0.0, top_c)
            bar_grad.setColorAt(1.0, bot_c)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(bar_grad)
            painter.drawRoundedRect(bar_rect, 5.5, 5.5)

        # Layer 2: Smooth living Bezier curve representing model convergence / signal
        curve_base_y = (212.0, 178.0, 192.0, 144.0, 152.0, 114.0, 104.0)
        curve_points = []
        num_pts = len(curve_base_y)
        for i, base_y in enumerate(curve_base_y):
            px = plot_left + 8.0 + (plot_right - plot_left - 16.0) * (i / (num_pts - 1))
            if self.reduced_motion:
                py = base_y
            else:
                # Smooth traveling harmonic + entrance lift from baseline
                wave_y = math.sin(elapsed * 2.5 - i * 0.85) * 8.5 + math.cos(elapsed * 1.4 + i * 0.6) * 3.5
                target_y = base_y + wave_y
                py = plot_bottom - (plot_bottom - target_y) * (0.30 + 0.70 * entrance)
            curve_points.append(QPointF(px, py))

        segments = _catmull_rom_segments(curve_points)
        curve_path = QPainterPath(segments[0][0])
        for _, c1, c2, p3 in segments:
            curve_path.cubicTo(c1, c2, p3)

        # Area fill under the curve
        area_path = QPainterPath(curve_path)
        area_path.lineTo(curve_points[-1].x(), plot_bottom)
        area_path.lineTo(curve_points[0].x(), plot_bottom)
        area_path.closeSubpath()

        area_grad = QLinearGradient(0, plot_top, 0, plot_bottom)
        area_top = QColor(accent)
        area_top.setAlphaF(0.24 if self.theme_name != 'dark' else 0.30)
        area_mid = QColor(mint)
        area_mid.setAlphaF(0.08)
        area_bot = QColor(accent)
        area_bot.setAlphaF(0.0)
        area_grad.setColorAt(0.0, area_top)
        area_grad.setColorAt(0.55, area_mid)
        area_grad.setColorAt(1.0, area_bot)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(area_grad)
        painter.drawPath(area_path)

        # Soft outer glow along curve
        glow_grad = QLinearGradient(plot_left, 0, plot_right, 0)
        glow_a = QColor(accent)
        glow_a.setAlphaF(0.26)
        glow_b = QColor(mint)
        glow_b.setAlphaF(0.30)
        glow_grad.setColorAt(0.0, glow_a)
        glow_grad.setColorAt(1.0, glow_b)
        painter.setPen(
            QPen(glow_grad, 7.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        )
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(curve_path)

        # Crisp core curve stroke
        stroke_grad = QLinearGradient(plot_left, 0, plot_right, 0)
        stroke_grad.setColorAt(0.0, accent)
        stroke_grad.setColorAt(0.62, accent_soft if self.theme_name == 'pastel' else accent)
        stroke_grad.setColorAt(1.0, mint)
        painter.setPen(
            QPen(stroke_grad, 2.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        )
        painter.drawPath(curve_path)

        # Traveling signal comet along the spline
        comet_u = 0.72 if self.reduced_motion else (elapsed * 0.44) % 1.0
        if not self.reduced_motion:
            # Fading trail samples behind the comet
            for step in range(8, 0, -1):
                trail_u = comet_u - step * 0.016
                if trail_u < 0.0:
                    continue
                tp = _sample_spline(segments, trail_u)
                t_color = QColor(mint if trail_u > 0.55 else accent)
                t_color.setAlphaF((1.0 - step / 9.0) * 0.42)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(t_color)
                painter.drawEllipse(tp, 3.6 - step * 0.25, 3.6 - step * 0.25)

        # Node markers along the curve that react when the comet passes nearby
        for i, pt in enumerate(curve_points):
            node_u = i / (num_pts - 1)
            proximity = 0.0 if self.reduced_motion else max(0.0, 1.0 - abs(comet_u - node_u) / 0.16)
            node_color = QColor(mint if i >= num_pts - 2 else accent)
            if proximity > 0.05:
                ring = QColor(node_color)
                ring.setAlphaF(0.35 * proximity)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(ring)
                painter.drawEllipse(pt, 5.0 + 5.5 * proximity, 5.0 + 5.5 * proximity)

            painter.setPen(QPen(node_color, 1.9))
            painter.setBrush(QColor(pal['panel_bg']))
            radius = 3.1 + 1.0 * proximity
            painter.drawEllipse(pt, radius, radius)

        # Bright comet head on the curve
        comet_pt = _sample_spline(segments, comet_u)
        comet_color = QColor(mint if comet_u > 0.55 else accent)
        comet_glow = QRadialGradient(comet_pt, 12.0)
        cg_in = QColor(comet_color)
        cg_in.setAlphaF(0.55)
        cg_out = QColor(comet_color)
        cg_out.setAlphaF(0.0)
        comet_glow.setColorAt(0.0, cg_in)
        comet_glow.setColorAt(1.0, cg_out)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(comet_glow)
        painter.drawEllipse(comet_pt, 12.0, 12.0)

        painter.setBrush(QColor('#ffffff'))
        painter.setPen(QPen(comet_color, 2.0))
        painter.drawEllipse(comet_pt, 3.6, 3.6)

        # Bottom telemetry chips inside panel
        painter.setFont(self.caption_font)
        chip_color = QColor(muted)
        chip_color.setAlphaF(0.8)
        painter.setPen(chip_color)
        painter.drawText(QRectF(274, 250, 120, 18), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, 'FEATURES')
        status_label = 'READY' if is_ready else 'INITIALIZING'
        painter.setPen(QColor(mint if is_ready else accent))
        painter.drawText(QRectF(394, 250, 118, 18), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, status_label)

        painter.restore()


def main(channel=None):
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(True)
    reduced = False
    if sys.platform == 'win32':
        import ctypes
        enabled = ctypes.c_int(1)
        if ctypes.windll.user32.SystemParametersInfoW(0x1042, 0, ctypes.byref(enabled), 0):
            reduced = not enabled.value
    settings = QSettings('MLStudio', 'MLStudio')
    reduced = reduced or settings.value('referenceReduceMotion', False, type=bool)
    splash = LaunchSplash(reduced, settings.value('referenceTheme', 'pastel'))
    evidence = os.environ.get('MLSTUDIO_SPLASH_EVIDENCE')
    if evidence:
        destination = Path(evidence)
        destination.mkdir(parents=True, exist_ok=True)
        QTimer.singleShot(450, lambda: splash.grab().save(str(destination / 'launch-first.png')))

        def capture():
            if (destination / 'animation.json').exists():
                return
            splash.grab().save(str(destination / 'launch-animated.png'))
            (destination / 'animation.json').write_text(
                json.dumps(
                    {
                        'pid': os.getpid(),
                        'frames': splash.frames,
                        'reduced_motion': reduced,
                        'elapsed_seconds': round(time.monotonic() - splash.started, 2),
                        'splash_size': [splash.width(), splash.height()],
                    }
                )
            )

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
