from __future__ import annotations

import ctypes
from typing import List, Tuple

import cv2
import numpy as np
from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QWidget

from .capture import WindowRect
from .models import DecisionResult

WDA_EXCLUDEFROMCAPTURE = 0x00000011


def _badge_colors(prob: float, top_prob: float, close_threshold: float) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
    """
    Return (fill_rgb, border_rgb) for a probability badge:
      - Top 1: emerald green
      - Close Top 2 (within close_threshold of Top 1): warm amber
      - Others: dark slate
    """
    if prob >= top_prob - 1e-6 and top_prob > 0:
        return (22, 163, 74), (134, 239, 172)
    if top_prob - prob <= close_threshold and prob >= 0.10:
        return (217, 119, 6), (253, 224, 71)
    return (30, 41, 59), (148, 163, 184)


class MajSoulOverlay(QWidget):
    """
    Transparent, always-on-top, click-through overlay window aligned with Steam MajSoul.
    Draws discard probabilities directly above hand tiles and call probabilities above buttons.
    """

    def __init__(self, close_threshold: float = 0.12) -> None:
        super().__init__()
        self.close_threshold = close_threshold
        self._results: List[DecisionResult] = []
        self._vp_offset: Tuple[int, int] = (0, 0)
        self._frame_size: Tuple[int, int] = (1920, 1080)
        self._status_text: str = "MajSoul Decision2 | 等待雀魂窗口..."

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self._capture_excluded = False

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._capture_excluded:
            try:
                hwnd = int(self.winId())
                # Exclude overlay from screen capture (mss) so our own badges never cover tiles during recognition
                ctypes.windll.user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)
                self._capture_excluded = True
            except Exception:
                pass

    def sync_window(self, rect: WindowRect, visible: bool = True) -> None:
        """Align overlay logical geometry with the MajSoul physical client area (DPI-aware)."""
        if not visible:
            if self.isVisible():
                self.hide()
            return

        dpr = max(1.0, float(self.devicePixelRatioF()))
        self._frame_size = (rect.width, rect.height)
        target = QRect(
            int(round(rect.left / dpr)),
            int(round(rect.top / dpr)),
            int(round(rect.width / dpr)),
            int(round(rect.height / dpr)),
        )
        if self.geometry() != target:
            self.setGeometry(target)
        if not self.isVisible():
            self.show()

    def update_decisions(
        self,
        results: List[DecisionResult],
        vp_offset: Tuple[int, int],
        status_text: str,
    ) -> None:
        self._results = results
        self._vp_offset = vp_offset
        self._status_text = status_text
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        # Top-right compact status pill
        status_font = QFont("Microsoft YaHei UI", 10, QFont.Weight.DemiBold)
        painter.setFont(status_font)
        fm = painter.fontMetrics()
        sw = fm.horizontalAdvance(self._status_text) + 22
        sh = 28
        sx = max(12, self.width() - sw - 16)
        sy = 12
        painter.setBrush(QColor(15, 23, 42, 195))
        painter.setPen(QPen(QColor(100, 116, 139, 180), 1))
        painter.drawRoundedRect(sx, sy, sw, sh, 8, 8)
        painter.setPen(QColor(241, 245, 249))
        painter.drawText(QRect(sx, sy, sw, sh), Qt.AlignmentFlag.AlignCenter, self._status_text)

        off_x, off_y = self._vp_offset
        # Map physical frame coordinates -> Qt logical widget coordinates cleanly at any DPI (100%/125%/150%...)
        fw, fh = self._frame_size
        sx_scale = self.width() / max(1.0, float(fw))
        sy_scale = self.height() / max(1.0, float(fh))

        badge_font = QFont("Segoe UI", 10, QFont.Weight.Bold)
        painter.setFont(badge_font)

        for res in self._results:
            if not res.slot_probabilities:
                continue
            top_prob = max(p for _, _, p in res.slot_probabilities)

            for (bx, by, bw, bh), label, prob in res.slot_probabilities:
                pct = prob * 100.0

                lx = int(round((off_x + bx) * sx_scale))
                ly = int(round((off_y + by) * sy_scale))
                lw = int(round(bw * sx_scale))
                lh = int(round(bh * sy_scale))

                fill_rgb, border_rgb = _badge_colors(prob, top_prob, self.close_threshold)
                if pct >= 10:
                    pct_str = f"{pct:.0f}%"
                elif pct >= 0.1:
                    pct_str = f"{pct:.1f}%"
                else:
                    pct_str = "<0.1%"
                if res.kind == "call":
                    text = f"{label} {pct_str}"
                elif prob >= top_prob - 1e-6 or (top_prob - prob <= self.close_threshold and prob >= 0.10):
                    # Explicitly label Top 1 and close-call Top 2 with "切" so discard intent is unmistakable
                    text = f"切 {pct_str}"
                else:
                    text = pct_str

                pill_w = max(lw - 4, painter.fontMetrics().horizontalAdvance(text) + 12)
                pill_h = 24
                px = lx + (lw - pill_w) // 2
                py = max(4, ly - pill_h - 6)

                painter.setBrush(QColor(*fill_rgb, 225))
                painter.setPen(QPen(QColor(*border_rgb, 245), 1.6))
                painter.drawRoundedRect(px, py, pill_w, pill_h, 6, 6)

                painter.setPen(QColor(255, 255, 255))
                painter.drawText(QRect(px, py, pill_w, pill_h), Qt.AlignmentFlag.AlignCenter, text)

                # Crisp highlight outline around Top 1 discard tile
                if prob >= top_prob - 1e-6 and res.kind == "discard":
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.setPen(QPen(QColor(*border_rgb, 240), 2.5))
                    painter.drawRoundedRect(lx, ly, lw, lh, 5, 5)

        painter.end()


def render_overlay_on_image(
    frame_bgr: np.ndarray,
    results: List[DecisionResult],
    vp_offset: Tuple[int, int] = (0, 0),
    close_threshold: float = 0.12,
) -> np.ndarray:
    """Render decision probability badges directly onto a BGR image for offline testing."""
    canvas = frame_bgr.copy()
    off_x, off_y = vp_offset

    for res in results:
        if not res.slot_probabilities:
            continue
        top_prob = max(p for _, _, p in res.slot_probabilities)

        for (bx, by, bw, bh), label, prob in res.slot_probabilities:
            pct = prob * 100.0
            if res.kind == "discard" and pct < 0.5:
                continue

            fill_rgb, border_rgb = _badge_colors(prob, top_prob, close_threshold)
            fill_bgr = (fill_rgb[2], fill_rgb[1], fill_rgb[0])
            border_bgr = (border_rgb[2], border_rgb[1], border_rgb[0])

            text = f"{pct:.0f}%" if pct >= 10 else f"{pct:.1f}%"
            if res.kind == "call":
                text = f"{res.kind.upper()}:{pct:.0f}%"

            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            pill_w = max(bw - 8, tw + 16)
            pill_h = th + 14
            px = off_x + bx + (bw - pill_w) // 2
            py = max(6, off_y + by - pill_h - 8)

            # Translucent fill
            sub = canvas[py : py + pill_h, px : px + pill_w]
            if sub.size > 0:
                overlay_rect = np.full_like(sub, fill_bgr)
                cv2.addWeighted(overlay_rect, 0.85, sub, 0.15, 0, sub)
                cv2.rectangle(canvas, (px, py), (px + pill_w, py + pill_h), border_bgr, 2)
                tx = px + (pill_w - tw) // 2
                ty = py + (pill_h + th) // 2 - 2
                cv2.putText(
                    canvas,
                    text,
                    (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            # Subtle highlight frame around top recommended tile
            if prob >= top_prob - 1e-6 and res.kind == "discard":
                cv2.rectangle(
                    canvas,
                    (off_x + bx, off_y + by),
                    (off_x + bx + bw, off_y + by + bh),
                    border_bgr,
                    3,
                )

    return canvas
