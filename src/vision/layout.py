from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

from ..models import BBox


def extract_16x9_viewport(frame_bgr: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """
    Extract the 16:9 MajSoul game viewport from a full window or screen capture.
    Automatically trims black pillarbox bars on ultrawide monitors.

    Returns:
        (viewport_bgr, (offset_x, offset_y, vp_w, vp_h))
    """
    h, w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    col_mean = gray[int(h * 0.1) : int(h * 0.9), :].mean(axis=0)
    non_black = np.where(col_mean > 12)[0]

    if len(non_black) >= int(h * 1.5):
        x0 = int(non_black[0])
        x1 = int(non_black[-1]) + 1
    else:
        x0, x1 = 0, w

    content_w = x1 - x0
    # If content is already ~16:9, use directly; otherwise center-crop 16:9
    target_w = int(round(h * 16.0 / 9.0))
    if abs(content_w - target_w) <= 16:
        vp = frame_bgr[:, x0:x1]
        return vp, (x0, 0, x1 - x0, h)

    if content_w > target_w:
        pad = (content_w - target_w) // 2
        cx0 = x0 + pad
        vp = frame_bgr[:, cx0 : cx0 + target_w]
        return vp, (cx0, 0, target_w, h)

    vp = frame_bgr[:, x0:x1]
    return vp, (x0, 0, x1 - x0, h)


@dataclass(frozen=True)
class Layout16x9:
    """
    Normalized (0..1) 16:9 coordinate layout calibrated on pure Steam MajSoul client area (1366x768).
    All pixel coordinates scale cleanly to any 16:9 Steam window size.
    """

    # Hand tile geometry (calibrated on live Steam 1366x768 pure client area)
    hand_x0: float = 159 / 1366.0
    hand_y0: float = 655 / 768.0
    hand_tile_w: float = 65 / 1366.0
    hand_tile_h: float = 107 / 768.0
    hand_stride_x: float = 67.42 / 1366.0
    # Separated drawn (14th) tile starts after a ~21.6px gap at 1366w
    hand_tsumo_gap_x: float = 21.6 / 1366.0
    # Hovered tile rises upward by ~34px at 768h
    hand_hover_shift_y: float = 34.0 / 768.0

    # Dora indicator slots (top-left panel, up to 5 indicators)
    dora_x0: float = 21 / 1366.0
    dora_y0: float = 34 / 768.0
    dora_w: float = 39 / 1366.0
    dora_h: float = 55 / 768.0
    dora_stride_x: float = 40.5 / 1366.0

    # Four-player river regions (x, y, w, h normalized to pure 16:9 client area)
    river_self_roi: Tuple[float, float, float, float] = (
        535 / 1366.0, 385 / 768.0, 295 / 1366.0, 190 / 768.0
    )
    river_right_roi: Tuple[float, float, float, float] = (
        815 / 1366.0, 195 / 768.0, 185 / 1366.0, 215 / 768.0
    )
    river_across_roi: Tuple[float, float, float, float] = (
        535 / 1366.0, 85 / 768.0, 295 / 1366.0, 135 / 768.0
    )
    river_left_roi: Tuple[float, float, float, float] = (
        395 / 1366.0, 195 / 768.0, 175 / 1366.0, 205 / 768.0
    )

    # Action prompt strip (吃 / 碰 / 杠 / 立直 / 和 / 跳过; wide enough for 4 simultaneous buttons)
    action_strip_roi: Tuple[float, float, float, float] = (
        280 / 1920.0, 720 / 1080.0, 1220 / 1920.0, 180 / 1080.0
    )

    def standing_hand_slots(self, vp_w: int, vp_h: int) -> List[BBox]:
        """Return the 13 contiguous standing hand tile slots (0..12)."""
        tw = int(round(self.hand_tile_w * vp_w))
        th = int(round(self.hand_tile_h * vp_h))
        y = int(round(self.hand_y0 * vp_h))
        return [
            (int(round((self.hand_x0 + i * self.hand_stride_x) * vp_w)), y, tw, th)
            for i in range(13)
        ]

    def tsumo_slot_after(self, standing_count: int, vp_w: int, vp_h: int) -> BBox:
        """
        Return the separated drawn (tsumo) tile slot right after `standing_count` tiles.
        Works for 0 melds (13+1), 1 meld (10+1), 2 melds (7+1), 3 melds (4+1), and 4 melds (1+1).
        """
        tw = int(round(self.hand_tile_w * vp_w))
        th = int(round(self.hand_tile_h * vp_h))
        y = int(round(self.hand_y0 * vp_h))
        x = int(
            round(
                (self.hand_x0 + standing_count * self.hand_stride_x + self.hand_tsumo_gap_x)
                * vp_w
            )
        )
        return (x, y, tw, th)

    def hand_slots(self, vp_w: int, vp_h: int) -> List[Tuple[BBox, bool]]:
        """
        Return the 14 standard closed-hand tile bounding boxes:
        indices 0..12 are main hand, index 13 is the separated drawn (tsumo) slot.
        """
        slots: List[Tuple[BBox, bool]] = [
            (bbox, False) for bbox in self.standing_hand_slots(vp_w, vp_h)
        ]
        slots.append((self.tsumo_slot_after(13, vp_w, vp_h), True))
        return slots

    def dora_slots(self, vp_w: int, vp_h: int) -> List[BBox]:
        dw = int(round(self.dora_w * vp_w))
        dh = int(round(self.dora_h * vp_h))
        y = int(round(self.dora_y0 * vp_h))
        return [
            (int(round((self.dora_x0 + i * self.dora_stride_x) * vp_w)), y, dw, dh)
            for i in range(5)
        ]

    @staticmethod
    def denorm_roi(
        roi: Tuple[float, float, float, float], vp_w: int, vp_h: int
    ) -> BBox:
        rx, ry, rw, rh = roi
        return (
            int(round(rx * vp_w)),
            int(round(ry * vp_h)),
            int(round(rw * vp_w)),
            int(round(rh * vp_h)),
        )
