from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

import cv2
import mss
import numpy as np
import win32gui
import win32process


def enable_per_monitor_dpi_awareness() -> None:
    """Ensure Win32 rect queries and mss captures use consistent physical pixels."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PROCESS_PER_MONITOR_DPI_AWARE
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _get_process_name_by_pid(pid: int) -> str:
    """Return lowercase executable basename (e.g. 'jantama_mahjongsoul.exe') for a PID."""
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(512)
        size = ctypes.c_uint(len(buf))
        ok = ctypes.windll.kernel32.QueryFullProcessImageNameW(
            handle, 0, buf, ctypes.byref(size)
        )
        if not ok:
            return ""
        return Path(buf.value).name.lower()
    finally:
        ctypes.windll.kernel32.CloseHandle(handle)


@dataclass
class WindowRect:
    left: int
    top: int
    width: int
    height: int

    @property
    def is_valid(self) -> bool:
        return self.width >= 320 and self.height >= 180


class SteamWindowCapture:
    """Finds and captures the Steam MajSoul client window on Windows."""

    def __init__(
        self,
        title_keywords: Sequence[str] = ("雀魂麻将", "Mahjong Soul"),
        process_names: Sequence[str] = ("jantama_mahjongsoul.exe",),
    ) -> None:
        enable_per_monitor_dpi_awareness()
        self.title_keywords = tuple(k.lower() for k in title_keywords)
        self.process_names = tuple(p.lower() for p in process_names)
        self._hwnd: Optional[int] = None
        self._sct = mss.mss()

    def close(self) -> None:
        self._sct.close()

    def find_window(self) -> Optional[int]:
        """Locate the visible Steam MajSoul game window handle (matched by process name first)."""
        if self._hwnd and win32gui.IsWindow(self._hwnd) and win32gui.IsWindowVisible(self._hwnd):
            return self._hwnd

        proc_matched: list[int] = []
        title_matched: list[int] = []

        def _enum_cb(hwnd: int, _extra) -> None:
            if not win32gui.IsWindowVisible(hwnd):
                return
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            proc_name = _get_process_name_by_pid(pid)
            if proc_name in self.process_names:
                proc_matched.append(hwnd)
                return

            title = win32gui.GetWindowText(hwnd).strip()
            if not title:
                return
            low = title.lower()
            if any(low == k for k in self.title_keywords):
                title_matched.append(hwnd)

        win32gui.EnumWindows(_enum_cb, None)
        if proc_matched:
            self._hwnd = proc_matched[0]
        elif title_matched:
            self._hwnd = title_matched[0]
        else:
            self._hwnd = None
        return self._hwnd

    def get_client_rect(self) -> Optional[WindowRect]:
        """Return screen-space bounding box of the game's client area (excluding title bar)."""
        hwnd = self.find_window()
        if not hwnd or win32gui.IsIconic(hwnd):
            return None
        try:
            left, top, right, bottom = win32gui.GetClientRect(hwnd)
            sx, sy = win32gui.ClientToScreen(hwnd, (left, top))
            rect = WindowRect(left=sx, top=sy, width=right - left, height=bottom - top)
            return rect if rect.is_valid else None
        except Exception:
            self._hwnd = None
            return None

    def is_foreground(self) -> bool:
        """Return True if the MajSoul window is currently the active foreground window."""
        hwnd = self.find_window()
        if not hwnd:
            return False
        return win32gui.GetForegroundWindow() == hwnd

    def grab(self) -> Optional[Tuple[np.ndarray, WindowRect]]:
        """Capture the MajSoul client region as a BGR numpy array."""
        rect = self.get_client_rect()
        if rect is None:
            return None

        monitor = {
            "left": rect.left,
            "top": rect.top,
            "width": rect.width,
            "height": rect.height,
        }
        shot = np.asarray(self._sct.grab(monitor))
        bgr = cv2.cvtColor(shot, cv2.COLOR_BGRA2BGR)
        return bgr, rect
