"""
MajSoul Gemini Decision 2 Live Assistant (Windows Steam Client).

Run:
    python main.py
"""

from __future__ import annotations

import sys
import time
from typing import List, Optional, Tuple

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import QApplication

from src.capture import SteamWindowCapture, WindowRect
from src.config import PluginConfig
from src.decision_engine import DecisionEngine
from src.models import ACTION_NAMES_ZH, DecisionResult, GameState, TILE_NAMES_ZH
from src.overlay import MajSoulOverlay
from src.vision import BoardRecognizer, SkinMapper


def _state_signature(state: GameState) -> str:
    """
    Stable signature of the current actionable state:
    - During a call prompt (吃/碰/杠/立直/和), key ONLY on the set of offered actions
      and standing hand count so pulsing green discard glow or hover-dimming never
      re-triggers duplicate API calls or makes probabilities jump.
    - During a discard turn, key on the recognized hand tiles.
    """
    if state.has_call_prompt:
        act_sig = ",".join(sorted(a.action for a in state.available_actions))
        return f"CALL[{act_sig}]|N[{len(state.hand)}]"
    hand_sig = ",".join(f"{t.code}{'*' if t.is_drawn else ''}" for t in state.hand)
    return f"DISCARD[{hand_sig}]"


class PluginWorker(QThread):
    window_rect_changed = Signal(object, bool)  # (WindowRect, is_foreground)
    decisions_ready = Signal(list, tuple, str)  # results, vp_offset, status_text

    def __init__(self, config: PluginConfig) -> None:
        super().__init__()
        self.config = config
        self._running = True

    def stop(self) -> None:
        self._running = False

    def run(self) -> None:
        capture = SteamWindowCapture(self.config.window_title_keywords)
        mapper = SkinMapper(self.config.skin_dir)
        unlabeled_dir = (
            self.config.skin_dir / "unlabeled"
            if self.config.auto_collect_unlabeled
            else None
        )
        recognizer = BoardRecognizer(
            skin_mapper=mapper,
            action_templates_dir=self.config.skin_dir / "actions",
            unlabeled_dir=unlabeled_dir,
        )
        engine = DecisionEngine(self.config)

        last_sig: Optional[str] = None
        pending_sig: Optional[str] = None
        pending_hits: int = 0
        last_results: List[DecisionResult] = []
        last_status = f"Decision2 | 皮肤:{mapper.skin_name} ({len(mapper.loaded_codes)}张模板)"

        try:
            while self._running:
                if not capture.is_foreground():
                    rect = capture.get_client_rect()
                    if rect is not None:
                        self.window_rect_changed.emit(rect, False)
                    time.sleep(0.35)
                    continue

                grabbed = capture.grab()
                if grabbed is None:
                    self.decisions_ready.emit([], (0, 0), "Decision2 | 等待 Steam 雀魂窗口...")
                    time.sleep(1.0)
                    continue

                frame_bgr, win_rect = grabbed
                self.window_rect_changed.emit(win_rect, True)

                state, (off_x, off_y, _vw, _vh) = recognizer.recognize(frame_bgr)
                sig = _state_signature(state)

                if not state.is_discard_turn and not state.has_call_prompt:
                    if last_results:
                        last_results = []
                        last_sig = None
                    pending_sig = None
                    pending_hits = 0
                    self.decisions_ready.emit(
                        [],
                        (off_x, off_y),
                        f"Decision2 | 等待进张或鸣牌 ({len(state.hand)}张手牌)",
                    )
                    time.sleep(self.config.poll_interval_ms / 1000.0)
                    continue

                if sig != last_sig:
                    # Debounce discard turns by 2 consecutive identical frames (~120ms)
                    # to ignore draw/slide/hand-reaching animations. Call prompts fire immediately.
                    required_hits = 1 if state.has_call_prompt else 2
                    if sig == pending_sig:
                        pending_hits += 1
                    else:
                        pending_sig = sig
                        pending_hits = 1

                    if pending_hits < required_hits:
                        time.sleep(self.config.poll_interval_ms / 1000.0)
                        continue

                    # Immediately clear stale badges from previous turn so user never sees outdated probs
                    last_results = []
                    self.decisions_ready.emit([], (off_x, off_y), "Decision2 | 计算中...")
                    try:
                        results = engine.evaluate_state(state)
                        last_results = results
                        last_sig = sig
                        pending_sig = None
                        pending_hits = 0
                        if results:
                            lat = sum(r.latency_ms for r in results)
                            summary_parts = []
                            for r in results:
                                if r.kind == "discard":
                                    zh = TILE_NAMES_ZH.get(r.best_option, r.best_option)
                                    summary_parts.append(f"推荐切:{zh}({r.confidence * 100:.0f}%)")
                                else:
                                    zh = ACTION_NAMES_ZH.get(r.best_option, r.best_option)
                                    summary_parts.append(f"推荐:{zh}({r.confidence * 100:.0f}%)")
                            extra = (
                                f" | 已收集{recognizer.unlabeled_count}张新牌"
                                if recognizer.unlabeled_count > 0
                                else ""
                            )
                            last_status = (
                                f"{' · '.join(summary_parts)} | 绿=首选 橙=接近 | {lat:.0f}ms{extra}"
                            )
                        else:
                            extra = (
                                f" (已收集{recognizer.unlabeled_count}张新牌)"
                                if recognizer.unlabeled_count > 0
                                else ""
                            )
                            last_status = f"Decision2 | 未识别到足够牌面{extra}"
                    except Exception as exc:
                        last_status = f"Decision2 | API错误: {str(exc)[:36]}"

                self.decisions_ready.emit(last_results, (off_x, off_y), last_status)
                time.sleep(self.config.poll_interval_ms / 1000.0)
        finally:
            engine.close()
            capture.close()


def main() -> None:
    config = PluginConfig.from_env()
    app = QApplication(sys.argv)

    overlay = MajSoulOverlay(close_threshold=config.close_call_threshold)
    worker = PluginWorker(config)

    worker.window_rect_changed.connect(overlay.sync_window)
    worker.decisions_ready.connect(overlay.update_decisions)
    app.aboutToQuit.connect(worker.stop)

    worker.start()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
