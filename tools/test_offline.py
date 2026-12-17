"""
Offline end-to-end pipeline verification on local screenshots:
  Screenshot -> Vision/SkinMapper -> Gemini Decision 2 -> Annotated Overlay Preview

Run:
    python tools/test_offline.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import OUTPUT_DIR, PROJECT_ROOT, PluginConfig
from src.decision_engine import DecisionEngine
from src.models import TILE_NAMES_ZH
from src.overlay import render_overlay_on_image
from src.vision import BoardRecognizer, SkinMapper


def main() -> None:
    cfg = PluginConfig.from_env()
    mapper = SkinMapper(cfg.skin_dir)
    recognizer = BoardRecognizer(
        skin_mapper=mapper,
        action_templates_dir=cfg.skin_dir / "actions",
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    shots = [
        PROJECT_ROOT / "游戏截图1.jpg",
        PROJECT_ROOT / "游戏截图2.jpg",
        PROJECT_ROOT / "游戏截图3.jpg",
    ]

    with DecisionEngine(cfg) as engine:
        for shot_path in shots:
            if not shot_path.exists():
                continue
            frame = cv2.imdecode(np.fromfile(str(shot_path), dtype=np.uint8), cv2.IMREAD_COLOR)
            state, (off_x, off_y, vw, vh) = recognizer.recognize(frame)

            print(f"\n=== {shot_path.name} (viewport {vw}x{vh} @ x={off_x}) ===")
            print("Hand :", " ".join(f"{t.code}{'*' if t.is_drawn else ''}" for t in state.hand))
            print("Dora :", " ".join(t.code for t in state.dora_indicators) or "(none)")
            for seat, tiles in state.rivers.items():
                if tiles:
                    print(f"River[{seat}]:", " ".join(t.code for t in tiles))
            if state.available_actions:
                print("Actions:", ", ".join(f"{a.label}({a.action}, {a.confidence:.2f})" for a in state.available_actions))

            results = engine.evaluate_state(state)
            for res in results:
                print(f"  -> [{res.kind}] {res.latency_ms:.0f} ms | tokens={res.input_tokens}")
                for opt, prob in sorted(res.probabilities.items(), key=lambda kv: kv[1], reverse=True)[:5]:
                    zh = TILE_NAMES_ZH.get(opt, opt)
                    print(f"       {opt:6s} ({zh:3s}): {prob * 100:5.1f}%")

            preview = render_overlay_on_image(
                frame, results, vp_offset=(off_x, off_y), close_threshold=cfg.close_call_threshold
            )
            out_path = OUTPUT_DIR / f"preview_{shot_path.stem}.png"
            ok, buf = cv2.imencode(".png", preview)
            if ok:
                buf.tofile(str(out_path))
                print(f"Saved preview: {out_path}")


if __name__ == "__main__":
    main()
