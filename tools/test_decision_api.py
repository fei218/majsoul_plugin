"""Standalone test for Gemini Decision 2 Mahjong discard & call probabilities."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import PluginConfig
from src.decision_engine import DecisionEngine
from src.models import ActionButton, GameState, TILE_NAMES_ZH, TileDetection


def make_hand(codes: list[str]) -> list[TileDetection]:
    tiles = []
    for i, c in enumerate(codes):
        tiles.append(
            TileDetection(
                code=c,
                bbox=(i * 100, 900, 90, 130),
                confidence=1.0,
                is_drawn=(i == len(codes) - 1),
            )
        )
    return tiles


def main() -> None:
    cfg = PluginConfig.from_env()
    with DecisionEngine(cfg) as engine:
        # 1. Close-call discard test (classic Mahjong tile efficiency choice)
        state1 = GameState(
            round_wind="East 2",
            seat_wind="South",
            remaining_tiles=42,
            dora_indicators=[TileDetection("4p", (0, 0, 10, 10), 1.0)],
            hand=make_hand(
                ["2m", "3m", "4m", "4p", "5p", "6p", "7p", "3s", "4s", "6s", "7s", "8s", "1z", "9s"]
            ),
            rivers={
                "self": [TileDetection("9m", (0, 0, 10, 10)), TileDetection("4z", (0, 0, 10, 10))],
                "right": [TileDetection("1m", (0, 0, 10, 10)), TileDetection("3z", (0, 0, 10, 10))],
                "across": [TileDetection("1p", (0, 0, 10, 10)), TileDetection("2z", (0, 0, 10, 10))],
                "left": [TileDetection("9p", (0, 0, 10, 10)), TileDetection("5z", (0, 0, 10, 10))],
            },
        )
        res1 = engine.evaluate_discard(state1)
        assert res1 is not None
        print(f"[Discard Test] Latency: {res1.latency_ms:.0f} ms | Tokens: {res1.input_tokens}")
        ranked = sorted(res1.probabilities.items(), key=lambda kv: kv[1], reverse=True)
        for code, prob in ranked[:6]:
            print(f"  {code:3s} ({TILE_NAMES_ZH.get(code, code):3s}): {prob * 100:5.1f}%")

        # 2. Call decision test (Pon vs Skip)
        state2 = GameState(
            round_wind="South 1",
            seat_wind="East",
            remaining_tiles=50,
            dora_indicators=[TileDetection("5z", (0, 0, 10, 10), 1.0)],
            hand=make_hand(
                ["2m", "3m", "4m", "5p", "6p", "7p", "3s", "4s", "6s", "6s", "6z", "6z", "8s"]
            ),
            available_actions=[
                ActionButton("pon", "碰", (1000, 780, 120, 60)),
                ActionButton("skip", "跳过", (1160, 780, 120, 60)),
            ],
        )
        res2 = engine.evaluate_call(state2)
        assert res2 is not None
        print(f"\n[Call Test] Latency: {res2.latency_ms:.0f} ms | Tokens: {res2.input_tokens}")
        for act, prob in sorted(res2.probabilities.items(), key=lambda kv: kv[1], reverse=True):
            print(f"  {act:6s}: {prob * 100:5.1f}%")


if __name__ == "__main__":
    main()
