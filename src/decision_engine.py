from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import httpx

from .config import PluginConfig
from .models import (
    ACTION_NAMES_ZH,
    BBox,
    DecisionResult,
    GameState,
    TILE_NAMES_ZH,
)


class DecisionEngine:
    """Client for Google Gemini Decisions API (gemini-decision-2)."""

    def __init__(self, config: PluginConfig) -> None:
        self.config = config
        self._client = httpx.Client(
            timeout=config.request_timeout_s,
            proxy=config.proxy,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": config.api_key,
            },
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "DecisionEngine":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def _call_decisions_api(
        self,
        board_input: str,
        question_id: str,
        instructions: str,
        criteria: Dict[str, str],
    ) -> Tuple[str, float, Dict[str, float], float, int]:
        """Execute a single choice request against gemini-decision-2."""
        payload = {
            "model": self.config.model,
            "input": board_input,
            "questions": {
                question_id: {
                    "type": "choice",
                    "instructions": instructions,
                    "criteria": criteria,
                }
            },
        }
        t0 = time.perf_counter()
        resp = self._client.post(self.config.api_base_url, json=payload)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        if resp.status_code != 200:
            raise RuntimeError(
                f"Gemini Decisions API error {resp.status_code}: {resp.text[:500]}"
            )

        data = resp.json()
        ans = data["answers"][question_id]
        usage = data.get("usage", {})
        return (
            ans["choice"],
            float(ans.get("confidence", 0.0)),
            {k: float(v) for k, v in ans.get("probabilities", {}).items()},
            latency_ms,
            int(usage.get("total_input_tokens", 0)),
        )

    def evaluate_discard(self, state: GameState) -> Optional[DecisionResult]:
        """Compute discard probability distribution for every distinct tile in hand."""
        valid_tiles = [t for t in state.hand if t.code and t.code != "?"]
        if len(valid_tiles) < 2:
            return None

        # Deduplicate tile codes for the choice criteria (2..255 options)
        distinct_codes: List[str] = []
        seen = set()
        for t in valid_tiles:
            if t.code not in seen:
                seen.add(t.code)
                distinct_codes.append(t.code)

        if len(distinct_codes) < 2:
            # All tiles identical -> 100% probability on the single tile type
            only = distinct_codes[0]
            slot_probs = [(t.bbox, t.code, 1.0) for t in valid_tiles]
            return DecisionResult(
                kind="discard",
                best_option=only,
                confidence=1.0,
                probabilities={only: 1.0},
                slot_probabilities=slot_probs,
            )

        criteria: Dict[str, str] = {code: f"Discard {code}" for code in distinct_codes}
        instructions = (
            "4-player Riichi Mahjong expert. Pick the optimal tile to discard "
            "(balance shanten/ukeire, value/dora, and defense against rivers)."
        )

        best, conf, probs, latency_ms, tokens = self._call_decisions_api(
            board_input=state.to_prompt_text(),
            question_id="discard",
            instructions=instructions,
            criteria=criteria,
        )

        # Map each tile slot in hand to its tile's probability
        slot_probs: List[Tuple[BBox, str, float]] = []
        for t in state.hand:
            if t.code in probs:
                slot_probs.append((t.bbox, t.code, probs[t.code]))

        return DecisionResult(
            kind="discard",
            best_option=best,
            confidence=conf,
            probabilities=probs,
            latency_ms=latency_ms,
            input_tokens=tokens,
            slot_probabilities=slot_probs,
        )

    def evaluate_call(self, state: GameState) -> Optional[DecisionResult]:
        """Compute probability distribution over available call/action prompts."""
        if len(state.available_actions) < 2:
            return None

        criteria: Dict[str, str] = {}
        for btn in state.available_actions:
            zh = ACTION_NAMES_ZH.get(btn.action, btn.label)
            criteria[btn.action] = f"Choose action: {btn.action} ({zh})"

        instructions = (
            "You are a Tenhou/MajSoul Celestial-level 4-player Japanese Riichi Mahjong engine. "
            "Based on my hand, dora, round state, and all four players' rivers, "
            "choose whether to make a call (chi/pon/kan/riichi/ron/tsumo) or skip."
        )

        best, conf, probs, latency_ms, tokens = self._call_decisions_api(
            board_input=state.to_prompt_text(),
            question_id="call_action",
            instructions=instructions,
            criteria=criteria,
        )

        slot_probs: List[Tuple[BBox, str, float]] = [
            (btn.bbox, btn.label, probs.get(btn.action, 0.0))
            for btn in state.available_actions
        ]

        return DecisionResult(
            kind="call",
            best_option=best,
            confidence=conf,
            probabilities=probs,
            latency_ms=latency_ms,
            input_tokens=tokens,
            slot_probabilities=slot_probs,
        )

    def evaluate_state(self, state: GameState) -> List[DecisionResult]:
        """Evaluate all applicable decisions for the current frame."""
        results: List[DecisionResult] = []
        if state.has_call_prompt:
            res = self.evaluate_call(state)
            if res is not None:
                results.append(res)
        if state.is_discard_turn:
            res = self.evaluate_discard(state)
            if res is not None:
                results.append(res)
        return results
