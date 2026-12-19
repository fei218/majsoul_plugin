from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# Bounding box in game-viewport pixel coordinates: (x, y, w, h)
BBox = Tuple[int, int, int, int]

# Standard 37 Riichi Mahjong tile codes:
# Manzu: 1m-9m + 0m (red 5m)
# Pinzu: 1p-9p + 0p (red 5p)
# Souzu: 1s-9s + 0s (red 5s)
# Honors: 1z=East, 2z=South, 3z=West, 4z=North, 5z=White(白), 6z=Green(发), 7z=Red(中)
TILE_NAMES_ZH: Dict[str, str] = {
    **{f"{i}m": f"{i}万" for i in range(1, 10)},
    "0m": "红5万",
    **{f"{i}p": f"{i}筒" for i in range(1, 10)},
    "0p": "红5筒",
    **{f"{i}s": f"{i}索" for i in range(1, 10)},
    "0s": "红5索",
    "1z": "东",
    "2z": "南",
    "3z": "西",
    "4z": "北",
    "5z": "白",
    "6z": "发",
    "7z": "中",
}

ACTION_NAMES_ZH: Dict[str, str] = {
    "chi": "吃",
    "pon": "碰",
    "kan": "杠",
    "riichi": "立直",
    "ron": "荣和",
    "tsumo": "自摸",
    "skip": "跳过",
}


@dataclass
class TileDetection:
    """A single recognized tile with its viewport bounding box."""
    code: str                 # e.g. "5p", "0m", "7z", or "?" if unrecognized
    bbox: BBox                # (x, y, w, h) in viewport coordinates
    confidence: float = 0.0   # template match score [0, 1]
    is_drawn: bool = False    # True if this is the separated 14th (tsumo) tile
    is_rotated: bool = False  # True if sideways (e.g. riichi declaration tile)


@dataclass
class ActionButton:
    """A detected action prompt button (吃/碰/杠/立直/和/跳过)."""
    action: str               # chi / pon / kan / riichi / ron / tsumo / skip
    label: str                # display label in Chinese
    bbox: BBox                # (x, y, w, h) in viewport coordinates
    confidence: float = 0.0


@dataclass
class GameState:
    """Structured representation of the current 4-player Riichi Mahjong board."""
    hand: List[TileDetection] = field(default_factory=list)
    # Self open meld tiles visible in bottom-right (e.g. pon of 7z 7z 7z)
    open_melds: List[TileDetection] = field(default_factory=list)
    # Four-player rivers: self, right (shimocha), across (toimen), left (kamicha)
    rivers: Dict[str, List[TileDetection]] = field(
        default_factory=lambda: {"self": [], "right": [], "across": [], "left": []}
    )
    dora_indicators: List[TileDetection] = field(default_factory=list)
    available_actions: List[ActionButton] = field(default_factory=list)
    # The highlighted latest opponent discard that triggered available_actions
    callable_tile: Optional[TileDetection] = None
    callable_seat: Optional[str] = None
    round_wind: str = "East 1"
    seat_wind: str = "Unknown"
    remaining_tiles: Optional[int] = None
    viewport_size: Tuple[int, int] = (1920, 1080)

    @property
    def is_discard_turn(self) -> bool:
        """True when player holds a drawn tile (3n+2 tiles, typically 14, 11, 8, 5, 2)."""
        return len(self.hand) in (14, 11, 8, 5, 2) or any(t.is_drawn for t in self.hand)

    @property
    def has_call_prompt(self) -> bool:
        return len(self.available_actions) > 0

    def hand_codes(self) -> List[str]:
        return [t.code for t in self.hand]

    def to_prompt_text(self) -> str:
        """Serialize the recognized board state into concise text for Gemini Decision 2."""
        hand_str = " ".join(
            f"{t.code}(tsumo)" if t.is_drawn else t.code for t in self.hand
        ) or "none"
        dora_str = " ".join(t.code for t in self.dora_indicators) or "unknown"
        if self.open_melds:
            meld_str = " ".join(t.code for t in self.open_melds)
            hand_status = f"OPEN HAND ({len(self.open_melds)} called meld tiles: {meld_str})"
        else:
            hand_status = "CLOSED HAND (menzen, 0 open melds)"

        lines = [
            "Game: 4-Player Japanese Riichi Mahjong (MajSoul).",
            f"Round: {self.round_wind} | Seat Wind: {self.seat_wind}"
            + (f" | Tiles Left: {self.remaining_tiles}" if self.remaining_tiles is not None else ""),
            f"Dora Indicator(s): {dora_str}",
            f"Hand Status: {hand_status}",
            f"My Standing Hand ({len(self.hand)} tiles): {hand_str}",
        ]
        if self.callable_tile is not None:
            seat_info = f" from {self.callable_seat}" if self.callable_seat else ""
            zh = TILE_NAMES_ZH.get(self.callable_tile.code, self.callable_tile.code)
            lines.append(
                f"ACTIVE CALLABLE DISCARD{seat_info}: {self.callable_tile.code} ({zh}) "
                f"— game confirmed all listed action buttons are 100% LEGAL on this tile."
            )
        for seat in ("self", "right", "across", "left"):
            tiles = self.rivers.get(seat, [])
            if tiles:
                river_str = " ".join(
                    f"{t.code}[riichi]" if t.is_rotated else t.code for t in tiles
                )
            else:
                river_str = "(empty)"
            lines.append(f"River [{seat}]: {river_str}")
        return "\n".join(lines)


@dataclass
class DecisionResult:
    """Probability output returned by Gemini Decision 2."""
    kind: str                              # "discard" or "call"
    best_option: str                       # top choice key
    confidence: float                      # top choice probability
    probabilities: Dict[str, float]        # option -> probability [0, 1]
    latency_ms: float = 0.0
    input_tokens: int = 0
    # Maps each hand index or action name to its probability for overlay rendering
    slot_probabilities: List[Tuple[BBox, str, float]] = field(default_factory=list)
