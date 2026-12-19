from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SKINS_DIR = PROJECT_ROOT / "skins"
OUTPUT_DIR = PROJECT_ROOT / "output"

# Load .env if present
load_dotenv(PROJECT_ROOT / ".env")


def load_gemini_api_key() -> str:
    """Load Gemini API key from GEMINI_API_KEY env var, falling back to local gemini.txt."""
    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    if env_key and env_key != "your_api_key_here":
        return env_key

    gemini_txt = PROJECT_ROOT / "gemini.txt"
    if gemini_txt.exists():
        lines = [
            line.strip()
            for line in gemini_txt.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if lines:
            return lines[-1]

    raise RuntimeError(
        "Missing GEMINI_API_KEY. Set GEMINI_API_KEY in .env or place the key in gemini.txt."
    )


@dataclass
class PluginConfig:
    api_key: str
    model: str = "gemini-decision-2"
    api_base_url: str = "https://generativelanguage.googleapis.com/v1beta/decisions"
    skin_name: str = "default"
    window_title_keywords: tuple[str, ...] = ("雀魂麻将", "Mahjong Soul", "Majsoul")
    poll_interval_ms: int = 120
    request_timeout_s: float = 8.0
    proxy: Optional[str] = None
    # Highlight second choice in amber if within this probability gap of Top 1
    close_call_threshold: float = 0.12
    # Focus on discard probabilities only by default (disable chi/pon/kan/skip button evaluation)
    enable_call_decisions: bool = False
    # Default False since default skin is 37/37 complete; set MAJSOUL_COLLECT_UNLABELED=1 when adding new skins
    auto_collect_unlabeled: bool = False

    @property
    def skin_dir(self) -> Path:
        return SKINS_DIR / self.skin_name

    @classmethod
    def from_env(cls) -> "PluginConfig":
        proxy = os.getenv("HTTPS_PROXY") or os.getenv("HTTP_PROXY") or None
        collect_env = os.getenv("MAJSOUL_COLLECT_UNLABELED", "0").strip().lower()
        return cls(
            api_key=load_gemini_api_key(),
            skin_name=os.getenv("MAJSOUL_SKIN", "default").strip() or "default",
            proxy=proxy,
            auto_collect_unlabeled=collect_env in ("1", "true", "yes"),
        )
