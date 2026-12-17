from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# Canonical tile normalization:
# Both template and query crops are first resized to FULL_TILE_SIZE (exact 1:1 scale),
# then template slices a tighter inner window while query slices a ±4px wider window
# so cv2.matchTemplate tolerates 3D perspective shifts without any scale distortion.
FULL_TILE_SIZE = (56, 80)  # (width, height)


def _crop_inner_face(tile_bgr: np.ndarray, is_template: bool = False) -> np.ndarray:
    """Normalize tile to FULL_TILE_SIZE and slice inner glyph region at 1:1 scale."""
    norm = cv2.resize(tile_bgr, FULL_TILE_SIZE, interpolation=cv2.INTER_AREA)
    if is_template:
        return norm[11:72, 6:50]   # 44x61
    return norm[7:76, 2:54]        # 52x69 (±4px shift tolerance)


class SkinMapper:
    """
    Maps tile face images from a specific MajSoul tile skin directory
    (e.g. skins/default/tiles/*.png) to canonical Mahjong tile codes.
    """

    def __init__(self, skin_dir: Path, match_threshold: float = 0.62) -> None:
        self.skin_dir = skin_dir
        self.match_threshold = match_threshold
        self.skin_name = skin_dir.name
        self.templates_gray: Dict[str, List[np.ndarray]] = {}
        self.templates_bgr: Dict[str, List[np.ndarray]] = {}
        self.alias_map: Dict[str, str] = {}
        self.load()

    def load(self) -> None:
        self.templates_gray.clear()
        self.templates_bgr.clear()
        self.alias_map.clear()

        manifest_path = self.skin_dir / "manifest.json"
        if manifest_path.exists():
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.alias_map = data.get("aliases", {})

        tiles_dir = self.skin_dir / "tiles"
        if not tiles_dir.exists():
            return

        for img_path in sorted(tiles_dir.glob("*.png")):
            raw = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if raw is None:
                continue
            # Support multiple variants per tile, e.g. 2p.png, 2p_v2.png
            stem = img_path.stem.split("_")[0]
            code = self.alias_map.get(stem, stem)
            face_bgr = _crop_inner_face(raw, is_template=True)
            face_gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
            self.templates_bgr.setdefault(code, []).append(face_bgr)
            self.templates_gray.setdefault(code, []).append(face_gray)

    @property
    def loaded_codes(self) -> List[str]:
        return sorted(self.templates_gray.keys())

    def match_tile(self, crop_bgr: np.ndarray) -> Tuple[str, float]:
        """
        Match a single upright tile crop against the loaded skin library.
        Returns (tile_code, confidence). Returns ("?", score) if below threshold.
        """
        if not self.templates_gray or crop_bgr.size == 0:
            return "?", 0.0

        face_bgr = _crop_inner_face(crop_bgr, is_template=False)
        face_gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)

        # Quick check for blank white dragon (5z), tolerating diagonal glossy sheen
        gray_std = float(np.std(face_gray))
        gray_mean = float(np.mean(face_gray))
        gray_p10 = float(np.percentile(face_gray, 10))
        if (gray_std < 10.0 and gray_mean > 145.0) or (gray_p10 > 185.0 and gray_std < 22.0):
            return "5z", 0.99

        # Stage 1: fast grayscale NCC across all templates
        gray_candidates: List[Tuple[float, str, int]] = []
        for code, tmpl_list in self.templates_gray.items():
            if code == "5z":
                continue
            for idx, tmpl_gray in enumerate(tmpl_list):
                score_g = float(cv2.matchTemplate(face_gray, tmpl_gray, cv2.TM_CCOEFF_NORMED).max())
                gray_candidates.append((score_g, code, idx))

        if not gray_candidates:
            return "?", 0.0

        # Stage 2: refine only Top 3 grayscale candidates with color correlation
        gray_candidates.sort(key=lambda x: x[0], reverse=True)
        best_code = "?"
        best_score = -1.0
        for score_g, code, idx in gray_candidates[:3]:
            tmpl_bgr = self.templates_bgr[code][idx]
            score_c = float(cv2.matchTemplate(face_bgr, tmpl_bgr, cv2.TM_CCOEFF_NORMED).max())
            score = 0.65 * score_g + 0.35 * score_c
            if score > best_score:
                best_score = score
                best_code = code

        if best_score < self.match_threshold:
            return "?", max(0.0, best_score)

        # Disambiguate red five (0m/0p/0s) vs normal five (5m/5p/5s) by red pixel dominance
        if best_code in ("5m", "5p", "5s", "0m", "0p", "0s"):
            suit = best_code[1]
            if self._is_red_dora(face_bgr):
                best_code = f"0{suit}"
            else:
                best_code = f"5{suit}"

        return best_code, best_score

    @staticmethod
    def _is_red_dora(face_bgr: np.ndarray) -> bool:
        """Detect red-dora tile by checking high proportion of saturated red ink."""
        hsv = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2HSV)
        red_mask = ((hsv[:, :, 0] < 12) | (hsv[:, :, 0] > 168)) & (hsv[:, :, 1] > 100) & (hsv[:, :, 2] > 80)
        ink_mask = hsv[:, :, 2] < 200
        ink_count = int(ink_mask.sum())
        if ink_count < 30:
            return False
        red_ratio = float(red_mask.sum()) / float(ink_count)
        return red_ratio > 0.65
