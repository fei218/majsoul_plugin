from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from ..models import ACTION_NAMES_ZH, ActionButton, BBox, GameState, TileDetection
from .layout import Layout16x9, extract_16x9_viewport
from .skin_mapper import SkinMapper


class BoardRecognizer:
    """
    Recognizes hand tiles, four-player rivers, dora indicators, and call prompts
    from a Steam MajSoul frame using the configured SkinMapper.
    """

    def __init__(
        self,
        skin_mapper: SkinMapper,
        layout: Optional[Layout16x9] = None,
        action_templates_dir: Optional[Path] = None,
        unlabeled_dir: Optional[Path] = None,
    ) -> None:
        self.skin_mapper = skin_mapper
        self.layout = layout or Layout16x9()
        self.action_templates: Dict[str, np.ndarray] = {}
        self.unlabeled_dir = unlabeled_dir
        self._unlabeled_faces_gray: List[np.ndarray] = []
        self._unlabeled_next_idx: int = 1
        if action_templates_dir and action_templates_dir.exists():
            self._load_action_templates(action_templates_dir)
        if unlabeled_dir is not None:
            self._init_unlabeled_cache(unlabeled_dir)

    def _init_unlabeled_cache(self, directory: Path) -> None:
        """Load any previously saved unlabeled crops so we never save duplicates."""
        if not directory.exists():
            return
        existing = sorted(directory.glob("unknown_*.png"))
        for p in existing:
            img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                norm = cv2.resize(img, (56, 80), interpolation=cv2.INTER_AREA)
                self._unlabeled_faces_gray.append(cv2.cvtColor(norm[11:72, 6:50], cv2.COLOR_BGR2GRAY))
            try:
                num = int(p.stem.split("_")[-1])
                self._unlabeled_next_idx = max(self._unlabeled_next_idx, num + 1)
            except ValueError:
                pass

    @property
    def unlabeled_count(self) -> int:
        return len(self._unlabeled_faces_gray)

    def _maybe_save_unlabeled(self, crop_bgr: np.ndarray) -> None:
        """Save a clean, non-duplicate unrecognized hand tile crop for quick labeling."""
        if self.unlabeled_dir is None or crop_bgr.size == 0:
            return
        # Cap at 40 files to avoid runaway saving during unusual UI screens
        if len(self._unlabeled_faces_gray) >= 40:
            return

        # Verify it is a clean tile face (bright white background + distinct ink variance)
        norm = cv2.resize(crop_bgr, (56, 80), interpolation=cv2.INTER_AREA)
        inner_gray = cv2.cvtColor(norm[11:72, 6:50], cv2.COLOR_BGR2GRAY)
        if float(np.std(inner_gray)) < 12.0:
            return

        # Deduplicate against already saved unknown crops
        search_gray = cv2.cvtColor(norm[7:76, 2:54], cv2.COLOR_BGR2GRAY)
        for saved_gray in self._unlabeled_faces_gray:
            score = float(cv2.matchTemplate(search_gray, saved_gray, cv2.TM_CCOEFF_NORMED).max())
            if score >= 0.85:
                return

        self.unlabeled_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.unlabeled_dir / f"unknown_{self._unlabeled_next_idx:03d}.png"
        ok, buf = cv2.imencode(".png", crop_bgr)
        if ok:
            buf.tofile(str(out_path))
            self._unlabeled_faces_gray.append(inner_gray)
            self._unlabeled_next_idx += 1

    def _load_action_templates(self, directory: Path) -> None:
        for img_path in directory.glob("*.png"):
            img = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                self.action_templates[img_path.stem] = img

    def recognize(self, frame_bgr: np.ndarray) -> Tuple[GameState, Tuple[int, int, int, int]]:
        """
        Analyze a full window/screen frame and return:
            (GameState, viewport_offset_rect=(off_x, off_y, vp_w, vp_h))
        """
        vp, vp_rect = extract_16x9_viewport(frame_bgr)
        vp_h, vp_w = vp.shape[:2]

        hand = self._recognize_hand(vp)
        open_melds = self._recognize_open_melds(vp) if len(hand) <= 11 else []
        dora = self._recognize_dora(vp)
        rivers = self._recognize_rivers(vp)
        actions = self._recognize_actions(vp)
        callable_tile, callable_seat = (
            self._recognize_callable_tile(vp) if actions else (None, None)
        )

        state = GameState(
            hand=hand,
            open_melds=open_melds,
            rivers=rivers,
            dora_indicators=dora,
            available_actions=actions,
            callable_tile=callable_tile,
            callable_seat=callable_seat,
            viewport_size=(vp_w, vp_h),
        )
        return state, vp_rect

    def _is_tile_present(self, crop_bgr: np.ndarray, require_aligned_edges: bool = False) -> bool:
        """Check whether a slot actually contains a bright white mahjong tile.
        When require_aligned_edges=True, also ensures left & right margins are on the tile
        (so a standing slot straddling the dark-blue tsumo gap is rejected cleanly)."""
        if crop_bgr.size == 0:
            return False
        hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
        white_mask = (hsv[:, :, 1] < 65) & (hsv[:, :, 2] > 165)
        if float(white_mask.mean()) <= 0.25:
            return False
        if require_aligned_edges:
            h, w = white_mask.shape
            mid_y0, mid_y1 = int(h * 0.20), int(h * 0.85)
            left_white = float(white_mask[mid_y0:mid_y1, int(w * 0.06) : max(int(w * 0.16), 2)].mean())
            right_white = float(white_mask[mid_y0:mid_y1, int(w * 0.84) : int(w * 0.94)].mean())
            if left_white < 0.35 or right_white < 0.35:
                return False
        return True

    def _detect_single_hand_slot(
        self,
        vp: np.ndarray,
        bbox: BBox,
        hover_dy: int,
        is_drawn: bool,
    ) -> Optional[Tuple[TileDetection, np.ndarray]]:
        """Detect and recognize a single hand slot (handling hovered-tile y-shift)."""
        x, y, w, h = bbox
        vp_h, vp_w = vp.shape[:2]
        if x < 0 or x + w > vp_w or y < 0 or y + h > vp_h:
            return None

        normal_crop = vp[y : y + h, x : x + w]
        normal_present = self._is_tile_present(normal_crop, require_aligned_edges=True)

        n_code, n_conf = (
            self.skin_mapper.match_tile(normal_crop) if normal_present else ("?", 0.0)
        )

        # Fast path: if normal position already matches cleanly, skip hover check (2x faster)
        if n_code != "?" and n_conf >= 0.78:
            active_y, code, conf, active_crop = y, n_code, n_conf, normal_crop
        else:
            hover_y = max(0, y - hover_dy)
            hover_crop = vp[hover_y : hover_y + h, x : x + w]
            hover_present = self._is_tile_present(hover_crop, require_aligned_edges=True)
            if not normal_present and not hover_present:
                return None
            h_code, h_conf = (
                self.skin_mapper.match_tile(hover_crop) if hover_present else ("?", 0.0)
            )
            if hover_present and h_conf > n_conf + 0.12:
                active_y, code, conf, active_crop = hover_y, h_code, h_conf, hover_crop
            else:
                active_y, code, conf, active_crop = y, n_code, n_conf, normal_crop

        det = TileDetection(
            code=code,
            bbox=(x, active_y, w, h),
            confidence=conf,
            is_drawn=is_drawn,
        )
        return det, active_crop

    def _recognize_hand(self, vp: np.ndarray) -> List[TileDetection]:
        """
        Recognize standing hand tiles + separated drawn (tsumo) tile.
        Supports both closed hands (13+1) and open-meld hands (10+1, 7+1, 4+1, 1+1),
        as well as immediately-after-call hands (11, 8, 5, 2 contiguous tiles).
        """
        vp_h, vp_w = vp.shape[:2]
        hover_dy = int(round(self.layout.hand_hover_shift_y * vp_h))
        detections: List[TileDetection] = []
        pending_unlabeled: List[np.ndarray] = []

        # 1. Scan contiguous standing hand tiles from left to right until the first gap
        for bbox in self.layout.standing_hand_slots(vp_w, vp_h):
            found = self._detect_single_hand_slot(vp, bbox, hover_dy, is_drawn=False)
            if found is None:
                break
            det, active_crop = found
            if det.code == "?" and self.unlabeled_dir is not None:
                pending_unlabeled.append(active_crop)
            detections.append(det)

        # 2. If standing count matches a valid waiting/pre-draw hand (13, 10, 7, 4, 1),
        #    check the separated tsumo slot right after the gap!
        standing_count = len(detections)
        if standing_count in (13, 10, 7, 4, 1):
            tsumo_bbox = self.layout.tsumo_slot_after(standing_count, vp_w, vp_h)
            tsumo_found = self._detect_single_hand_slot(vp, tsumo_bbox, hover_dy, is_drawn=True)
            if tsumo_found is not None:
                det, active_crop = tsumo_found
                if det.code == "?" and self.unlabeled_dir is not None:
                    pending_unlabeled.append(active_crop)
                detections.append(det)

        # Only collect unlabeled crops when we are genuinely inside an active match
        # (>= 6 tiles cleanly recognized, or >= 3 for 3-meld hands), preventing lobby pollution.
        recognized_count = sum(1 for t in detections if t.code != "?" and t.confidence >= 0.70)
        if recognized_count >= 6 and pending_unlabeled:
            for crop in pending_unlabeled:
                self._maybe_save_unlabeled(crop)

        return detections

    def _recognize_dora(self, vp: np.ndarray) -> List[TileDetection]:
        vp_h, vp_w = vp.shape[:2]
        dora_tiles: List[TileDetection] = []
        for x, y, w, h in self.layout.dora_slots(vp_w, vp_h):
            crop = vp[y : y + h, x : x + w]
            if not self._is_tile_present(crop):
                continue
            code, conf = self.skin_mapper.match_tile(crop)
            if code != "?":
                dora_tiles.append(TileDetection(code=code, bbox=(x, y, w, h), confidence=conf))
        return dora_tiles

    def _recognize_rivers(self, vp: np.ndarray) -> Dict[str, List[TileDetection]]:
        """
        Detect river tiles for all 4 seats by locating bright rectangular tile blobs
        inside each seat's river ROI and normalizing orientation upright before matching.
        """
        vp_h, vp_w = vp.shape[:2]
        seat_specs = [
            ("self", self.layout.river_self_roi, None),
            ("right", self.layout.river_right_roi, cv2.ROTATE_90_CLOCKWISE),
            ("across", self.layout.river_across_roi, cv2.ROTATE_180),
            ("left", self.layout.river_left_roi, cv2.ROTATE_90_COUNTERCLOCKWISE),
        ]

        rivers: Dict[str, List[TileDetection]] = {s: [] for s, _, _ in seat_specs}
        # Expected river tile size at 1920x1080 is roughly 42x58 px
        scale = vp_w / 1920.0
        min_area = int(900 * scale * scale)
        max_area = int(6500 * scale * scale)

        for seat, norm_roi, base_rot in seat_specs:
            rx, ry, rw, rh = self.layout.denorm_roi(norm_roi, vp_w, vp_h)
            roi = vp[ry : ry + rh, rx : rx + rw]
            if roi.size == 0:
                continue

            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            # River tiles are bright white/light-gray rectangles (slightly shaded vs hand tiles)
            mask = ((hsv[:, :, 1] < 65) & (hsv[:, :, 2] > 135)).astype(np.uint8) * 255
            # Slight erosion separates adjacent river tiles cleanly
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            mask = cv2.erode(mask, kernel, iterations=1)

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            candidates: List[Tuple[int, int, int, int]] = []
            for cnt in contours:
                bx, by, bw, bh = cv2.boundingRect(cnt)
                area = bw * bh
                if not (min_area <= area <= max_area):
                    continue
                aspect = bw / max(1.0, float(bh))
                if not (0.45 <= aspect <= 2.2):
                    continue
                candidates.append((bx, by, bw, bh))

            # Sort in discard order (row-major for self/across, column-major for left/right)
            if seat in ("self", "across"):
                candidates.sort(key=lambda b: (b[1] // max(1, int(45 * scale)), b[0]))
            else:
                candidates.sort(key=lambda b: (b[0] // max(1, int(45 * scale)), b[1]))

            for bx, by, bw, bh in candidates:
                crop = roi[by : by + bh, bx : bx + bw]
                if base_rot is not None:
                    crop = cv2.rotate(crop, base_rot)

                # Check if rotated sideways (riichi tile)
                ch, cw = crop.shape[:2]
                is_rotated = cw > ch * 1.15
                if is_rotated:
                    # Try both 90-degree rotations and take the higher match score
                    c1, s1 = self.skin_mapper.match_tile(cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE))
                    c2, s2 = self.skin_mapper.match_tile(cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE))
                    code, conf = (c1, s1) if s1 >= s2 else (c2, s2)
                else:
                    code, conf = self.skin_mapper.match_tile(crop)

                if code != "?":
                    rivers[seat].append(
                        TileDetection(
                            code=code,
                            bbox=(rx + bx, ry + by, bw, bh),
                            confidence=conf,
                            is_rotated=is_rotated,
                        )
                    )
        return rivers

    def _recognize_actions(self, vp: np.ndarray) -> List[ActionButton]:
        """Detect visible action buttons (吃/碰/杠/立直/和/跳过) inside the action strip."""
        if not self.action_templates:
            return []
        vp_h, vp_w = vp.shape[:2]
        rx, ry, rw, rh = self.layout.denorm_roi(self.layout.action_strip_roi, vp_w, vp_h)
        strip = vp[ry : ry + rh, rx : rx + rw]
        if strip.size == 0:
            return []

        scale = vp_w / 1920.0
        found: List[ActionButton] = []
        for action_name, tmpl in self.action_templates.items():
            th, tw = tmpl.shape[:2]
            stw = max(10, int(round(tw * scale)))
            sth = max(10, int(round(th * scale)))
            if stw >= strip.shape[1] or sth >= strip.shape[0]:
                continue
            scaled_tmpl = cv2.resize(tmpl, (stw, sth), interpolation=cv2.INTER_AREA)
            res = cv2.matchTemplate(strip, scaled_tmpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if max_val >= 0.72:
                found.append(
                    ActionButton(
                        action=action_name,
                        label=ACTION_NAMES_ZH.get(action_name, action_name),
                        bbox=(rx + max_loc[0], ry + max_loc[1], stw, sth),
                        confidence=float(max_val),
                    )
                )
        found.sort(key=lambda b: b.bbox[0])
        return found

    def _recognize_open_melds(self, vp: np.ndarray) -> List[TileDetection]:
        """Recognize self open-meld tiles in the bottom-right corner."""
        vp_h, vp_w = vp.shape[:2]
        # Bottom-right meld strip at canonical 1920x1080: x=[1080..1860], y=[935..1075]
        x0, x1 = int(vp_w * (1080 / 1920.0)), int(vp_w * (1860 / 1920.0))
        y0, y1 = int(vp_h * (935 / 1080.0)), int(vp_h * (1075 / 1080.0))
        roi = vp[y0:y1, x0:x1]
        if roi.size == 0:
            return []

        scale = vp_w / 1920.0
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = ((hsv[:, :, 1] < 55) & (hsv[:, :, 2] > 165)).astype(np.uint8) * 255
        mask = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        min_area = int(1200 * scale * scale)
        max_area = int(12000 * scale * scale)
        max_h = int(105 * scale)  # Exclude taller standing hand tiles (~135px)

        boxes: List[BBox] = []
        for c in cnts:
            bx, by, bw, bh = cv2.boundingRect(c)
            if min_area <= bw * bh <= max_area and bh <= max_h:
                boxes.append((bx, by, bw, bh))
        boxes.sort(key=lambda b: b[0])

        melds: List[TileDetection] = []
        for bx, by, bw, bh in boxes:
            crop = roi[by : by + bh, bx : bx + bw]
            is_rot = bw > bh * 1.12
            code, conf = self.skin_mapper.match_tile_relaxed(crop, try_rotations=is_rot)
            if code != "?":
                melds.append(
                    TileDetection(
                        code=code,
                        bbox=(x0 + bx, y0 + by, bw, bh),
                        confidence=conf,
                        is_rotated=is_rot,
                    )
                )
        return melds

    def _recognize_callable_tile(
        self, vp: np.ndarray
    ) -> Tuple[Optional[TileDetection], Optional[str]]:
        """
        Locate the neon-green glowing opponent discard that triggered the current call prompt.
        Only called when action buttons are visible.
        """
        vp_h, vp_w = vp.shape[:2]
        # Normalize to 1920x1080 internally for stable contour thresholds
        vp1080 = (
            vp
            if (vp_w == 1920 and vp_h == 1080)
            else cv2.resize(vp, (1920, 1080), interpolation=cv2.INTER_AREA)
        )
        zone = vp1080[110:740, 500:1450]
        hsv = cv2.cvtColor(zone, cv2.COLOR_BGR2HSV)
        glow = (
            (hsv[:, :, 0] >= 42)
            & (hsv[:, :, 0] <= 92)
            & (hsv[:, :, 1] > 60)
            & (hsv[:, :, 2] > 180)
        ).astype(np.uint8) * 255
        glow = cv2.dilate(glow, np.ones((7, 7), np.uint8), iterations=1)
        cnts, _ = cv2.findContours(glow, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None, None

        best_glow = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(best_glow) < 80:
            return None, None

        gx, gy, gw, gh = cv2.boundingRect(best_glow)
        cx, cy = gx + 500 + gw // 2, gy + 110 + gh // 2

        if cx < 770:
            seat = "left"
        elif cx > 1150:
            seat = "right"
        elif cy < 340:
            seat = "across"
        else:
            seat = "self"

        # Find the closest bright river tile rectangle within a 180x180 neighborhood
        nx0, ny0 = max(0, cx - 90), max(0, cy - 90)
        nx1, ny1 = min(1920, cx + 90), min(1080, cy + 90)
        nb = vp1080[ny0:ny1, nx0:nx1]
        nhsv = cv2.cvtColor(nb, cv2.COLOR_BGR2HSV)
        wmask = ((nhsv[:, :, 1] < 65) & (nhsv[:, :, 2] > 145)).astype(np.uint8) * 255
        wmask = cv2.erode(wmask, np.ones((3, 3), np.uint8), iterations=1)
        tcnts, _ = cv2.findContours(wmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        cands: List[Tuple[float, int, int, int, int]] = []
        for tc in tcnts:
            tx, ty, tw, th = cv2.boundingRect(tc)
            if 1200 < tw * th < 9000 and 0.45 <= tw / max(1, th) <= 2.2:
                tcx, tcy = nx0 + tx + tw // 2, ny0 + ty + th // 2
                dist = ((tcx - cx) ** 2 + (tcy - cy) ** 2) ** 0.5
                cands.append((dist, nx0 + tx, ny0 + ty, tw, th))

        if not cands:
            return None, seat

        cands.sort(key=lambda item: item[0])
        _, tx, ty, tw, th = cands[0]
        crop = vp1080[ty : ty + th, tx : tx + tw]
        code, conf = self.skin_mapper.match_tile_relaxed(crop, try_rotations=True)
        if code == "?":
            return None, seat

        sx, sy = vp_w / 1920.0, vp_h / 1080.0
        bbox = (int(round(tx * sx)), int(round(ty * sy)), int(round(tw * sx)), int(round(th * sy)))
        return TileDetection(code=code, bbox=bbox, confidence=conf), seat
