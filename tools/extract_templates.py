"""
Extract tile and action button templates into skins/<skin>/ from MajSoul screenshots.

Usage:
  1. Bootstrap default skin from the 3 provided screenshots:
       python tools/extract_templates.py --bootstrap
  2. Extract hand tiles from any new screenshot by passing comma-separated codes:
       python tools/extract_templates.py --image path/to/shot.png --hand 1m,2m,3m,... --skin default
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import PROJECT_ROOT, SKINS_DIR
from src.vision.layout import Layout16x9, extract_16x9_viewport


def save_png(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    if ok:
        buf.tofile(str(path))


def extract_hand_from_image(
    image_path: Path,
    hand_codes: list[str],
    out_dir: Path,
    hover_indices: set[int] | None = None,
) -> int:
    hover_indices = hover_indices or set()
    raw = cv2.imdecode(np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if raw is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    vp, _ = extract_16x9_viewport(raw)
    vp_h, vp_w = vp.shape[:2]
    layout = Layout16x9()
    slots = layout.hand_slots(vp_w, vp_h)
    hover_dy = int(round(layout.hand_hover_shift_y * vp_h))

    saved = 0
    for idx, code in enumerate(hand_codes):
        if idx >= len(slots) or not code or code == "_":
            continue
        (x, y, w, h), _ = slots[idx]
        if idx in hover_indices:
            y = max(0, y - hover_dy)
        crop = vp[y : y + h, x : x + w]
        target = out_dir / f"{code}.png"
        if not target.exists():
            save_png(target, crop)
            saved += 1
    return saved


def bootstrap_default_skin() -> None:
    tiles_dir = SKINS_DIR / "default" / "tiles"
    actions_dir = SKINS_DIR / "default" / "actions"
    tiles_dir.mkdir(parents=True, exist_ok=True)
    actions_dir.mkdir(parents=True, exist_ok=True)

    # Known hands from 游戏截图1/2/3.jpg (default tile skin)
    jobs = [
        (
            PROJECT_ROOT / "游戏截图1.jpg",
            ["2p", "2p", "4p", "4p", "7p", "1s", "2s", "8s", "9s", "5z", "5z", "6z", "7z", "2p"],
            {12},  # 7z (中) is hovered upward in shot 1
        ),
        (
            PROJECT_ROOT / "游戏截图2.jpg",
            ["2p", "2p", "2p", "4p", "4p", "6p", "1s", "1s", "1s", "8s", "9s", "5z", "5z", "5z"],
            set(),
        ),
        (
            PROJECT_ROOT / "游戏截图3.jpg",
            ["2p", "2p", "2p", "4p", "4p", "4p", "1s", "1s", "1s", "3z", "5z", "5z", "5z"],
            set(),
        ),
    ]

    total = 0
    for img_path, codes, hovered in jobs:
        if img_path.exists():
            n = extract_hand_from_image(img_path, codes, tiles_dir, hovered)
            print(f"Extracted {n} new tile templates from {img_path.name}")
            total += n

    # Also extract visible action buttons from shot 2 (立直, 跳过) and shot 3 (和)
    shot2 = PROJECT_ROOT / "游戏截图2.jpg"
    if shot2.exists():
        raw2 = cv2.imdecode(np.fromfile(str(shot2), dtype=np.uint8), cv2.IMREAD_COLOR)
        vp2, _ = extract_16x9_viewport(raw2)
        # Coordinates calibrated at 1920x1080
        save_png(actions_dir / "riichi.png", vp2[750:840, 895:1095])
        save_png(actions_dir / "skip.png", vp2[750:840, 1135:1335])
        print("Extracted action templates: riichi, skip")

    shot3 = PROJECT_ROOT / "游戏截图3.jpg"
    if shot3.exists():
        raw3 = cv2.imdecode(np.fromfile(str(shot3), dtype=np.uint8), cv2.IMREAD_COLOR)
        vp3, _ = extract_16x9_viewport(raw3)
        save_png(actions_dir / "ron.png", vp3[750:840, 910:1100])
        print("Extracted action template: ron")

    # Also extract dora indicator 2z (南) from shot 1 top-left
    shot1 = PROJECT_ROOT / "游戏截图1.jpg"
    if shot1.exists():
        raw1 = cv2.imdecode(np.fromfile(str(shot1), dtype=np.uint8), cv2.IMREAD_COLOR)
        vp1, _ = extract_16x9_viewport(raw1)
        layout = Layout16x9()
        dx, dy, dw, dh = layout.dora_slots(vp1.shape[1], vp1.shape[0])[0]
        if not (tiles_dir / "2z.png").exists():
            save_png(tiles_dir / "2z.png", vp1[dy : dy + dh, dx : dx + dw])
            print("Extracted 2z (南) from dora indicator")

    existing = sorted(p.stem for p in tiles_dir.glob("*.png"))
    print(f"\nDefault skin now has {len(existing)} tile templates: {', '.join(existing)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract MajSoul skin templates.")
    parser.add_argument("--bootstrap", action="store_true", help="Bootstrap default skin from sample shots")
    parser.add_argument("--image", type=Path, help="Path to screenshot")
    parser.add_argument("--hand", type=str, help="Comma-separated tile codes for hand slots (use _ to skip)")
    parser.add_argument("--skin", type=str, default="default", help="Target skin folder name")
    args = parser.parse_args()

    if args.bootstrap:
        bootstrap_default_skin()
        return

    if args.image and args.hand:
        codes = [c.strip() for c in args.hand.split(",")]
        out_dir = SKINS_DIR / args.skin / "tiles"
        n = extract_hand_from_image(args.image, codes, out_dir)
        print(f"Saved {n} new templates to {out_dir}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
