from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

Rect = tuple[int, int, int, int]
Match = tuple[int, int, int, int, float]


def _roi(roi: Rect | None, shape: tuple[int, ...]) -> Rect:
    h, w = shape[:2]
    if roi is None:
        return 0, 0, w, h
    x, y, rw, rh = map(int, roi)
    x = max(0, min(w, x))
    y = max(0, min(h, y))
    rw = max(0, min(w - x, rw))
    rh = max(0, min(h - y, rh))
    return x, y, rw, rh


def _gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _load_template(template: np.ndarray | str | Path) -> np.ndarray:
    if isinstance(template, (str, Path)):
        image = cv2.imread(str(template), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(template)
        return image
    return np.asarray(template)


def find(frame: np.ndarray, template: np.ndarray | str | Path, roi: Rect | None, threshold: float = 0.85) -> Match | None:
    """TM_CCOEFF_NORMED. Coordinates returned in full-screen space."""
    x, y, w, h = _roi(roi, frame.shape)
    crop = frame[y:y+h, x:x+w]
    tpl = _load_template(template)
    if crop.size == 0:
        return None
    crop_g = _gray(crop)
    tpl_g = _gray(tpl)
    th, tw = tpl_g.shape[:2]
    if th > crop_g.shape[0] or tw > crop_g.shape[1]:
        return None
    if float(np.std(tpl_g)) < 1e-6:
        return None
    result = cv2.matchTemplate(crop_g, tpl_g, cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(result)
    if score < float(threshold):
        return None
    return int(x + loc[0]), int(y + loc[1]), int(tw), int(th), float(score)


def _overlap(a: Match, b: Match) -> bool:
    ax, ay, aw, ah, _ = a
    bx, by, bw, bh, _ = b
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    return ix1 < ix2 and iy1 < iy2


def find_all(frame: np.ndarray, template: np.ndarray | str | Path, roi: Rect | None, threshold: float = 0.85) -> list[Match]:
    x, y, w, h = _roi(roi, frame.shape)
    crop = frame[y:y+h, x:x+w]
    tpl = _load_template(template)
    crop_g = _gray(crop)
    tpl_g = _gray(tpl)
    th, tw = tpl_g.shape[:2]
    if crop_g.size == 0 or th > crop_g.shape[0] or tw > crop_g.shape[1]:
        return []
    if float(np.std(tpl_g)) < 1e-6:
        return []
    result = cv2.matchTemplate(crop_g, tpl_g, cv2.TM_CCOEFF_NORMED)
    kept: list[Match] = []
    threshold = float(threshold)
    # Repeated minMaxLoc is fast because the heavy scan stays in OpenCV.
    # Each accepted rectangle is zeroed out, so every returned hit is disjoint.
    while True:
        _min, score, _min_loc, loc = cv2.minMaxLoc(result)
        if score < threshold:
            break
        item = (int(x + loc[0]), int(y + loc[1]), int(tw), int(th), float(score))
        kept.append(item)
        x0, y0 = int(loc[0]), int(loc[1])
        result[y0:y0+th, x0:x0+tw] = -1.0
    return kept


def _main() -> int:
    ap = argparse.ArgumentParser(description="match.py benchmark")
    ap.add_argument("--image", required=True)
    ap.add_argument("--template", required=True)
    ap.add_argument("--roi", default=None, help="x,y,w,h")
    ap.add_argument("--threshold", type=float, default=0.85)
    args = ap.parse_args()
    frame = cv2.imread(args.image, cv2.IMREAD_COLOR)
    roi = tuple(map(int, args.roi.split(","))) if args.roi else None
    t0 = time.perf_counter()
    result = find(frame, args.template, roi, args.threshold)
    dt1 = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    results = find_all(frame, args.template, roi, args.threshold)
    dt2 = (time.perf_counter() - t0) * 1000
    print(f"find={dt1:.2f} ms result={result}")
    print(f"find_all={dt2:.2f} ms count={len(results)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
