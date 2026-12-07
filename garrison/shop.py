from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import match, ocr

ROOT = Path(__file__).resolve().parent
LAYOUT_PATH = Path(__import__("os").getenv("GARRISON_SHOP_LAYOUT", str(ROOT / "shop_layout.json")))
_TEMPLATE_CACHE: dict[str, np.ndarray] = {}
_CONFIG: dict[str, Any] | None = None


def _cfg() -> dict[str, Any]:
    global _CONFIG
    if _CONFIG is None:
        with LAYOUT_PATH.open("r", encoding="utf-8") as f:
            _CONFIG = json.load(f)
    return _CONFIG


def _read_number(frame: np.ndarray, region: Any) -> int | None:
    return ocr.read_number(frame, tuple(region)) if region else None


def _read_text(frame: np.ndarray, region: Any) -> tuple[str | None, float | None]:
    if not region:
        return None, None
    text, score = ocr.read(frame, [tuple(region)])[0]
    return (text if text else None), (score if text else None)


def _template(path: str) -> np.ndarray | None:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    key = str(p.resolve())
    if key not in _TEMPLATE_CACHE:
        img = cv2.imread(key, cv2.IMREAD_COLOR)
        if img is None:
            return None
        _TEMPLATE_CACHE[key] = img
    return _TEMPLATE_CACHE[key]


def _has_template(frame: np.ndarray, item: dict[str, Any]) -> bool | None:
    path = item.get("template")
    if not path or not item.get("roi"):
        return None
    tpl = _template(path)
    if tpl is None:
        return None
    return match.find(frame, tpl, tuple(item["roi"]), float(item.get("threshold", 0.85))) is not None


def _parse_shop_slot(frame: np.ndarray, spec: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    name, name_score = _read_text(frame, spec.get("name_roi"))
    cost = _read_number(frame, spec.get("cost_roi"))
    tier = None
    if spec.get("tier_rois"):
        for tier_value, roi in spec["tier_rois"]:
            val = _has_template(frame, {"template": spec.get("tier_template", ""), "roi": roi, "threshold": spec.get("tier_threshold", 0.85)}) if spec.get("tier_template") else None
            if val:
                tier = int(tier_value)
                break
    locked = None
    if spec.get("lock_template") and spec.get("lock_roi"):
        locked = _has_template(frame, {"template": spec["lock_template"], "roi": spec["lock_roi"], "threshold": spec.get("lock_threshold", 0.85)})
    center = tuple(spec["center"]) if spec.get("center") else None
    if name is None:
        errors.append(f"shop[{spec.get('slot')}].name")
    if cost is None:
        errors.append(f"shop[{spec.get('slot')}].cost")
    if center is None:
        errors.append(f"shop[{spec.get('slot')}].center")
    return {
        "slot": spec.get("slot"),
        "name": name,
        "tier": tier,
        "cost": cost,
        "locked": locked,
        "center": center,
        "_name_score": name_score,
    }, errors


def parse_shop(frame: np.ndarray) -> dict[str, Any]:
    cfg = _cfg()
    errors: list[str] = []
    basic = cfg.get("basic", {})
    round_no = _read_number(frame, basic.get("round_roi"))
    funds = _read_number(frame, basic.get("funds_roi"))
    life = _read_number(frame, basic.get("life_roi"))
    level = _read_number(frame, basic.get("level_roi"))
    refresh_cost = _read_number(frame, basic.get("refresh_cost_roi"))
    upgrade_cost = _read_number(frame, basic.get("upgrade_cost_roi"))
    for key, value in [("round", round_no), ("funds", funds), ("life", life), ("level", level), ("refresh_cost", refresh_cost), ("upgrade_cost", upgrade_cost)]:
        if value is None:
            errors.append(key)

    slots: list[dict[str, Any]] = []
    for spec in cfg.get("shop_slots", []):
        item, item_errors = _parse_shop_slot(frame, spec)
        slots.append({k: v for k, v in item.items() if not k.startswith("_")})
        errors.extend(item_errors)

    bench: list[dict[str, Any]] = []
    for spec in cfg.get("bench", []):
        name, _score = _read_text(frame, spec.get("name_roi"))
        center = tuple(spec["center"]) if spec.get("center") else None
        if name is None:
            errors.append(f"bench[{spec.get('slot', '?')}].name")
        if center is None:
            errors.append(f"bench[{spec.get('slot', '?')}].center")
        bench.append({"name": name, "center": center})

    field: list[dict[str, Any]] = []
    for spec in cfg.get("field", []):
        name, _score = _read_text(frame, spec.get("name_roi"))
        tile = tuple(spec["tile"]) if spec.get("tile") else None
        if name is None:
            errors.append(f"field[{spec.get('slot', '?')}].name")
        if tile is None:
            errors.append(f"field[{spec.get('slot', '?')}].tile")
        field.append({"name": name, "tile": tile})

    return {
        "round": round_no,
        "funds": funds,
        "life": life,
        "level": level,
        "refresh_cost": refresh_cost,
        "upgrade_cost": upgrade_cost,
        "shop": slots,
        "bench": bench,
        "field": field,
        "_read_errors": errors,
    }


def _main() -> int:
    ap = argparse.ArgumentParser(description="shop.py benchmark")
    ap.add_argument("--image", required=True)
    args = ap.parse_args()
    frame = cv2.imread(args.image, cv2.IMREAD_COLOR)
    t0 = time.perf_counter()
    result = parse_shop(frame)
    dt = (time.perf_counter() - t0) * 1000
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"shop_parse={dt:.2f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
