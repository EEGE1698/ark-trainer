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
RULES_PATH = Path(__import__("os").getenv("GARRISON_RULES", str(ROOT / "rules.json")))
SAFETY_PATH = Path(__import__("os").getenv("GARRISON_SAFETY", str(ROOT / "safety.json")))

_CACHE: dict[str, Any] = {}
_TEMPLATE_CACHE: dict[str, np.ndarray] = {}


def _load_json(path: Path) -> dict[str, Any]:
    key = str(path.resolve())
    if key not in _CACHE:
        with path.open("r", encoding="utf-8") as f:
            _CACHE[key] = json.load(f)
    return _CACHE[key]


def _template(path_str: str) -> np.ndarray | None:
    path = Path(path_str)
    if not path.is_absolute():
        path = ROOT / path
    key = str(path.resolve())
    if key not in _TEMPLATE_CACHE:
        img = cv2.imread(key, cv2.IMREAD_COLOR)
        if img is None:
            return None
        _TEMPLATE_CACHE[key] = img
    return _TEMPLATE_CACHE[key]


def _template_check(frame: np.ndarray, check: dict[str, Any]) -> bool:
    tpl = _template(check["template"])
    if tpl is None:
        return False
    return match.find(frame, tpl, tuple(check.get("roi")) if check.get("roi") else None, float(check.get("threshold", 0.85))) is not None


def _text_check(frame: np.ndarray, check: dict[str, Any]) -> bool:
    result = ocr.read(frame, [tuple(check["roi"])])
    text = result[0][0] if result else ""
    needles = [str(x) for x in check.get("contains", [])]
    return any(n in text for n in needles)


def _check_group(frame: np.ndarray, rule: dict[str, Any]) -> bool:
    checks = rule.get("templates", [])
    text_checks = rule.get("texts", [])
    results: list[bool] = []
    results.extend(_template_check(frame, c) for c in checks)
    results.extend(_text_check(frame, c) for c in text_checks)
    if not results:
        return False
    return any(results) if rule.get("logic", "any") == "any" else all(results)


def which(frame: np.ndarray) -> str:
    """Return one of the configured screen labels; unknown means no match."""
    rules = _load_json(RULES_PATH).get("rules", [])
    for rule in sorted(rules, key=lambda r: int(r.get("priority", 0)), reverse=True):
        if _check_group(frame, rule):
            return str(rule["name"])
    return "unknown"


def safety_keywords() -> list[str]:
    return list(_load_json(SAFETY_PATH).get("forbidden_text", ["源石", "購買", "確認支付"]))


def has_forbidden_purchase_dialog(frame: np.ndarray) -> tuple[bool, str]:
    cfg = _load_json(SAFETY_PATH)
    for check in cfg.get("templates", []):
        if _template_check(frame, check):
            return True, f"template:{check.get('template')}"
    roi = cfg.get("ocr_roi")
    if roi:
        text, score = ocr.read(frame, [tuple(roi)])[0]
        if score >= float(cfg.get("ocr_score", 0.60)):
            for keyword in safety_keywords():
                if keyword in text:
                    return True, f"text:{keyword}"
    return False, ""


def _main() -> int:
    ap = argparse.ArgumentParser(description="screen.py benchmark")
    ap.add_argument("--image", required=True)
    args = ap.parse_args()
    frame = cv2.imread(args.image, cv2.IMREAD_COLOR)
    t0 = time.perf_counter()
    result = which(frame)
    danger, reason = has_forbidden_purchase_dialog(frame)
    dt = (time.perf_counter() - t0) * 1000
    print(f"screen={dt:.2f} ms state={result} danger={danger} reason={reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
