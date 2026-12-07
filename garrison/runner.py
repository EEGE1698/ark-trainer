from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    from . import capture, screen, shop, touch
    from .policy import decide
except ImportError:
    import capture, screen, shop, touch  # type: ignore
    from policy import decide  # type: ignore

ROOT = Path(__file__).resolve().parent
LOG_ROOT = Path(os.getenv("GARRISON_LOG_ROOT", str(ROOT / "logs")))
POST_ACTION_DELAY_S = float(os.getenv("GARRISON_POST_ACTION_DELAY_S", "0.10"))
RECAPTURE_DELAY_S = float(os.getenv("GARRISON_RECAPTURE_DELAY_S", "0.05"))
MAX_ERRORS = int(os.getenv("GARRISON_MAX_CONSECUTIVE_ERRORS", "20"))


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return None
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items() if k != "frame"}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _save_round(log_dir: Path, round_no: int, frame: np.ndarray, payload: dict[str, Any]) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    image_path = log_dir / f"round_{round_no:04d}.jpg"
    small = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(image_path), small, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    with (log_dir / f"round_{round_no:04d}.json").open("w", encoding="utf-8") as f:
        json.dump(_jsonable(payload), f, ensure_ascii=False, indent=2)


def _validate_actions(actions: list[dict]) -> None:
    for action in actions:
        typ = action.get("type")
        if typ == "tap":
            touch._validate_xy(action["x"], action["y"])
        elif typ == "drag":
            touch._validate_xy(action["x1"], action["y1"])
            touch._validate_xy(action["x2"], action["y2"])
            if not 1 <= int(action.get("ms", 200)) <= 2000:
                raise ValueError("drag ms out of range")
        elif typ in {"long_press", "longpress"}:
            touch._validate_xy(action["x"], action["y"])
            if not 1 <= int(action.get("ms", 500)) <= 5000:
                raise ValueError("long_press ms out of range")
        else:
            raise ValueError(f"Unknown action type: {typ}")


def _run_once(frame: np.ndarray, dry_run: bool, state_meta: dict[str, Any]) -> tuple[str, list[dict], dict[str, Any]]:
    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    danger, reason = screen.has_forbidden_purchase_dialog(frame)
    timings["safety_ms"] = (time.perf_counter() - t0) * 1000
    if danger:
        return "blocked_purchase", [], {"danger_reason": reason, "timings": timings}

    t0 = time.perf_counter()
    current = screen.which(frame)
    timings["which_ms"] = (time.perf_counter() - t0) * 1000
    if current in {"popup", "unknown", "game_over"}:
        return current, [], {"timings": timings}

    parsed: dict[str, Any] = {}
    if current == "shop":
        t0 = time.perf_counter()
        parsed = shop.parse_shop(frame)
        timings["shop_ms"] = (time.perf_counter() - t0) * 1000
        if parsed.get("_read_errors"):
            return current, [], {"read_errors": parsed["_read_errors"], "parsed": parsed, "timings": timings}

    state = {
        "screen": current,
        "data": parsed,
        "frame": frame,
        "meta": state_meta,
    }
    t0 = time.perf_counter()
    actions = decide(state)
    timings["policy_ms"] = (time.perf_counter() - t0) * 1000
    if actions is None:
        actions = []
    if not isinstance(actions, list):
        raise ValueError("policy.decide() must return list[action]")
    _validate_actions(actions)

    if dry_run:
        return current, actions, {"parsed": parsed, "timings": timings, "dry_run": True}

    t0 = time.perf_counter()
    touch.batch(actions)
    timings["touch_ms"] = (time.perf_counter() - t0) * 1000
    time.sleep(POST_ACTION_DELAY_S)
    return current, actions, {"parsed": parsed, "timings": timings, "dry_run": False}


def run(dry_run: bool = False, image_path: str | None = None, once: bool = False) -> int:
    start = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = LOG_ROOT / f"game_{start}"
    round_seq = 0
    last_round_value = object()
    last_state = None
    errors = 0

    while True:
        cycle_start = time.perf_counter()
        try:
            frame = capture.load_test_image(image_path) if image_path else capture.get_frame()
            state, actions, info = _run_once(frame, dry_run, {"last_screen": last_state})
            errors = 0

            parsed = info.get("parsed", {})
            round_value = parsed.get("round") if isinstance(parsed, dict) else None
            if state == "shop" and round_value is not None and round_value != last_round_value:
                round_seq += 1
                last_round_value = round_value
                info["round_value"] = round_value
                info["cycle_ms"] = (time.perf_counter() - cycle_start) * 1000
                info["actions"] = actions
                info["screen"] = state
                _save_round(log_dir, round_seq, frame, info)

            print(json.dumps({
                "screen": state,
                "actions": actions,
                "ms": round((time.perf_counter() - cycle_start) * 1000, 2),
                **({"error": info["read_errors"]} if "read_errors" in info else {}),
                **({"blocked": info["danger_reason"]} if "danger_reason" in info else {}),
            }, ensure_ascii=False))

            if state == "game_over":
                return 0
            last_state = state
            if image_path or once:
                return 0
            time.sleep(RECAPTURE_DELAY_S)
        except KeyboardInterrupt:
            print("stopped by user")
            return 0
        except Exception as exc:
            errors += 1
            print(f"runner error {errors}/{MAX_ERRORS}: {exc}", file=sys.stderr)
            if os.getenv("GARRISON_DEBUG", "0") == "1":
                traceback.print_exc()
            if errors >= MAX_ERRORS:
                return 2
            time.sleep(RECAPTURE_DELAY_S)


def _main() -> int:
    ap = argparse.ArgumentParser(description="Garrison Protocol runner")
    ap.add_argument("--dry-run", action="store_true", help="Read/decide only; never touch")
    ap.add_argument("--image", help="Run one cycle from a screenshot")
    ap.add_argument("--once", action="store_true", help="Run one live cycle")
    args = ap.parse_args()
    return run(dry_run=args.dry_run, image_path=args.image, once=args.once)


if __name__ == "__main__":
    raise SystemExit(_main())
