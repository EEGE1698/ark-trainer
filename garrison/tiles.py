from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
LEVELS_PATH = Path(os.getenv("GARRISON_LEVELS", str(ROOT / "levels.json")))

# Projection follows the public TileCalc2 camera model used by
# MaaAssistantArknights / Arknights-Tile-Pos. Source reference:
# https://github.com/yuanyan3060/Arknights-Tile-Pos
# See also MAA's 3rdparty/include/Arknights-Tile-Pos/TileCalc2.hpp.


def _load() -> dict[str, Any]:
    if not LEVELS_PATH.exists():
        return {}
    with LEVELS_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def _camera_pos(level: dict[str, Any], side: bool = False, width: int = 1280, height: int = 720) -> np.ndarray:
    views = level["view"]
    x, y, z = views[1 if side else 0]
    from_ratio = 9.0 / 16.0
    to_ratio = 3.0 / 4.0
    ratio = height / width
    t = (from_ratio - ratio) / (from_ratio - to_ratio)
    pos_adj = np.array([-1.4 * t, -2.8 * t, 0.0], dtype=np.float64)
    return np.array([x, y, z], dtype=np.float64) + pos_adj


def _camera_matrix(pos: np.ndarray, side: bool, ratio: float, fov_2_y_deg: float = 20.0, far_c: float = 1000.0, near_c: float = 0.3) -> np.ndarray:
    # MAA calls this YXZ but stores euler as {y, x, z}; z is unused here.
    y = math.radians(10.0 if side else 0.0)
    x = math.radians(30.0)
    cy, sy = math.cos(y), math.sin(y)
    cx, sx = math.cos(x), math.sin(x)
    tan_f = math.tan(math.radians(fov_2_y_deg))
    translate = np.array([
        [1, 0, 0, -pos[0]],
        [0, 1, 0, -pos[1]],
        [0, 0, 1, -pos[2]],
        [0, 0, 0, 1],
    ], dtype=np.float64)
    matrix_y = np.array([
        [cy, 0, sy, 0],
        [0, 1, 0, 0],
        [-sy, 0, cy, 0],
        [0, 0, 0, 1],
    ], dtype=np.float64)
    matrix_x = np.array([
        [1, 0, 0, 0],
        [0, cx, -sx, 0],
        [0, -sx, -cx, 0],
        [0, 0, 0, 1],
    ], dtype=np.float64)
    proj = np.array([
        [ratio / tan_f, 0, 0, 0],
        [0, 1 / tan_f, 0, 0],
        [0, 0, -(far_c + near_c) / (far_c - near_c), -(far_c * near_c * 2) / (far_c - near_c)],
        [0, 0, -1, 0],
    ], dtype=np.float64)
    return proj @ matrix_x @ matrix_y @ translate


def _tile_height(level: dict[str, Any], r: int, c: int) -> int:
    return int(level.get("tiles", [[{}]])[r][c].get("heightType", 0))


def _world_pos(level: dict[str, Any], r: int, c: int) -> np.ndarray:
    h = int(level["height"])
    w = int(level["width"])
    return np.array([
        c - (w - 1) / 2.0,
        (h - 1) / 2.0 - r,
        _tile_height(level, r, c) * -0.4,
    ], dtype=np.float64)


def _world_to_screen(level: dict[str, Any], world: np.ndarray, side: bool = False, offset: np.ndarray | None = None) -> tuple[int, int]:
    width, height = 1280, 720
    pos = _camera_pos(level, side, width, height)
    if offset is not None:
        pos = pos + offset
    matrix = _camera_matrix(pos, side, height / width,
                            float(level.get("fov_2_y_deg", 20.0)),
                            float(level.get("far_c", 1000.0)),
                            float(level.get("near_c", 0.3)))
    p = np.array([world[0], world[1], world[2], 1.0], dtype=np.float64)
    result = matrix @ p
    if abs(result[3]) < 1e-12:
        raise ValueError("Degenerate perspective projection")
    result = result / result[3]
    result = (result + 1.0) / 2.0
    sx = int(round(result[0] * width))
    sy = int(round((1.0 - result[1]) * height))
    return sx, sy


def tile_to_screen(level_id: str, r: int, c: int) -> tuple[int, int]:
    """Return the center/projection point for map tile (r,c)."""
    levels = _load()
    if level_id not in levels:
        raise KeyError(f"Unknown level_id: {level_id}")
    level = levels[level_id]
    if not (0 <= r < int(level["height"]) and 0 <= c < int(level["width"])):
        raise IndexError((r, c))
    side = bool(level.get("side_camera", False))
    return _world_to_screen(level, _world_pos(level, r, c), side)


def _main() -> int:
    ap = argparse.ArgumentParser(description="tiles.py self-test")
    ap.add_argument("--level-id")
    ap.add_argument("--r", type=int, default=0)
    ap.add_argument("--c", type=int, default=0)
    args = ap.parse_args()
    if args.level_id:
        import time
        t0 = time.perf_counter()
        print(tile_to_screen(args.level_id, args.r, args.c))
        print(f"tile={((time.perf_counter()-t0)*1000):.3f} ms")
        return 0
    level = {"width": 3, "height": 3, "view": [[0.0, 0.0, 10.0], [0.0, 0.0, 10.0]], "tiles": [[{"heightType": 0} for _ in range(3)] for _ in range(3)]}
    for r in range(3):
        print([_world_to_screen(level, _world_pos(level, r, c)) for c in range(3)])
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
