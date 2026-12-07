from __future__ import annotations

import argparse
import importlib
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

SCREEN_W = 1280
SCREEN_H = 720
ADB_SERIAL = os.getenv("GARRISON_ADB_SERIAL", "127.0.0.1:16384")
ADB_EXE = os.getenv("GARRISON_ADB_EXE", "adb")
MUMU_HOME = Path(os.getenv("GARRISON_MUMU_HOME", r"C:\Program Files\Netease\MuMuPlayerGlobal-12.0"))
MUMU_INSTANCE = int(os.getenv("GARRISON_MUMU_INSTANCE", "0"))
EXTERNAL_MODULE = os.getenv("GARRISON_EXTERNAL_CAPTURE_MODULE", "trainer.maa")
EXTERNAL_FUNC = os.getenv("GARRISON_EXTERNAL_CAPTURE_FUNC", "grab_frame")
ADB_TIMEOUT_S = float(os.getenv("GARRISON_ADB_TIMEOUT_S", "0.45"))


class CaptureError(RuntimeError):
    pass


def _normalise(frame: Any) -> np.ndarray:
    arr = np.asarray(frame)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise CaptureError(f"Unsupported frame shape: {arr.shape}")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8, copy=False)
    if (arr.shape[1], arr.shape[0]) != (SCREEN_W, SCREEN_H):
        arr = cv2.resize(arr, (SCREEN_W, SCREEN_H), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(arr)


def _external_frame() -> np.ndarray | None:
    """Use an existing MaaCore/MumuExtras wrapper when available.

    The default is trainer.maa.grab_frame(), matching the user's existing
    MaaCore bridge. No DLL is loaded here, so the garrison package remains
    independent of the exact MaaCore build in use.
    """
    try:
        module = importlib.import_module(EXTERNAL_MODULE)
        fn = getattr(module, EXTERNAL_FUNC)
        frame = fn()
        if frame is None:
            return None
        return _normalise(frame)
    except Exception:
        return None


def _adb_frame() -> np.ndarray:
    cmd = [ADB_EXE, "-s", ADB_SERIAL, "exec-out", "screencap", "-p"]
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=ADB_TIMEOUT_S,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        err = proc.stderr.decode(errors="replace").strip()
        raise CaptureError(f"ADB screencap failed ({proc.returncode}): {err}")
    data = np.frombuffer(proc.stdout, dtype=np.uint8)
    frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if frame is None:
        raise CaptureError("ADB returned invalid PNG data")
    return _normalise(frame)


def get_frame() -> np.ndarray:
    """Return BGR uint8 frame, exactly 720x1280x3."""
    frame = _external_frame()
    if frame is not None:
        return frame
    return _adb_frame()


def load_test_image(path: str | os.PathLike[str]) -> np.ndarray:
    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if frame is None:
        raise CaptureError(f"Cannot read image: {path}")
    return _normalise(frame)


def _main() -> int:
    ap = argparse.ArgumentParser(description="capture.py benchmark")
    ap.add_argument("--image", help="Benchmark a supplied screenshot instead of live capture")
    ap.add_argument("--repeat", type=int, default=3)
    args = ap.parse_args()
    times = []
    for _ in range(max(1, args.repeat)):
        t0 = time.perf_counter()
        frame = load_test_image(args.image) if args.image else get_frame()
        dt = (time.perf_counter() - t0) * 1000
        times.append(dt)
        print(f"capture={dt:.2f} ms shape={frame.shape}")
    print(f"avg={sum(times)/len(times):.2f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
