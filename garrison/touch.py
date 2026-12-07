from __future__ import annotations

import argparse
import os
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Iterable

ADB_SERIAL = os.getenv("GARRISON_ADB_SERIAL", "127.0.0.1:16384")
ADB_EXE = os.getenv("GARRISON_ADB_EXE", "adb")
MAATOUCH_REMOTE = os.getenv("GARRISON_MAATOUCH_REMOTE", "/data/local/tmp/maatouch")
MAATOUCH_LOCAL = os.getenv("GARRISON_MAATOUCH_LOCAL", "")
MIN_BATCH_GAP_MS = int(os.getenv("GARRISON_BATCH_GAP_MS", "60"))


class TouchError(RuntimeError):
    pass


@dataclass(frozen=True)
class Action:
    type: str
    args: tuple


class _MaaTouch:
    def __init__(self) -> None:
        self.proc: subprocess.Popen[bytes] | None = None
        self.max_x = 1280
        self.max_y = 720
        self._lock = threading.Lock()
        self._start()

    def _start(self) -> None:
        if MAATOUCH_LOCAL:
            local = os.path.expandvars(MAATOUCH_LOCAL)
            if not os.path.isfile(local):
                raise TouchError(f"MaaTouch binary not found: {local}")
            try:
                push = subprocess.run(
                    [ADB_EXE, "-s", ADB_SERIAL, "push", local, MAATOUCH_REMOTE],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=2.0,
                    check=False,
                )
            except FileNotFoundError as exc:
                raise TouchError("adb.exe not found in PATH") from exc
            if push.returncode != 0:
                raise TouchError(push.stderr.decode(errors="replace"))
            subprocess.run(
                [ADB_EXE, "-s", ADB_SERIAL, "shell", "chmod", "755", MAATOUCH_REMOTE],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=1.0,
                check=False,
            )
        try:
            self.proc = subprocess.Popen(
                [ADB_EXE, "-s", ADB_SERIAL, "shell", MAATOUCH_REMOTE],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
            )
        except FileNotFoundError as exc:
            raise TouchError("adb.exe not found in PATH") from exc
        self._read_handshake()

    def _read_handshake(self) -> None:
        assert self.proc and self.proc.stdout
        deadline = time.perf_counter() + 1.2
        while time.perf_counter() < deadline:
            line = self.proc.stdout.readline()
            if not line:
                break
            text = line.decode(errors="replace").strip()
            if text.startswith("^"):
                parts = text.split()
                if len(parts) >= 4:
                    try:
                        self.max_x = int(parts[2]) or 1280
                        self.max_y = int(parts[3]) or 720
                    except ValueError:
                        pass
                break
            if text.startswith("$"):
                continue
        if self.proc.poll() is not None:
            raise TouchError("MaaTouch exited during startup")

    def _scale(self, x: int, y: int) -> tuple[int, int]:
        sx = round(x * self.max_x / 1280)
        sy = round(y * self.max_y / 720)
        return sx, sy

    def _send(self, lines: Iterable[str]) -> None:
        if not self.proc or not self.proc.stdin:
            raise TouchError("MaaTouch process is not running")
        payload = ("\n".join(lines) + "\nc\n").encode()
        with self._lock:
            try:
                self.proc.stdin.write(payload)
                self.proc.stdin.flush()
            except OSError as exc:
                raise TouchError(f"MaaTouch write failed: {exc}") from exc

    def tap(self, x: int, y: int) -> None:
        x, y = self._scale(x, y)
        self._send([f"d 0 {x} {y} 1", "u 0"])

    def drag(self, x1: int, y1: int, x2: int, y2: int, ms: int = 200) -> None:
        ms = max(1, min(int(ms), 2000))
        steps = max(2, min(20, round(ms / 25)))
        sx1, sy1 = self._scale(x1, y1)
        lines = [f"d 0 {sx1} {sy1} 1"]
        for i in range(1, steps + 1):
            t = i / steps
            x = round(x1 + (x2 - x1) * t)
            y = round(y1 + (y2 - y1) * t)
            sx, sy = self._scale(x, y)
            lines.append(f"m 0 {sx} {sy} 1")
            lines.append(f"w {max(1, ms // steps)}")
        lines.append("u 0")
        self._send(lines)

    def long_press(self, x: int, y: int, ms: int) -> None:
        ms = max(1, min(int(ms), 5000))
        x, y = self._scale(x, y)
        self._send([f"d 0 {x} {y} 1", f"w {ms}", "u 0"])

    def close(self) -> None:
        if self.proc:
            try:
                self.proc.terminate()
            except Exception:
                pass
            self.proc = None


_backend: _MaaTouch | None = None


def _get_backend() -> _MaaTouch:
    global _backend
    if _backend is None:
        _backend = _MaaTouch()
    return _backend


def _validate_xy(x: int, y: int) -> None:
    if not (0 <= int(x) < 1280 and 0 <= int(y) < 720):
        raise TouchError(f"Out-of-screen coordinate: {(x, y)}")


def tap(x: int, y: int) -> None:
    _validate_xy(x, y)
    _get_backend().tap(int(x), int(y))


def drag(x1: int, y1: int, x2: int, y2: int, ms: int = 200) -> None:
    _validate_xy(x1, y1)
    _validate_xy(x2, y2)
    _get_backend().drag(int(x1), int(y1), int(x2), int(y2), int(ms))


def long_press(x: int, y: int, ms: int) -> None:
    _validate_xy(x, y)
    _get_backend().long_press(int(x), int(y), int(ms))


def batch(actions: list[dict], min_gap_ms: int = MIN_BATCH_GAP_MS) -> None:
    for i, action in enumerate(actions):
        typ = action.get("type")
        if typ == "tap":
            tap(action["x"], action["y"])
        elif typ == "drag":
            drag(action["x1"], action["y1"], action["x2"], action["y2"], action.get("ms", 200))
        elif typ in {"long_press", "longpress"}:
            long_press(action["x"], action["y"], action.get("ms", 500))
        else:
            raise TouchError(f"Unknown action type: {typ}")
        if i + 1 < len(actions) and min_gap_ms > 0:
            time.sleep(min_gap_ms / 1000.0)


def _main() -> int:
    ap = argparse.ArgumentParser(description="touch.py safe self-test")
    ap.add_argument("--dry-run", action="store_true", help="Do not send any touch")
    args = ap.parse_args()
    actions = [
        {"type": "tap", "x": 10, "y": 10},
        {"type": "drag", "x1": 10, "y1": 10, "x2": 20, "y2": 20, "ms": 200},
        {"type": "long_press", "x": 20, "y": 20, "ms": 100},
    ]
    t0 = time.perf_counter()
    if args.dry_run:
        print(actions)
    else:
        raise SystemExit("Refusing live touch in self-test. Use garrison.runner --dry-run for testing; remove this guard only for an intentional manual smoke test.")
    print(f"test={((time.perf_counter()-t0)*1000):.2f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
