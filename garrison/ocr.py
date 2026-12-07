from __future__ import annotations

import argparse
import importlib
import os
import re
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

Rect = tuple[int, int, int, int]

_ENGINE: Any | None = None
_ENGINE_KIND: str | None = None
_DIGIT_TEMPLATES: dict[str, np.ndarray] | None = None


class OcrError(RuntimeError):
    pass


def _clip_roi(frame: np.ndarray, roi: Rect) -> np.ndarray:
    x, y, w, h = map(int, roi)
    fh, fw = frame.shape[:2]
    x = max(0, min(fw, x))
    y = max(0, min(fh, y))
    w = max(0, min(fw - x, w))
    h = max(0, min(fh - y, h))
    return frame[y:y+h, x:x+w]


def _discover_maa_rec_dir() -> Path | None:
    value = os.getenv("GARRISON_REC_MODEL_DIR", "")
    if value:
        path = Path(os.path.expandvars(value))
        return path if path.is_dir() else None
    default = Path(r"C:\Users\User\Downloads\MAA-v6.18.0-win-x64\resource\global\txwy\resource\PaddleOCR")
    return default if default.is_dir() else None


def _engine() -> Any:
    global _ENGINE, _ENGINE_KIND
    if _ENGINE is not None:
        return _ENGINE
    try:
        from rapidocr import RapidOCR
        import onnxruntime as ort
        threads = int(os.getenv("GARRISON_ORT_THREADS", "1"))
        providers = ["CPUExecutionProvider"]
        ort.set_default_logger_severity(3)
        params = {
            "Global.use_det": False,
            "Global.use_cls": False,
            "Global.use_rec": True,
            "Global.use_preprocess_img": False,
            "Global.text_score": 0.0,
            "Global.return_word_box": False,
            "Global.log_level": "error",
            "EngineConfig.onnxruntime.intra_op_num_threads": threads,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
            "EngineConfig.onnxruntime.enable_cpu_mem_arena": False,
            "EngineConfig.onnxruntime.use_cuda": False,
        }
        rec_dir = _discover_maa_rec_dir()
        if rec_dir:
            onnx = list(rec_dir.rglob("*.onnx"))
            rec_candidates = [p for p in onnx if "rec" in p.name.lower()]
            if rec_candidates:
                params["Rec.model_path"] = str(rec_candidates[0])
            key_candidates = [p for p in rec_dir.rglob("*.txt") if "keys" in p.name.lower() or "dict" in p.name.lower()]
            if key_candidates:
                params["Rec.rec_keys_path"] = str(key_candidates[0])
        _ENGINE = RapidOCR(params=params)
        _ENGINE_KIND = "rapidocr"
        return _ENGINE
    except Exception as exc:
        raise OcrError(f"Cannot initialise rapidocr + onnxruntime: {exc}") from exc


def _single_rec(engine: Any, crop: np.ndarray) -> tuple[str, float]:
    # Public API path; with det/cls disabled this is recognition only.
    result = engine(crop, use_det=False, use_cls=False, use_rec=True)
    txts = getattr(result, "txts", None)
    scores = getattr(result, "scores", None)
    if txts is None:
        # Old tuple-shaped rapidocr-onnxruntime compatibility, if installed.
        if isinstance(result, tuple) and len(result) >= 2:
            txts, scores = result[0], result[1]
        else:
            return "", 0.0
    text = str(txts[0]) if len(txts) else ""
    score = float(scores[0]) if scores is not None and len(scores) else 0.0
    return text.strip(), score


def _batch_rec(engine: Any, crops: list[np.ndarray]) -> list[tuple[str, float]]:
    """Try RapidOCR's batched recognizer to avoid 10 Python calls per frame."""
    try:
        mod = importlib.import_module("rapidocr.ch_ppocr_rec")
        TextRecInput = getattr(mod, "TextRecInput")
        rec_model = engine._load_rec_model()
        output = rec_model(TextRecInput(img=crops, return_word_box=False))
        txts = getattr(output, "txts", None)
        scores = getattr(output, "scores", None)
        if txts is not None:
            return [
                (str(txts[i]).strip(), float(scores[i]) if scores is not None else 0.0)
                for i in range(len(txts))
            ]
    except Exception:
        pass
    return [_single_rec(engine, crop) for crop in crops]


def read(frame: np.ndarray, rois: list[Rect]) -> list[tuple[str, float]]:
    """Recognise fixed crops only; no text detection."""
    if not rois:
        return []
    crops = [_clip_roi(frame, roi) for roi in rois]
    if not crops:
        return []
    valid = [i for i, crop in enumerate(crops) if crop.size != 0]
    out = [("", 0.0) for _ in crops]
    if not valid:
        return out
    recognized = _batch_rec(_engine(), [crops[i] for i in valid])
    for i, value in zip(valid, recognized):
        out[i] = value
    return out


def _load_digit_templates() -> dict[str, np.ndarray]:
    global _DIGIT_TEMPLATES
    if _DIGIT_TEMPLATES is not None:
        return _DIGIT_TEMPLATES
    root = Path(os.getenv("GARRISON_DIGIT_TEMPLATE_DIR", str(Path(__file__).with_name("templates") / "digits")))
    result: dict[str, np.ndarray] = {}
    for digit in "0123456789":
        path = root / f"{digit}.png"
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            _, bw = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            result[digit] = bw
    _DIGIT_TEMPLATES = result
    return result


def _number_from_templates(crop: np.ndarray, threshold: float = 0.86) -> int | None:
    templates = _load_digit_templates()
    if len(templates) != 10:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop.copy()
    if gray.size == 0:
        return None
    # Keep both polarity possibilities without guessing: choose the polarity
    # with the highest mean confidence, then require every digit to pass.
    candidates: list[tuple[float, int]] = []
    for invert in (False, True):
        work = cv2.bitwise_not(gray) if invert else gray
        _, bw = cv2.threshold(work, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        h, w = bw.shape[:2]
        for cnt in contours:
            x, y, cw, ch = cv2.boundingRect(cnt)
            if ch >= max(4, round(h * 0.35)) and cw >= 1 and cw <= round(w * 0.7):
                boxes.append((x, y, cw, ch))
        boxes.sort()
        if not boxes:
            continue
        digits: list[str] = []
        scores: list[float] = []
        for x, y, cw, ch in boxes:
            roi = bw[y:y+ch, x:x+cw]
            best_d, best_s = None, -1.0
            for d, tpl in templates.items():
                resized = cv2.resize(roi, (tpl.shape[1], tpl.shape[0]), interpolation=cv2.INTER_AREA)
                score = float(cv2.matchTemplate(resized, tpl, cv2.TM_CCOEFF_NORMED)[0, 0])
                if score > best_s:
                    best_d, best_s = d, score
            if best_d is None:
                break
            digits.append(best_d)
            scores.append(best_s)
        if digits and len(digits) == len(boxes):
            avg = sum(scores) / len(scores)
            if all(s >= threshold for s in scores):
                candidates.append((avg, int("".join(digits))))
    if not candidates:
        return None
    return max(candidates, key=lambda x: x[0])[1]


def read_number(frame: np.ndarray, roi: Rect) -> int | None:
    crop = _clip_roi(frame, roi)
    if crop.size == 0:
        return None
    value = _number_from_templates(crop)
    if value is not None:
        return value
    if os.getenv("GARRISON_NUMBER_OCR_FALLBACK", "1") != "1":
        return None
    text, score = _single_rec(_engine(), crop)
    if score < float(os.getenv("GARRISON_NUMBER_OCR_SCORE", "0.65")):
        return None
    text = text.replace(",", "").replace(" ", "")
    m = re.fullmatch(r"\d+", text)
    return int(m.group()) if m else None


def _main() -> int:
    ap = argparse.ArgumentParser(description="ocr.py benchmark")
    ap.add_argument("--image", required=True)
    ap.add_argument("--roi", action="append", required=True, help="x,y,w,h; can be repeated")
    ap.add_argument("--number", action="store_true")
    args = ap.parse_args()
    frame = cv2.imread(args.image, cv2.IMREAD_COLOR)
    rois = [tuple(map(int, item.split(","))) for item in args.roi]
    t0 = time.perf_counter()
    if args.number:
        result = [read_number(frame, roi) for roi in rois]
    else:
        result = read(frame, rois)
    dt = (time.perf_counter() - t0) * 1000
    print(f"ocr={dt:.2f} ms result={result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
