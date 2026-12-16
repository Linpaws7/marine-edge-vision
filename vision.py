import hashlib
from pathlib import Path

import cv2
import numpy as np
import openvino as ov

ROOT = Path(__file__).resolve().parent
MODELS = {"fp32": "fish.onnx", "int8": "fish-int8.onnx"}
cv2.setNumThreads(1)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked(path):
    key = path.relative_to(ROOT).as_posix()
    entries = (ROOT / "assets.sha256").read_text().splitlines()
    if f"{digest(path)}  {key}" not in entries:
        raise ValueError(f"Integrity check failed for {key}")
    return path


def prepare(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    h, w = gray.shape
    scale = 640 / max(h, w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    x, y = (640 - nw) // 2, (640 - nh) // 2
    canvas = np.full((640, 640), 114, np.uint8)
    canvas[y : y + nh, x : x + nw] = cv2.resize(gray, (nw, nh))
    tensor = np.repeat(canvas[None, None], 3, axis=1).astype(np.float32) / 255
    return tensor, (x, y, nw / w, nh / h)


def decode(raw, transform, shape, threshold=0.1):
    x, y, sx, sy = transform
    h, w = shape[:2]
    a = raw[0].T
    a = a[(a[:, 4] >= threshold) & np.isfinite(a).all(axis=1)]
    if not len(a):
        return np.empty((0, 5))
    corner = a[:, :2] - a[:, 2:4] / 2
    boxes = np.column_stack((corner, a[:, 2:4]))
    ids = cv2.dnn.NMSBoxes(boxes.tolist(), a[:, 4].tolist(), 0.099, 0.45)
    out = []
    for i in np.asarray(ids).flatten()[:100]:
        l, t, bw, bh = boxes[i]
        l, r = np.clip([(l - x) / sx, (l + bw - x) / sx], 0, w)
        t, b = np.clip([(t - y) / sy, (t + bh - y) / sy], 0, h)
        if r > l and b > t:
            out.append((l, t, r, b, a[i, 4]))
    return np.asarray(out, dtype=float).reshape(-1, 5)


class Detector:
    def __init__(self, variant, threads=2):
        path = checked(ROOT / "models" / MODELS[variant])
        self.net = ov.Core().compile_model(
            str(path),
            "CPU",
            {
                "INFERENCE_NUM_THREADS": threads,
                "NUM_STREAMS": 1,
                "INFERENCE_PRECISION_HINT": "f32",
                "PERFORMANCE_HINT": "LATENCY",
            },
        )
        self.request = self.net.create_infer_request()

    def __call__(self, frame):
        tensor, transform = prepare(frame)
        raw = self.request.infer([tensor])[0]
        return decode(raw, transform, frame.shape)


def overlap(a, b):
    a, b = np.asarray(a).reshape(-1, 4), np.asarray(b).reshape(-1, 4)
    lo = np.maximum(a[:, None, :2], b[:, :2])
    hi = np.minimum(a[:, None, 2:], b[:, 2:])
    intersection = np.maximum(hi - lo, 0).prod(axis=2)
    areas = (a[:, 2:] - a[:, :2]).prod(axis=1)[:, None] + (b[:, 2:] - b[:, :2]).prod(
        axis=1
    )
    return intersection / np.maximum(areas - intersection, 1e-9)
