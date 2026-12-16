import csv
import json
import platform
import subprocess
import sys
from time import perf_counter_ns

import cv2
import numpy as np
import openvino
import psutil

from vision import MODELS, ROOT, Detector, checked, overlap

CONDITIONS = ("clean", "blur", "dim", "glare", "obstruction")
REPORTS = ROOT / "reports"


def degrade(image, condition):
    h, w = image.shape[:2]
    if condition == "clean":
        return image
    if condition == "blur":
        return cv2.GaussianBlur(image, (25, 25), 6)
    if condition == "dim":
        return cv2.convertScaleAbs(image, alpha=0.32)
    if condition == "glare":
        layer = image.copy()
        cv2.ellipse(
            layer, (w // 2, h // 2), (w // 4, h // 5), -25, 0, 360, (255,) * 3, -1
        )
        return cv2.addWeighted(layer, 0.85, image, 0.15, 0)
    if condition == "obstruction":
        layer = image.copy()
        layer[:, 2 * w // 5 : 3 * w // 5] = 15
        return layer
    raise ValueError(condition)


def truth(path, image):
    h, w = image.shape[:2]
    label = checked(ROOT / "data/labels/val" / (path.stem + ".txt"))
    boxes = []
    for line in label.read_text().splitlines():
        cls, x, y, bw, bh = map(float, line.split())
        if cls != 0 or min(bw, bh) <= 0:
            raise ValueError(label)
        boxes.append(
            ((x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h)
        )
    return np.asarray(boxes).reshape(-1, 4)


def score(dets, labels):
    dets = dets[dets[:, 4] >= 0.4]
    dets = dets[np.argsort(-dets[:, 4])]
    ious = overlap(dets[:, :4], labels)
    hits = 0
    for row in ious:
        if row.size and row.max() >= 0.5:
            ious[:, row.argmax()] = 0
            hits += 1
    return hits, len(dets) - hits, len(labels) - hits


def evaluate(variant):
    paths = sorted((ROOT / "data/images/val").glob("*.jpg"))
    if len(paths) != 40:
        raise ValueError("Expected 40 validation frames")
    detector = Detector(variant)
    frame = cv2.imread(str(checked(paths[0])))
    for _ in range(8):
        detector(frame)
    rows = []
    process = psutil.Process()
    for path in paths:
        frame = cv2.imread(str(checked(path)))
        labels = truth(path, frame)
        for cond in CONDITIONS:
            image = degrade(frame, cond)
            start = perf_counter_ns()
            boxes = detector(image)
            elapsed = (perf_counter_ns() - start) / 1e6
            tp, fp, fn = score(boxes, labels)
            rows.append(
                {
                    "frame": path.name,
                    "condition": cond,
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "ms": round(elapsed, 4),
                    "rss_mib": round(process.memory_info().rss / 2**20, 2),
                }
            )
    with (REPORTS / f"{variant}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for cond in CONDITIONS:
        subset = [r for r in rows if r["condition"] == cond]
        a, b, c = [sum(r[k] for r in subset) for k in ("tp", "fp", "fn")]
        summary[cond] = {
            "tp": a,
            "fp": b,
            "fn": c,
            "precision": round(a / max(1, a + b), 4),
            "recall": round(a / max(1, a + c), 4),
            "f1": round(2 * a / max(1, 2 * a + b + c), 4),
        }
    times = [r["ms"] for r in rows]
    return {
        "metrics": summary,
        "median_ms": round(float(np.median(times)), 2),
        "p95_ms": round(float(np.percentile(times, 95)), 2),
        "fps": round(len(times) * 1000 / sum(times), 2),
        "max_sampled_rss_mib": max(r["rss_mib"] for r in rows),
        "model_mib": round(
            (ROOT / "models" / MODELS[variant]).stat().st_size / 2**20, 2
        ),
    }


if __name__ == "__main__":
    REPORTS.mkdir(exist_ok=True)
    if len(sys.argv) == 2 and sys.argv[1] in MODELS:
        print(json.dumps(evaluate(sys.argv[1])))
    else:
        results = {
            v: json.loads(
                subprocess.check_output([sys.executable, str(ROOT / "benchmark.py"), v])
            )
            for v in MODELS
        }
        results["host"] = {
            "cpu": openvino.Core().get_property("CPU", "FULL_DEVICE_NAME"),
            "platform": platform.system(),
            "python": platform.python_version(),
            "openvino": openvino.__version__,
            "threads": 2,
        }
        report = json.dumps(results, indent=2)
        (REPORTS / "metrics.json").write_text(report)
        (REPORTS / "summary.js").write_text("const results = " + report + ";\n")
        print(report)
