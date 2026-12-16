import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from tracking import Tracker
from recovery import refine
from vision import MODELS, ROOT, Detector, checked

INK = (30, 27, 12)
SEA = (175, 224, 75)
PAPER = (238, 246, 242)
FAINT = (176, 175, 150)
AMBER = (78, 183, 255)


def frames(path, limit):
    if path is None:
        for item in sorted((ROOT / "data/raw").glob("*.jpg"))[:limit]:
            yield cv2.imread(str(checked(item)))
        return
    if path.suffix.lower() not in (".mp4", ".avi", ".mov") or not path.is_file():
        raise ValueError("Select a trusted local MP4, AVI or MOV file")
    cap = cv2.VideoCapture(str(path.resolve()), cv2.CAP_FFMPEG)
    try:
        if not cap.isOpened():
            raise ValueError("Cannot open video")
        if (
            cap.get(cv2.CAP_PROP_FRAME_WIDTH) * cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            > 8294400
        ):
            raise ValueError("Maximum frame size is 8.3 megapixels")
        for _ in range(limit):
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()


def label(img, title, x, y, size=0.5, color=PAPER, weight=1):
    cv2.putText(
        img, title, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, weight, cv2.LINE_AA
    )


def draw(frame, tracks, idx, mode):
    canvas = np.full((720, 1280, 3), INK, dtype=np.uint8)
    h, w = frame.shape[:2]
    s = min(880 / w, 660 / h)
    nw, nh = round(w * s), round(h * s)
    left, top = 24 + (880 - nw) // 2, 30 + (660 - nh) // 2
    canvas[top : top + nh, left : left + nw] = cv2.resize(frame, (nw, nh))
    for t in tracks:
        x, y, r, b = np.rint(t.box * s + [left, top, left, top]).astype(int)
        color = SEA if t.score >= 0.4 else AMBER
        cv2.rectangle(canvas, (x, y), (r, b), color, 2)
        title = f"{t.key:02}   {t.score:.2f}"
        tx = min(x, 810)
        cy = max(y, 25)
        cv2.rectangle(canvas, (tx, cy - 24), (tx + 93, cy), color, -1)
        label(canvas, title, tx + 5, cy - 6, 0.49, INK)
    label(canvas, "MARINE EDGE", 942, 61, 0.94, SEA, 2)
    label(canvas, "FISH TRACKING   /   " + mode.upper(), 943, 94, 0.51, FAINT)
    cv2.line(canvas, (943, 126), (1242, 126), FAINT)
    label(canvas, "VISIBLE TRACKS", 943, 178, 0.57, FAINT)
    label(canvas, str(len(tracks)), 939, 264, 2.65, PAPER, 4)
    label(canvas, "ID            CONFIDENCE", 943, 330, 0.52, FAINT)
    for j, t in enumerate(tracks[:6]):
        y = 370 + j * 36
        label(canvas, f"{t.key:02}", 943, y, 0.58)
        cv2.rectangle(
            canvas,
            (1020, y - 10),
            (1020 + int(140 * t.score), y),
            SEA if t.score >= 0.4 else AMBER,
            -1,
        )
        label(canvas, f"{t.score:.2f}", 1185, y, 0.52)
    label(canvas, f"FRAME   {idx:05}", 943, 637, 0.6, SEA)
    label(canvas, "Track IDs are temporary", 943, 675, 0.54, FAINT)
    return canvas


def run(path, out, mode, limit, fps):
    detector = Detector(mode)
    tracker = Tracker()
    out.mkdir(parents=True, exist_ok=False)
    video = cv2.VideoWriter(
        str(out / "tracks.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 720)
    )
    if not video.isOpened():
        raise RuntimeError("MP4 encoder unavailable")
    seen = 0
    try:
        with (out / "tracks.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "frame",
                    "track_id",
                    "score",
                    "left",
                    "top",
                    "right",
                    "bottom",
                    "review",
                ]
            )
            for seen, image in enumerate(frames(path, limit), 1):
                if image is None or image.shape[0] * image.shape[1] > 8294400:
                    raise ValueError("Invalid image")
                tracks = tracker.step(refine(image, detector(image), tracker.tracks, detector))
                view = draw(image, tracks, seen, mode)
                video.write(view)
                if seen in (1, 12):
                    cv2.imwrite(str(out / "preview.jpg"), view)
                if not tracks:
                    writer.writerow([seen, "", "", "", "", "", "", "no visible track"])
                for t in tracks:
                    writer.writerow(
                        [
                            seen,
                            t.key,
                            round(float(t.score), 4),
                            *np.rint(t.box).astype(int),
                            "weak match" if t.score < 0.4 else "",
                        ]
                    )
    finally:
        video.release()
    if not seen:
        raise ValueError("No frames decoded")
    (out / "run.json").write_text(
        json.dumps(
            {
                "frames": seen,
                "model": mode,
                "playback_fps": fps,
                "track_ids_created": tracker.serial,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path)
    parser.add_argument("--out", type=Path, default=Path("run"))
    parser.add_argument("--model", choices=MODELS, default="fp32")
    parser.add_argument("--limit", type=int, default=3000)
    parser.add_argument("--fps", type=float, default=5)
    args = parser.parse_args()
    if not 1 <= args.limit <= 50000 or not 0.5 <= args.fps <= 60:
        parser.error("Use 1 to 50000 frames and 0.5 to 60 playback fps")
    run(args.input, args.out, args.model, args.limit, args.fps)
