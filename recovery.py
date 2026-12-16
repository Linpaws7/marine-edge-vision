import cv2
import numpy as np

from vision import overlap


def inspect_region(frame, box, detector, scale=0.5, enhance=False):
    h, w = frame.shape[:2]
    side = min(h, w, max(round(max(h, w) * scale), round(1.8 * max(box[2:] - box[:2]))))
    cx, cy = (box[:2] + box[2:]) / 2
    x = int(np.clip(cx - side / 2, 0, w - side))
    y = int(np.clip(cy - side / 2, 0, h - side))
    crop = frame[y:y+side, x:x+side]
    if enhance and np.percentile(crop[::8, ::8], 90) < 128:
        crop = cv2.convertScaleAbs(crop, alpha=2.0)
    rows = detector(crop).copy()
    rows[:, :4] += [x, y, x, y]
    return rows


def split_candidates(row, candidates, tracks=()):
    pool = candidates[candidates[:, 4] >= 0.5]
    if len(pool) < 2:
        return [row]
    box = row[:4]
    contained = []
    for part in pool:
        inside = np.maximum(0, np.minimum(part[2:4], box[2:]) - np.maximum(part[:2], box[:2]))
        area = np.prod(part[2:4] - part[:2])
        if np.prod(inside) >= 0.85 * area and area < 0.72 * np.prod(box[2:] - box[:2]):
            contained.append(part)
    if len(contained) != 2:
        return [row]
    a, b = contained
    if min(a[4], b[4]) < 0.6:
        active = [t.box for t in tracks if not t.missed]
        if len(active) < 2:
            return [row]
        matches = overlap([a[:4], b[:4]], active)
        if matches.max(axis=1).min() < 0.6 or len(set(matches.argmax(axis=1))) != 2:
            return [row]
    union = np.r_[np.minimum(a[:2], b[:2]), np.maximum(a[2:4], b[2:4])]
    if overlap(a[:4], b[:4]).item() > 0.2 or overlap(box, union).item() < 0.75:
        return [row]
    return contained


def refine(frame, rows, tracks, detector, budget=4):
    result = list(rows)
    if not tracks or len(rows) < len(tracks):
        result = []
        for row in rows:
            if budget and row[4] >= 0.4 and np.prod(row[2:4]-row[:2]) > 0.04 * np.prod(frame.shape[:2]):
                budget -= 1
                parts = split_candidates(row, inspect_region(frame, row[:4], detector), tracks)
                if len(parts) == 1 and budget:
                    budget -= 1
                    retry = inspect_region(frame, row[:4], detector, enhance=True)
                    parts = split_candidates(row, retry, tracks)
                result.extend(parts)
            else:
                result.append(row)
    for track in tracks:
        if not budget:
            break
        if track.missed > 2 or track.hits < 2:
            continue
        strong = [r[:4] for r in result if r[4] >= 0.4]
        if strong and overlap(track.box, strong).max() >= 0.25:
            continue
        budget -= 1
        pool = inspect_region(frame, track.box, detector)
        if budget and not any(r[4] >= 0.4 and overlap(track.box, r[:4]).item() >= 0.45 for r in pool):
            budget -= 1
            extra = inspect_region(frame, track.box, detector, 0.35, enhance=True)
            pool = np.vstack((pool, extra))
            pool = pool[np.argsort(-pool[:, 4])]
        for candidate in pool:
            if candidate[4] < 0.3 or overlap(track.box, candidate[:4]).item() < 0.45:
                continue
            if strong and overlap(candidate[:4], strong).max() > 0.35:
                continue
            result = [r for r in result if overlap(candidate[:4], r[:4]).item() < 0.45]
            result.append(candidate)
            break
    return np.asarray(result, dtype=float).reshape(-1, 5)
