import csv
import hashlib
import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from benchmark import CONDITIONS, degrade, score
from dashboard import app
from monitor import frames
from tracking import Tracker
from vision import MODELS, ROOT, Detector, decode, overlap, prepare

client = TestClient(app, base_url="http://127.0.0.1")


def test_integrity():
    for line in (ROOT / "assets.sha256").read_text().splitlines():
        digest, key = line.split("  ")
        assert hashlib.sha256((ROOT / key).read_bytes()).hexdigest() == digest


def test_splits():
    groups = [
        {
            hashlib.sha256(p.read_bytes()).digest()
            for p in (ROOT / "data/images" / name).glob("*.jpg")
        }
        for name in ("train", "val")
    ]
    assert [len(g) for g in groups] == [16, 40]
    assert not groups[0].intersection(groups[1])


@pytest.mark.parametrize("variant", MODELS)
def test_real_model(variant):
    frame = cv2.imread(str(ROOT / "data/images/val/00028.jpg"))
    det = Detector(variant)(frame)
    assert det.shape[1] == 5 and det[:, 4].max() > 0.4


def test_mapping():
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    tensor, transform = prepare(image)
    assert tensor.shape == (1, 3, 640, 640)
    raw = np.array(
        [[[320, 320, 320, 160, 0.9], [320, 320, 320, 160, 0.8]]], dtype=np.float32
    )
    boxes = decode(raw.transpose(0, 2, 1), transform, image.shape)
    np.testing.assert_allclose(boxes, [[80, 80, 240, 160, 0.9]])


def test_duplicate_predictions():
    boxes = np.array([[1, 2, 9, 8, 0.5], [1, 2, 9, 8, 0.9]])
    assert score(boxes, boxes[:1, :4]) == (1, 1, 0)
    assert score(boxes, np.empty((0, 4))) == (0, 2, 0)
    assert overlap([], []).shape == (0, 0)


def test_recovery():
    t = Tracker(memory=2)
    weak = np.array([[1, 2, 9, 8, 0.25]])
    strong = np.array([[1, 2, 9, 8, 0.8]])
    assert not t.step(weak)
    assert t.step(strong)[0].key == t.step(weak)[0].key == 1
    for _ in range(3):
        assert not t.step(np.empty((0, 5)))
    assert t.step(strong)[0].key == 2


@pytest.mark.parametrize("condition", CONDITIONS)
def test_transforms(condition):
    image = np.full((100, 200, 3), 110, np.uint8)
    result = degrade(image, condition)
    assert result.shape == image.shape and result.dtype == image.dtype
    assert np.all(image == 110)


def test_video():
    assert len(list(frames(ROOT / "demo/tracks.mp4", 50))) == 34


def test_reports():
    report = client.get("/api/metrics").json()
    assert (ROOT / "reports/summary.js").read_text() == "const results = " + json.dumps(
        report, indent=2
    ) + ";\n"
    for mode in MODELS:
        with (ROOT / f"reports/{mode}.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 200
        for condition in CONDITIONS:
            group = [r for r in rows if r["condition"] == condition]
            metrics = report[mode]["metrics"][condition]
            assert metrics["tp"] + metrics["fn"] == 54
            for key in ("tp", "fp", "fn"):
                assert sum(int(r[key]) for r in group) == metrics[key]


def test_dashboard():
    assert client.get("/").status_code == 200
    assert (
        client.get("/demo/tracks.mp4", headers={"Range": "bytes=0-15"}).status_code
        == 206
    )
    assert client.get("/", headers={"Host": "outside.invalid"}).status_code == 400
    assert client.post("/api/metrics").status_code == 405
    assert (
        "frame-ancestors 'none'" in client.get("/").headers["content-security-policy"]
    )


@pytest.mark.parametrize(
    "path",
    [
        "/models/fish.onnx",
        "/.env",
        "/docs",
        "/openapi.json",
        "/reports/%2e%2e/vision.py",
    ],
)
def test_private_paths(path):
    assert client.get(path).status_code == 404


@pytest.mark.parametrize("mode", MODELS)
def test_recovery_sequence(mode):
    from monitor import frames
    from recovery import refine

    detector = Detector(mode)
    tracker = Tracker()
    for i, frame in enumerate(frames(None, 34), 1):
        rows = refine(frame, detector(frame), tracker.tracks, detector)
        visible = tracker.step(rows)
        assert {t.key for t in visible} == {1, 2, 3}, i
        if i in (23, 24, 25, 26, 28):
            target = next(t for t in visible if t.key == 2)
            assert overlap(target.box, [190, 145, 368, 275]).item() > 0.65


def test_missing_track_needs_new_evidence():
    from recovery import refine

    tracker = Tracker()
    row = np.array([[10, 10, 40, 40, 0.9]])
    tracker.step(row)
    tracker.step(row)
    empty = np.empty((0, 5))
    image = np.zeros((180, 240, 3), dtype=np.uint8)
    result = refine(image, empty, tracker.tracks, lambda crop: empty)
    assert not tracker.step(result)


def test_borderline_split_requires_two_distinct_tracks():
    from recovery import split_candidates
    from tracking import Track

    box = np.array([0, 0, 80, 40, 0.9])
    pair = np.array([[0, 0, 40, 40, 0.58], [40, 0, 80, 40, 0.85]])
    a, b = Track(1, pair[0]), Track(2, pair[1])
    assert len(split_candidates(box, pair)) == 1
    assert len(split_candidates(box, pair, [a, a])) == 1
    assert len(split_candidates(box, pair, [a, b])) == 2


@pytest.mark.parametrize("folder", ["demo", "demo/int8"])
def test_packaged_clip(folder):
    assert client.get(f"/{folder}/tracks.mp4").status_code == 200
    assert client.get(f"/{folder}/preview.jpg").status_code == 200
    rows = list(csv.DictReader(client.get(f"/{folder}/tracks.csv").text.splitlines()))
    assert len(rows) == 102
    for frame in range(1, 35):
        assert {r["track_id"] for r in rows if int(r["frame"]) == frame} == {"1", "2", "3"}
    assert len(list(frames(ROOT / folder / "tracks.mp4", 50))) == 34
