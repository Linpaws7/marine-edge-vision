import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from vision import overlap


class Track:
    def __init__(self, key, row):
        self.key = key
        self.missed = 0
        self.hits = 1
        self.box = row[:4]
        self.score = row[4]
        self.kf = cv2.KalmanFilter(8, 4)
        self.kf.transitionMatrix = np.eye(8, dtype=np.float32)
        self.kf.transitionMatrix[:4, 4:] = np.eye(4, dtype=np.float32)
        self.kf.measurementMatrix = np.eye(4, 8, dtype=np.float32)
        self.kf.processNoiseCov = np.eye(8, dtype=np.float32) * 2
        self.kf.measurementNoiseCov = np.eye(4, dtype=np.float32) * 15
        self.kf.errorCovPost = np.eye(8, dtype=np.float32) * 50
        self.kf.statePost = (
            np.r_[self.box, np.zeros(4)].astype(np.float32).reshape(8, 1)
        )

    def predict(self):
        self.box = self.kf.predict()[:4, 0]
        self.missed += 1

    def update(self, row):
        self.kf.correct(row[:4].astype(np.float32).reshape(4, 1))
        self.box = row[:4]
        self.score = row[4]
        self.missed = 0
        self.hits += 1


def associate(tracks, rows, threshold):
    scores = overlap([t.box for t in tracks], rows[:, :4])
    indices = linear_sum_assignment(np.where(scores >= threshold, 1 - scores, 1000))
    taken = set()
    for i, j in zip(*indices):
        if scores[i, j] >= threshold:
            tracks[i].update(rows[j])
            taken.add(j)
    return [row for j, row in enumerate(rows) if j not in taken]


class Tracker:
    def __init__(self, memory=5):
        self.memory = memory
        self.tracks = []
        self.serial = 0

    def step(self, rows):
        for track in self.tracks:
            track.predict()
        new = associate(self.tracks, rows[rows[:, 4] >= 0.4], 0.25)
        weak = rows[(rows[:, 4] >= 0.1) & (rows[:, 4] < 0.4)]
        associate([t for t in self.tracks if t.missed == 1], weak, 0.4)
        self.tracks = [t for t in self.tracks if t.missed <= self.memory]
        for row in new:
            self.serial += 1
            self.tracks.append(Track(self.serial, row))
        return [t for t in self.tracks if not t.missed]
