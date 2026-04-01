from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Iterable, List

import cv2


@dataclass(frozen=True)
class FaceDetection:
    x: int
    y: int
    w: int
    h: int

    @property
    def center_x(self) -> float:
        return self.x + (self.w / 2.0)

    @property
    def center_y(self) -> float:
        return self.y + (self.h / 2.0)

    @property
    def top_y(self) -> int:
        return self.y

    @property
    def area(self) -> int:
        return self.w * self.h


def _cascade_path() -> str:
    return cv2.data.haarcascades + "haarcascade_frontalface_default.xml"


def detect_faces(image_bgr, scale_factor: float = 1.12, min_neighbors: int = 5) -> List[FaceDetection]:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    classifier = cv2.CascadeClassifier(_cascade_path())
    raw = classifier.detectMultiScale(
        gray,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors,
        minSize=(32, 32),
    )
    detections = [FaceDetection(int(x), int(y), int(w), int(h)) for x, y, w, h in raw]
    return sorted(detections, key=lambda face: face.center_x)


def choose_best_face_subset(faces: Iterable[FaceDetection], expected_count: int) -> List[FaceDetection]:
    ordered = sorted(list(faces), key=lambda face: face.center_x)
    if len(ordered) <= expected_count:
        return ordered

    max_area = max(face.area for face in ordered)

    def score(candidate: tuple[FaceDetection, ...]) -> float:
        ys = [face.center_y for face in candidate]
        mean_y = sum(ys) / len(ys)
        y_std = (sum((y - mean_y) ** 2 for y in ys) / len(ys)) ** 0.5

        # Larger detections are typically true foreground faces in these photos.
        mean_area = sum(face.area for face in candidate) / len(candidate)
        area_bonus = mean_area / max_area

        # Lower score is better.
        return (y_std / 100.0) - (0.7 * area_bonus)

    best = min(combinations(ordered, expected_count), key=score)
    return sorted(list(best), key=lambda face: face.center_x)
