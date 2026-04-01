from __future__ import annotations

from dataclasses import dataclass
from typing import List

from detect_faces import FaceDetection


@dataclass(frozen=True)
class LabelBox:
    face_index: int
    x: int
    y: int
    width: int
    height: int

    @property
    def right(self) -> int:
        return self.x + self.width

    @property
    def bottom(self) -> int:
        return self.y + self.height


def _boxes_overlap(a: LabelBox, b: LabelBox, gap: int) -> bool:
    horizontal_overlap = (a.x < b.right + gap) and (a.right + gap > b.x)
    vertical_overlap = (a.y < b.bottom + gap) and (a.bottom + gap > b.y)
    return horizontal_overlap and vertical_overlap


def _clamp_x(center_x: float, box_width: int, image_width: int) -> int:
    start_x = int(round(center_x - (box_width / 2.0)))
    return max(0, min(start_x, image_width - box_width))


def layout_labels(
    faces: List[FaceDetection],
    text_sizes: List[tuple[int, int]],
    image_size: tuple[int, int],
    y_margin: int = 24,
    min_gap: int = 10,
    step: int = 4,
) -> List[LabelBox]:
    image_w, image_h = image_size
    placements: List[LabelBox] = []

    for face_index, (face, (box_w, box_h)) in enumerate(zip(faces, text_sizes)):
        x = _clamp_x(face.center_x, box_w, image_w)
        preferred_y = max(0, face.top_y - box_h - y_margin)

        # Keep each label horizontally aligned to its face center.
        y = preferred_y
        candidate = LabelBox(face_index=face_index, x=x, y=y, width=box_w, height=box_h)
        while y > 0 and any(_boxes_overlap(candidate, placed, min_gap) for placed in placements):
            y = max(0, y - step)
            candidate = LabelBox(face_index=face_index, x=x, y=y, width=box_w, height=box_h)

        if any(_boxes_overlap(candidate, placed, min_gap) for placed in placements):
            y = preferred_y
            candidate = LabelBox(face_index=face_index, x=x, y=y, width=box_w, height=box_h)
            while candidate.bottom < image_h and any(
                _boxes_overlap(candidate, placed, min_gap) for placed in placements
            ):
                y += step
                candidate = LabelBox(face_index=face_index, x=x, y=y, width=box_w, height=box_h)

        if candidate.bottom > image_h:
            candidate = LabelBox(
                face_index=face_index,
                x=x,
                y=max(0, image_h - box_h),
                width=box_w,
                height=box_h,
            )

        placements.append(candidate)

    return placements
