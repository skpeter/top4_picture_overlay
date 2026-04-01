from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, List

import cv2
from PIL import Image

from detect_faces import FaceDetection, choose_best_face_subset, detect_faces
from label_layout import layout_labels
from render_labels import LabelStyle, build_label_texts, measure_label_boxes, render_labels


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Auto-label tournament result photos.")
    parser.add_argument("--image", type=Path, help="Input image path")
    parser.add_argument("--output", type=Path, help="Output image path")
    parser.add_argument("--names", nargs="+", help="Ordered names from left to right")
    parser.add_argument("--config", type=Path, help="Path to config json")
    parser.add_argument("--font-path", type=str, default=None, help="Optional custom font path")
    parser.add_argument("--font-size", type=int, default=42, help="Font size for labels")
    parser.add_argument("--prefix-font-scale", type=float, default=0.72, help="Scale for rank prefix font size")
    parser.add_argument("--line-gap", type=int, default=2, help="Vertical gap between rank prefix and nickname")
    parser.add_argument("--min-gap", type=int, default=10, help="Minimum spacing between label boxes")
    parser.add_argument("--y-margin", type=int, default=24, help="Preferred gap above each face")
    parser.add_argument(
        "--manual-override",
        action="store_true",
        help="Create preview with detected face indexes and manually choose faces to label.",
    )
    parser.add_argument(
        "--face-indexes",
        nargs="+",
        type=int,
        help="Manual face indexes to use (from preview), in any order.",
    )
    parser.add_argument(
        "--preview-output",
        type=Path,
        default=Path("outputs/manual_face_preview.png"),
        help="Where to save the manual face preview image.",
    )
    parser.add_argument(
        "--manual-max-center-y-ratio",
        type=float,
        default=0.78,
        help="Manual safeguard: reject selected detections with center Y ratio above this value.",
    )
    parser.add_argument(
        "--manual-min-area-ratio",
        type=float,
        default=0.005,
        help="Manual safeguard: reject selected detections with area ratio below this value.",
    )
    parser.add_argument("--debug", action="store_true", help="Print detection details")
    return parser.parse_args()


def _load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _resolve_settings(args: argparse.Namespace) -> dict[str, Any]:
    config: dict[str, Any] = {}
    if args.config:
        config = _load_config(args.config)

    image_path = Path(config.get("input_image", args.image)) if (config.get("input_image") or args.image) else None
    output_path = Path(config.get("output_image", args.output)) if (config.get("output_image") or args.output) else None
    names = config.get("names", args.names)

    if image_path is None or output_path is None or not names:
        raise ValueError("You must provide input image, output image, and at least one name.")

    style_cfg = config.get("style", {})
    settings = {
        "image_path": image_path,
        "output_path": output_path,
        "names": names,
        "font_path": style_cfg.get("font_path", args.font_path),
        "font_size": int(style_cfg.get("font_size", args.font_size)),
        "prefix_font_scale": float(style_cfg.get("prefix_font_scale", args.prefix_font_scale)),
        "line_gap": int(style_cfg.get("line_gap", args.line_gap)),
        "min_gap": int(style_cfg.get("min_gap", args.min_gap)),
        "y_margin": int(style_cfg.get("y_margin", args.y_margin)),
        "manual_override": bool(config.get("manual_override", args.manual_override)),
        "face_indexes": config.get("face_indexes", args.face_indexes),
        "preview_output": Path(config.get("preview_output", str(args.preview_output))),
        "manual_max_center_y_ratio": float(
            config.get("manual_max_center_y_ratio", args.manual_max_center_y_ratio)
        ),
        "manual_min_area_ratio": float(config.get("manual_min_area_ratio", args.manual_min_area_ratio)),
    }
    return settings


def _save_face_preview(image_bgr, faces: List[FaceDetection], preview_path: Path) -> None:
    preview = image_bgr.copy()
    for idx, face in enumerate(faces):
        x1, y1 = face.x, face.y
        x2, y2 = face.x + face.w, face.y + face.h
        cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            preview,
            str(idx),
            (x1, max(24, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(preview_path), preview)


def _parse_index_string(raw: str) -> List[int]:
    parts = [part.strip() for part in raw.split(",")]
    return [int(part) for part in parts if part]


def _select_faces_manually(
    image_bgr,
    faces: List[FaceDetection],
    expected_count: int,
    preview_output: Path,
    provided_indexes: List[int] | None,
    max_center_y_ratio: float,
    min_area_ratio: float,
) -> List[FaceDetection]:
    _save_face_preview(image_bgr, faces, preview_output)
    print(f"Manual preview saved to: {preview_output}")

    if provided_indexes:
        selected = provided_indexes
    else:
        raw = input(
            f"Enter {expected_count} face indexes separated by commas "
            "(example: 0,2,3,5): "
        ).strip()
        selected = _parse_index_string(raw)

    if len(selected) != expected_count:
        raise ValueError(f"You must provide exactly {expected_count} face indexes.")

    max_index = len(faces) - 1
    if any(idx < 0 or idx > max_index for idx in selected):
        raise ValueError(f"Face indexes must be between 0 and {max_index}.")

    image_h, image_w = image_bgr.shape[:2]
    image_area = float(image_w * image_h)
    invalid: List[str] = []
    for idx in selected:
        face = faces[idx]
        center_y_ratio = face.center_y / image_h
        area_ratio = face.area / image_area
        reasons: List[str] = []
        if center_y_ratio > max_center_y_ratio:
            reasons.append(
                f"too low (center_y_ratio={center_y_ratio:.3f} > {max_center_y_ratio:.3f})"
            )
        if area_ratio < min_area_ratio:
            reasons.append(f"too small (area_ratio={area_ratio:.4f} < {min_area_ratio:.4f})")
        if reasons:
            invalid.append(f"{idx}: " + ", ".join(reasons))

    if invalid:
        details = "; ".join(invalid)
        raise ValueError(
            "Manual selection contains detections rejected by safeguard: "
            f"{details}. Pick different indexes from preview."
        )

    chosen = [faces[idx] for idx in selected]
    return sorted(chosen, key=lambda face: face.center_x)


def run() -> None:
    args = _parse_args()
    settings = _resolve_settings(args)

    image_bgr = cv2.imread(str(settings["image_path"]))
    if image_bgr is None:
        raise FileNotFoundError(f"Could not open image: {settings['image_path']}")

    faces = detect_faces(image_bgr)
    if not faces:
        raise RuntimeError("No faces detected. Try a clearer image or different crop.")

    names = list(settings["names"])
    if settings["manual_override"] or settings["face_indexes"]:
        provided = settings["face_indexes"]
        if provided is not None:
            provided = [int(value) for value in provided]
        faces = _select_faces_manually(
            image_bgr=image_bgr,
            faces=faces,
            expected_count=len(names),
            preview_output=settings["preview_output"],
            provided_indexes=provided,
            max_center_y_ratio=settings["manual_max_center_y_ratio"],
            min_area_ratio=settings["manual_min_area_ratio"],
        )
    elif len(faces) > len(names):
        print(
            f"Warning: detected {len(faces)} face(s), but received {len(names)} name(s). "
            "Selecting the best matching face subset."
        )
        faces = choose_best_face_subset(faces, expected_count=len(names))
    elif len(faces) < len(names):
        print(
            f"Warning: detected {len(faces)} face(s), but received {len(names)} name(s). "
            "Using the first names only."
        )
        names = names[: len(faces)]

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(image_rgb)

    style = LabelStyle(
        font_path=settings["font_path"],
        font_size=settings["font_size"],
        prefix_font_scale=settings["prefix_font_scale"],
        line_gap=settings["line_gap"],
    )
    labels = build_label_texts(names)
    text_sizes = measure_label_boxes(image, labels, style)
    boxes = layout_labels(
        faces=faces,
        text_sizes=text_sizes,
        image_size=image.size,
        y_margin=settings["y_margin"],
        min_gap=settings["min_gap"],
    )
    rendered = render_labels(image, labels, boxes, style)

    if args.debug:
        for idx, (face, label, box) in enumerate(zip(faces, labels, boxes), start=1):
            print(
                f"{idx}: face=(x={face.x}, y={face.y}, w={face.w}, h={face.h}) "
                f"label='{label.debug_text}' box=(x={box.x}, y={box.y}, w={box.width}, h={box.height})"
            )

    settings["output_path"].parent.mkdir(parents=True, exist_ok=True)
    rendered.save(settings["output_path"])
    print(f"Saved labeled image to: {settings['output_path']}")


if __name__ == "__main__":
    run()
