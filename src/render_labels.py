from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List

from PIL import Image, ImageDraw, ImageFont

from label_layout import LabelBox


@dataclass(frozen=True)
class LabelStyle:
    font_path: str | None = None
    font_size: int = 42
    prefix_font_scale: float = 0.72
    line_gap: int = 2
    text_fill: tuple[int, int, int] = (255, 255, 255)
    stroke_fill: tuple[int, int, int] = (0, 0, 0)
    stroke_width: int = 6
    box_padding_x: int = 12
    box_padding_y: int = 8


def _try_load_font(font_path: str | None, font_size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if font_path:
        try:
            return ImageFont.truetype(font_path, font_size)
        except OSError:
            pass

    fallback_paths = [
        "fonts/BigNoodleTitle.ttf",
        "assets/fonts/BigNoodleTitle.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/Arial.ttf",
    ]
    for path in fallback_paths:
        try:
            return ImageFont.truetype(path, font_size)
        except OSError:
            continue
    return ImageFont.load_default()


@dataclass(frozen=True)
class LabelContent:
    place: int
    raw_name: str
    team_prefix: str | None
    player_name: str

    @property
    def rank_text(self) -> str:
        return f"{self.place}."

    @property
    def debug_text(self) -> str:
        if self.team_prefix:
            return f"{self.team_prefix} | {self.rank_text} {self.player_name}"
        return f"{self.rank_text} {self.player_name}"


def build_label_texts(names: Iterable[str]) -> List[LabelContent]:
    return [LabelContent(place=idx, **_split_name_parts(name)) for idx, name in enumerate(names, start=1)]


def _split_name_parts(name: str) -> dict[str, str | None]:
    cleaned = " ".join(name.split())
    tokens = cleaned.split(" ")
    if len(tokens) >= 2:
        first = tokens[0]
        if re.fullmatch(r"[A-Z0-9_]{2,6}", first):
            return {
                "raw_name": cleaned,
                "team_prefix": first,
                "player_name": " ".join(tokens[1:]),
            }
    return {
        "raw_name": cleaned,
        "team_prefix": None,
        "player_name": cleaned,
    }


def _medal_color(place: int) -> tuple[int, int, int]:
    if place == 1:
        return (255, 215, 0)
    if place == 2:
        return (192, 192, 192)
    if place == 3:
        return (205, 127, 50)
    return (255, 255, 255)


def measure_label_boxes(
    image: Image.Image,
    labels: List[LabelContent],
    style: LabelStyle,
) -> List[tuple[int, int]]:
    draw = ImageDraw.Draw(image)
    name_font = _try_load_font(style.font_path, style.font_size)
    prefix_font_size = max(12, int(round(style.font_size * style.prefix_font_scale)))
    prefix_font = _try_load_font(style.font_path, prefix_font_size)
    sizes: List[tuple[int, int]] = []

    for label in labels:
        rank_left, rank_top, rank_right, rank_bottom = draw.textbbox(
            (0, 0),
            label.rank_text,
            font=name_font,
            stroke_width=style.stroke_width,
        )
        name_left, name_top, name_right, name_bottom = draw.textbbox(
            (0, 0),
            " " + label.player_name,
            font=name_font,
            stroke_width=style.stroke_width,
        )
        line_w = (rank_right - rank_left) + (name_right - name_left)
        line_h = max(rank_bottom - rank_top, name_bottom - name_top)

        if label.team_prefix:
            p_left, p_top, p_right, p_bottom = draw.textbbox(
                (0, 0),
                label.team_prefix,
                font=prefix_font,
                stroke_width=style.stroke_width,
            )
            prefix_w = p_right - p_left
            prefix_h = p_bottom - p_top
            width = max(prefix_w, line_w) + (2 * style.box_padding_x)
            height = prefix_h + style.line_gap + line_h + (2 * style.box_padding_y)
        else:
            width = line_w + (2 * style.box_padding_x)
            height = line_h + (2 * style.box_padding_y)

        sizes.append((width, height))

    return sizes


def render_labels(
    image: Image.Image,
    labels: List[LabelContent],
    boxes: List[LabelBox],
    style: LabelStyle,
) -> Image.Image:
    draw = ImageDraw.Draw(image)
    name_font = _try_load_font(style.font_path, style.font_size)
    prefix_font_size = max(12, int(round(style.font_size * style.prefix_font_scale)))
    prefix_font = _try_load_font(style.font_path, prefix_font_size)

    for label, box in zip(labels, boxes):
        rank_left, rank_top, rank_right, rank_bottom = draw.textbbox(
            (0, 0),
            label.rank_text,
            font=name_font,
            stroke_width=style.stroke_width,
        )
        name_left, name_top, name_right, name_bottom = draw.textbbox(
            (0, 0),
            " " + label.player_name,
            font=name_font,
            stroke_width=style.stroke_width,
        )
        rank_w = rank_right - rank_left
        rank_h = rank_bottom - rank_top
        name_w = name_right - name_left
        name_h = name_bottom - name_top
        line_w = rank_w + name_w
        line_h = max(rank_h, name_h)

        content_x = box.x + style.box_padding_x
        content_w = box.width - (2 * style.box_padding_x)
        line_x = int(round(content_x + (content_w - line_w) / 2.0))
        rank_y = box.y + style.box_padding_y

        if label.team_prefix:
            p_left, p_top, p_right, p_bottom = draw.textbbox(
                (0, 0),
                label.team_prefix,
                font=prefix_font,
                stroke_width=style.stroke_width,
            )
            prefix_w = p_right - p_left
            prefix_h = p_bottom - p_top
            prefix_x = int(round(content_x + (content_w - prefix_w) / 2.0))
            prefix_y = box.y + style.box_padding_y
            rank_y = prefix_y + prefix_h + style.line_gap
            draw.text(
                (prefix_x, prefix_y),
                label.team_prefix,
                fill=style.text_fill,
                font=prefix_font,
                stroke_width=style.stroke_width,
                stroke_fill=style.stroke_fill,
            )

        rank_text_x = line_x
        player_text_x = line_x + rank_w
        player_text_y = rank_y + max(0, int(round((line_h - name_h) / 2.0)))

        draw.text(
            (rank_text_x, rank_y),
            label.rank_text,
            fill=_medal_color(label.place),
            font=name_font,
            stroke_width=style.stroke_width,
            stroke_fill=style.stroke_fill,
        )
        draw.text(
            (player_text_x, player_text_y),
            " " + label.player_name,
            fill=style.text_fill,
            font=name_font,
            stroke_width=style.stroke_width,
            stroke_fill=style.stroke_fill,
        )
    return image
