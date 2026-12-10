"""Fonts, colours and the two drawing primitives every widget uses (PIL, RGB)."""

from functools import cache
from pathlib import Path

from PIL import ImageFont

FONT = Path(__file__).resolve().parents[1] / "fonts" / "Inter.ttf"
BG, PANEL, MUTED, WHITE = (8, 14, 24), (16, 26, 42), (130, 146, 168), (255, 255, 255)
PALETTE = [
    (230, 57, 70), (37, 140, 251), (46, 196, 110), (255, 159, 28), (170, 95, 230),
    (0, 188, 200), (240, 90, 180), (200, 200, 40), (150, 110, 80), (120, 140, 255),
]  # fmt: skip


def color(gid):
    """Same Global ID, same colour, on every camera and every widget."""
    return PALETTE[(gid - 1) % len(PALETTE)]


@cache
def font(size, weight="Bold"):
    f = ImageFont.truetype(str(FONT), size)
    f.set_variation_by_name(weight)
    return f


def cam_name(cam):
    return f"CAM {int(cam[3:])}"


def tag(draw, x, y, lines, fill, bounds):
    """Filled label with 1-2 lines [(text, size)], kept inside bounds = (w, h)."""
    sizes = [draw.textbbox((0, 0), t, font=font(s)) for t, s in lines]
    w = max(b[2] for b in sizes) + 20
    h = sum(s + 8 for _, s in lines) + 8
    x = int(min(max(0, x), bounds[0] - w))
    y = int(min(max(0, y), bounds[1] - h))
    draw.rounded_rectangle((x, y, x + w, y + h), 6, fill=fill)
    cy = y + 4
    for text, size in lines:
        draw.text((x + 10, cy), text, font=font(size), fill=WHITE)
        cy += size + 8
