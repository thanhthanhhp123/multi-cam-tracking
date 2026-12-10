"""Camera tile: corner brackets, ID tag, fading trail."""

from PIL import Image, ImageDraw

from .common import cam_name, color, tag


def brackets(draw, box, col, width):
    x0, y0, x1, y1 = box
    n = max(10, min(x1 - x0, y1 - y0) * 0.25)
    for x, dx in ((x0, n), (x1, -n)):
        for y, dy in ((y0, n), (y1, -n)):
            draw.line([(x + dx, y), (x, y), (x, y + dy)], fill=col, width=width)


def tile(frame_rgb, cam, objects, trails, crop, size, big, state):
    """crop = (x0, width) in source pixels; objects carry source-pixel boxes."""
    x0, cw = crop
    h_src = frame_rgb.shape[0]
    img = Image.fromarray(frame_rgb[:, x0 : x0 + cw]).resize(size, Image.BILINEAR).convert("RGBA")
    over = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(over)
    s = size[1] / h_src

    def pt(x, y):
        return ((x - x0) * s, y * s)

    for gid, points in trails.items():
        for i in range(1, len(points)):
            alpha = int(230 * i / len(points))
            draw.line(
                [pt(*points[i - 1]), pt(*points[i])],
                fill=(*color(gid), alpha),
                width=6 if big else 4,
            )
        end = pt(*points[-1])
        r = 8 if big else 5
        draw.ellipse((end[0] - r, end[1] - r, end[0] + r, end[1] + r), fill=color(gid))
    for o in objects:
        a, b = pt(*o["bbox"][:2]), pt(*o["bbox"][2:])
        if b[0] < 0 or a[0] > size[0]:
            continue
        box = (max(a[0], 2), max(a[1], 2), min(b[0], size[0] - 3), min(b[1], size[1] - 3))
        gid = o["gid"]
        if gid is None:
            brackets(draw, box, (190, 190, 190, 150), 2)
            continue
        brackets(draw, box, color(gid), 7 if big else 5)
        lines = [(f"ID #{gid}", 40 if big else 30)]
        if big:
            lines.append((state.get(gid, "TRACKING"), 24))
        tag(draw, box[0], box[1] - (84 if big else 46), lines, color(gid), size)
    tag(draw, 12, 12, [(cam_name(cam), 34 if big else 28)], (8, 14, 24, 220), size)
    return Image.alpha_composite(img, over).convert("RGB")
