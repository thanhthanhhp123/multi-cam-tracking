"""Banner, ReID gallery with the people counter, top-down floor map, timeline."""

from PIL import Image, ImageDraw, ImageOps

from .common import BG, MUTED, PANEL, WHITE, cam_name, color, font, tag


def banner(canvas, y, h, event):
    draw = ImageDraw.Draw(canvas)
    if event is None:
        draw.rectangle((0, y, 1080, y + h), fill=PANEL)
        draw.text((600, y + h / 2), "MULTI-CAMERA TRACKING", font=font(48), fill=WHITE, anchor="mm")
        return
    gid = event["gid"]
    draw.rectangle((0, y, 1080, y + h), fill=color(gid))
    if event["type"] == "handoff":
        head = f"ID #{gid} · {cam_name(event['from_cam'])} → {cam_name(event['to_cam'])}"
        sub = "RE-IDENTIFIED" + ("" if event.get("sim") is None else f" · sim {event['sim']:.2f}")
    else:
        head, sub = f"NEW PERSON · ID #{gid}", cam_name(event["cam"])
    # left margin: the Reels mute button sits on the top-left corner
    draw.text((600, y + 48), head, font=font(52, "ExtraBold"), fill=WHITE, anchor="mm")
    draw.text((600, y + 102), sub, font=font(32, "SemiBold"), fill=WHITE, anchor="mm")


def gallery(canvas, y, h, count, event, crops):
    """crops: {(gid, cam): PIL image}."""
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, y, 1080, y + h), fill=BG)
    draw.rounded_rectangle((20, y + 18, 290, y + h - 18), 10, outline=(46, 196, 110), width=4)
    draw.text((155, y + 62), "PEOPLE", font=font(34), fill=WHITE, anchor="mm")
    draw.text((155, y + 175), str(count), font=font(150, "ExtraBold"), fill=WHITE, anchor="mm")
    if event is None:
        return
    gid = event["gid"]
    draw.text((320, y + 18), f"ID #{gid} seen on", font=font(30, "SemiBold"), fill=MUTED)
    x = 320
    for cam in sorted(c for g, c in crops if g == gid):
        im = ImageOps.contain(crops[gid, cam], (230, 180))
        draw.rectangle((x, y + 66, x + 240, y + h - 12), fill=PANEL, outline=color(gid), width=5)
        canvas.paste(im, (x + 120 - im.width // 2, y + 71))
        draw.rectangle((x, y + h - 50, x + 240, y + h - 12), fill=color(gid))
        draw.text((x + 120, y + h - 31), cam_name(cam), font=font(28), fill=WHITE, anchor="mm")
        x += 252


class FloorMap:
    """Top-down corridor map in metres: x along the corridor (horizontal), y across."""

    def __init__(self, ground, w, h):
        """ground: {frame: {gid: (x_m, y_m, cams)}} for the whole video."""
        pts = [p for frame in ground.values() for p in frame.values()]
        xs, ys = sorted(p[0] for p in pts), sorted(p[1] for p in pts)
        k = len(pts) // 200  # drop 0.5 % outliers at each end
        self.x = (xs[k] - 0.5, xs[-1 - k] + 0.5)
        self.y = (ys[k] - 0.5, ys[-1 - k] + 0.5)
        self.w, self.h = w, h
        self.zones = {}
        for cam in sorted({c for p in pts for c in p[2]}):
            only = sorted(p[0] for p in pts if cam in p[2])
            self.zones[cam] = (only[len(only) // 50], only[-1 - len(only) // 50])

    def px(self, x, y):
        u = 30 + (x - self.x[0]) / (self.x[1] - self.x[0]) * (self.w - 60)
        v = 78 + (y - self.y[0]) / (self.y[1] - self.y[0]) * (self.h - 100)
        return (min(max(u, 14), self.w - 14), min(max(v, 70), self.h - 14))

    def draw(self, canvas, top, trails):
        """trails: {gid: [(x_m, y_m), ...]} oldest first."""
        im = Image.new("RGB", (self.w, self.h), PANEL)
        d = ImageDraw.Draw(im)
        d.rectangle((14, 66, self.w - 14, self.h - 12), outline=(55, 75, 105), width=3)
        for i, (cam, (a, b)) in enumerate(self.zones.items()):
            u0, u1 = self.px(a, 0)[0], self.px(b, 0)[0]
            yy = 14 + 24 * (i % 2)  # cam01/cam02 overlap: stagger the labels
            d.line((u0, yy + 22, u1, yy + 22), fill=MUTED, width=3)
            d.text((u0, yy - 4), cam_name(cam), font=font(24), fill=MUTED)
        d.text((self.w / 2, 14), "FLOOR MAP", font=font(30), fill=WHITE, anchor="ma")
        for gid, pts in trails.items():
            line = [self.px(*p) for p in pts]
            if len(line) > 1:
                d.line(line, fill=color(gid), width=5, joint="curve")
            u, v = line[-1]
            d.ellipse((u - 13, v - 13, u + 13, v + 13), fill=color(gid), outline=WHITE, width=3)
            tag(d, u + 14, v - 18, [(f"#{gid}", 24)], color(gid), (self.w, self.h))
        canvas.paste(im, (0, top))


def timeline(canvas, y, h, t, t0, t1, handoffs):
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, y, 1080, y + h), fill=BG)
    mid, a, b = y + 30, 30, 900

    def u(s):
        return a + (s - t0) / max(t1 - t0, 1e-6) * (b - a)

    draw.line((a, mid, b, mid), fill=(60, 78, 104), width=6)
    draw.line((a, mid, u(t), mid), fill=(37, 140, 251), width=6)
    for s, gid in handoffs:
        draw.ellipse((u(s) - 10, mid - 10, u(s) + 10, mid + 10), fill=color(gid), outline=WHITE)
    draw.ellipse((u(t) - 9, mid - 9, u(t) + 9, mid + 9), fill=WHITE)
    draw.text((1055, mid), f"{t:5.1f} s", font=font(32), fill=WHITE, anchor="rm")
