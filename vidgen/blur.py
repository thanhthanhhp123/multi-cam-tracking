"""Head blurring, taken from the defence renderer (data/lab/report_media/2026-11-26)."""

import itertools
from collections import defaultdict

import cv2


def head_rect(x, y, w, h, shape):
    """Head region (x0, y0, x1, y1) of a person box, taller when the box is cut at the bottom."""
    H, W = shape[:2]
    hh = max(0.24 * h, 0.55 * w)
    if y + h >= H - 20 and h < 1.6 * w:
        hh = max(hh, 0.55 * h)  # legs outside the image: the head takes more of the box
    return (
        int(max(0, x - 0.08 * w)),
        int(max(0, y - 0.06 * h)),
        int(max(0, min(W, x + 1.08 * w))),
        int(max(0, min(H, y + hh))),
    )


def blur_frame(img, boxes):
    """boxes: [x, y, w, h, whole]. Blurs in place; one blurred copy serves every region."""
    H, W = img.shape[:2]
    small = cv2.resize(img, (W // 28, H // 28), interpolation=cv2.INTER_AREA)
    soft = cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC)
    for x, y, w, h, whole in boxes:
        if whole:
            x0, y0, x1, y1 = max(0, x), max(0, y), max(0, min(W, x + w)), max(0, min(H, y + h))
        else:
            x0, y0, x1, y1 = head_rect(x, y, w, h, img.shape)
        img[y0:y1, x0:x1] = soft[y0:y1, x0:x1]


def blur_plan(sources, step=5, pad=15):
    """(cam, frame) -> [[x, y, w, h, whole]] from several {(cam, track): [(frame, bbox)]} sources.

    Boxes are interpolated across gaps up to 2*step frames (GT is every 5th frame), and the first
    and last box of each track is held `pad` frames longer: a person stepping in from the border is
    visible before the detector has a box.
    """
    out = defaultdict(list)
    for tracks in sources:
        for (cam, _), seq in tracks.items():
            seq = sorted(seq)
            boxes = {f: b for f, b in seq}
            for (f0, a), (f1, b) in itertools.pairwise(seq):
                if 1 < f1 - f0 <= 2 * step:
                    for f in range(f0 + 1, f1):
                        t = (f - f0) / (f1 - f0)
                        boxes[f] = [p + t * (q - p) for p, q in zip(a, b, strict=False)]
            for f, (x, y, w, h) in boxes.items():  # 5% margin for interpolation lag
                out[cam, f].append(
                    [round(x - 0.05 * w), round(y - 0.03 * h), round(1.1 * w), round(1.06 * h), 0]
                )
            for (f, (x, y, w, h)), offs in ((seq[0], range(-pad, 0)), (seq[-1], range(1, pad + 1))):
                if x > 40 and x + w < 1880 and (y + h < 1040 or h >= 1.6 * w):
                    continue  # not entering or leaving through a border
                for d in offs:
                    out[cam, f + d].append(
                        [round(x - 0.2 * w), round(y), round(1.4 * w), round(h), 0]
                    )
    return out
