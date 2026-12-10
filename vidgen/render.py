"""Compose the 1080x1920 video from camera files + meta.jsonl (see dump_meta.py)."""
# ruff: noqa: E402, B023  (sys.path set before imports; closures are used within the same frame)

import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(REPO / "src")]

from blur import blur_frame
from widgets import hud, panels
from widgets.common import BG

from mct.homography import HomographyMapper


def load_meta(path):
    meta = defaultdict(dict)
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            meta[r["cam"]][r["frame"]] = r
    return meta


class Video:
    """Sequential reader addressed by time, so cameras with different fps stay in sync."""

    def __init__(self, path):
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise SystemExit(f"không mở được {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.i, self.img = -1, None

    def at(self, index, prepare):
        while self.i < min(index, self.n - 1):
            ok, img = self.cap.read()
            if not ok:
                break
            self.i += 1
            if self.i >= index:
                self.img = prepare(self.i, img)
        return self.img


def best_crops(meta, paths, prep):
    """{(gid, cam): (first frame, crop)}: the largest box of each ID on each camera."""
    pick, first = {}, {}
    for cam, frames in meta.items():
        for f, r in frames.items():
            for o in r["objects"]:
                x0, y0, x1, y1 = o["bbox"]
                if o["gid"] is None:
                    continue
                key = o["gid"], cam
                first[key] = min(f, first.get(key, f))
                inside = x0 > 10 and x1 < 1910 and y1 < 1070  # whole person preferred
                score = (inside, (x1 - x0) * (y1 - y0))
                if score > pick.get(key, ((False, 0),))[0]:
                    pick[key] = (score, f, o["bbox"])
    out = {}
    for (gid, cam), (_, f, (x0, y0, x1, y1)) in pick.items():
        cap = cv2.VideoCapture(str(paths[cam]))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        cap.release()
        if ok:
            cut = prep[cam](f, img)[max(0, y0) : y1, max(0, x0) : x1]
            out[gid, cam] = (first[gid, cam], Image.fromarray(cut.copy()))
    return out


def render(videos, meta_path, out, cfg, start=0.0, duration=None, music=None,
           blur=True, debug_dir=None):  # fmt: skip
    meta = load_meta(meta_path)
    paths = {Path(v).stem: Path(v) for v in videos}
    if set(paths) != set(meta) or len(paths) != 3:
        raise SystemExit(f"cần đúng 3 video đặt tên theo cam {sorted(meta)}, nhận {sorted(paths)}")
    cams = sorted(paths)
    vids = {c: Video(paths[c]) for c in cams}
    lay, fps = cfg["layout"], cfg["fps"]
    end = min(v.n / v.fps for v in vids.values())
    if duration:
        end = min(end, start + duration)

    mapper = HomographyMapper.load(REPO / "configs/lab/homography")
    ground = defaultdict(dict)  # frame -> gid -> (x, y, cams)
    events = []  # (t, cam, event)
    for cam in cams:
        for f, r in meta[cam].items():
            events += [(r["t"], cam, {**e, "cam": cam}) for e in r["events"]]
            for o in r["objects"]:
                if o["gid"] is None:
                    continue
                p = mapper.project(cam, ((o["bbox"][0] + o["bbox"][2]) / 2, o["bbox"][3]))
                if p is None:
                    continue
                x, y, seen = ground[f].get(o["gid"], (0.0, 0.0, ()))
                n = len(seen)
                ground[f][o["gid"]] = (
                    (x * n + p[0]) / (n + 1),
                    (y * n + p[1]) / (n + 1),
                    (*seen, cam),
                )
    events.sort(key=lambda e: (e[0], e[1], e[2]["gid"]))
    shown = [e for e in events if e[2]["type"] in ("handoff", "new_id")]
    handoffs = [(t, e["gid"]) for t, _, e in shown if e["type"] == "handoff" and start <= t <= end]
    first_seen = {}
    for t, _, e in shown:
        first_seen.setdefault(e["gid"], t)
    floor = panels.FloorMap(ground, 1080, lay["minimap"][1])

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", "1080x1920", "-r", str(fps), "-i", "-"]  # fmt: skip
    if music:
        cmd += ["-stream_loop", "-1", "-i", str(music), "-c:a", "aac", "-shortest"]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(out)]  # fmt: skip
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    n_out = int((end - start) * fps)
    picks = {}
    if debug_dir:
        debug_dir = Path(debug_dir)
        debug_dir.mkdir(parents=True, exist_ok=True)
        for k, (t, _) in enumerate(handoffs[:3]):
            picks[int((t - start + 0.4) * fps)] = f"handoff{k}_t{t:.1f}.png"
        for k, frac in enumerate((0.15, 0.55, 0.9)):
            picks.setdefault(int(frac * n_out), f"normal{k}.png")

    def prepare(cam):
        def run(i, img):
            if blur:
                blur_frame(img, meta[cam].get(i, {}).get("blur", []))
            return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        return run

    prep = {c: prepare(c) for c in cams}
    crops = best_crops(meta, paths, prep)
    main_cam, prev_cam, switched = (shown[0][1] if shown else cams[0]), None, -9.0
    pan = {c: None for c in cams}
    for k in range(n_out):
        t = start + k / fps
        idx = {c: int(t * vids[c].fps + 1e-6) for c in cams}
        frames = {c: vids[c].at(idx[c], prep[c]) for c in cams}
        recs = {c: meta[c].get(idx[c], {"objects": []}) for c in cams}

        # latest event for the banner, latest handoff for the gallery
        recent = [e for e in shown if t - cfg["banner_s"] < e[0] <= t]
        hand = [e for e in recent if e[2]["type"] == "handoff"]
        active = (hand or recent)[-1] if recent else None
        past = [e for e in shown if e[0] <= t and e[2]["type"] == "handoff"]
        if active and active[1] != main_cam and t - switched >= cfg["focus_hold_s"]:
            prev_cam, main_cam, switched = main_cam, active[1], t

        state = {}
        for _, _, e in recent:
            state[e["gid"]] = "HANDOFF" if e["type"] == "handoff" else "NEW"

        def trails(c):
            out = defaultdict(list)
            for i in range(max(0, idx[c] - int(cfg["trail_s"] * vids[c].fps)), idx[c] + 1, 2):
                for o in meta[c].get(i, {}).get("objects", []):
                    if o["gid"] is not None:
                        out[o["gid"]].append(((o["bbox"][0] + o["bbox"][2]) / 2, o["bbox"][3]))
            now = {o["gid"] for o in recs[c]["objects"]}
            return {g: p for g, p in out.items() if g in now}

        def big(c):
            h, w = frames[c].shape[:2]
            cw = min(w, round(h * 1080 / lay["main"][1]))
            xs = [(o["bbox"][0] + o["bbox"][2]) / 2 for o in recs[c]["objects"] if o["gid"]]
            target = float(np.mean([min(xs), max(xs)])) if xs else w / 2
            pan[c] = target if pan[c] is None else pan[c] + 0.06 * (target - pan[c])
            x0 = int(min(max(pan[c] - cw / 2, 0), w - cw))
            return hud.tile(frames[c], c, recs[c]["objects"], trails(c), (x0, cw),
                            (1080, lay["main"][1]), True, state)  # fmt: skip

        canvas = Image.new("RGB", (1080, 1920), BG)
        view = big(main_cam)
        fade = (t - switched) / cfg["crossfade_s"]
        if prev_cam and fade < 1:
            view = Image.blend(big(prev_cam), view, max(0.0, fade))
        canvas.paste(view, (0, lay["main"][0]))
        for j, c in enumerate(x for x in cams if x != main_cam):
            _h, w = frames[c].shape[:2]
            im = hud.tile(frames[c], c, recs[c]["objects"], trails(c), (0, w),
                          (538, lay["small"][1]), False, state)  # fmt: skip
            canvas.paste(im, (j * 542, lay["small"][0]))

        panels.banner(canvas, *lay["banner"], active[2] if active else None)
        count = sum(1 for s in first_seen.values() if s <= t)
        panels.gallery(
            canvas,
            *lay["gallery"],
            count,
            past[-1][2] if past else None,
            {k: im for k, (f, im) in crops.items() if f / vids[k[1]].fps <= t + 1},
        )

        paths_m = defaultdict(list)
        f25 = idx[cams[0]]
        for i in range(max(0, f25 - 100), f25 + 1, 5):
            for gid, (x, y, _) in ground.get(i, {}).items():
                paths_m[gid].append((x, y))
        floor.draw(canvas, lay["minimap"][0], {g: paths_m[g] for g in ground.get(f25, {})
                                               if paths_m[g]})  # fmt: skip
        panels.timeline(canvas, *lay["timeline"], t, start, end, handoffs)

        ff.stdin.write(canvas.tobytes())
        if k in picks:
            canvas.save(debug_dir / picks[k])
        if k % 150 == 0:
            print(f"khung {k}/{n_out}", flush=True)
    ff.stdin.close()
    if ff.wait():
        raise SystemExit("ffmpeg lỗi")
    print("đã ghi", out)
