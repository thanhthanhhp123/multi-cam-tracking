"""Write the per-frame metadata the renderer needs, from recorded pipeline output (no GPU).

    python vidgen/dump_meta.py --session s2_1 --out data/lab/vidgen/s2_1/meta.jsonl

Runs the association engine on the recorded fixture (original logic untouched), then writes one
JSON line per camera frame: objects with Global ID, events, boxes to blur. Also prints the time
ranges where the Global ID disagrees with ground truth, so they can be cut.
"""

import argparse
import json
import os
import sqlite3
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(REPO / "src")]
FPS = 25.0  # all lab videos (sync.json)


def derive_events(seen, fps, gap_s=2.0, min_visible_s=0.4):
    """seen: {gid: {cam: sorted frames}} -> [(frame, cam, type, gid, from_cam)]."""
    gap, need = int(gap_s * fps), int(min_visible_s * fps)
    events = []
    for gid, cams in seen.items():
        runs = []  # (first, last, cam) of continuous visibility
        for cam, frames in cams.items():
            start = prev = frames[0]
            for f in [*frames[1:], None]:
                if f is None or f - prev > gap:
                    if prev - start + 1 >= need:
                        runs.append((start, prev, cam))
                    start = f
                prev = f
        runs.sort()
        covered = None  # (last frame, cam) over all earlier runs
        for first, last, cam in runs:
            if covered is None:
                events.append((first, cam, "new_id", gid, None))
            else:
                others = [r for r in runs if r[0] < first and r[2] != cam]
                if others:
                    src = max(others, key=lambda r: min(r[1], first))[2]
                    events.append((first, cam, "handoff", gid, src))
                if first - covered[0] > gap:
                    events.append((covered[0] + 1, covered[1], "lost", gid, None))
            if covered is None or last > covered[0]:
                covered = (last, cam)
        if covered:
            events.append((covered[0] + 1, covered[1], "lost", gid, None))
    return sorted(events, key=lambda e: e[:4])


def load(path):
    out = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            out[r["cam_id"], r["frame_id"]] = r
    return out


def tracks_of(records):
    out = defaultdict(list)
    for (cam, f), r in records.items():
        for d in r["detections"]:
            out[cam, d["local_track_id"]].append((f, d["bbox"]))
    return out


def iou(a, b):
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    inter = max(0, w) * max(0, h)
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def report_errors(gt, objects):
    """Print time ranges where a person does not carry their usual Global ID."""
    obs = defaultdict(list)  # person -> [(frame, cam, gid)]
    for (cam, f), r in gt.items():
        for d in r["detections"]:
            best = max(objects.get((cam, f), []), key=lambda o: iou(d["bbox"], o[1]), default=None)
            if best and iou(d["bbox"], best[1]) >= 0.5 and best[0] is not None:
                obs[d["local_track_id"]].append((f, cam, best[0]))
    main = {p: Counter(g for *_, g in v).most_common(1)[0][0] for p, v in obs.items()}
    bad = defaultdict(list)
    for p, v in obs.items():
        for f, cam, g in v:
            if g != main[p]:
                bad[p, cam, g].append(f)
    spans = []
    for (p, cam, g), frames in bad.items():
        frames.sort()
        start = prev = frames[0]
        for f in [*frames[1:], None]:
            if f is None or f - prev > 25:
                owner = [q for q, m in main.items() if m == g and q != p]
                why = f"nhầm sang người {owner[0]}" if owner else "đổi ID"
                spans.append((start / FPS, prev / FPS, cam, p, main[p], g, why))
                start = f
            prev = f
    print(f"\nĐoạn ID sai so với ground truth ({len(spans)}):")
    for s, e, cam, p, m, g, why in sorted(spans):
        print(f"  {s:6.1f}–{e:5.1f} s  {cam}  người {p}: ID #{g} thay vì #{m} ({why})")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--session", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--run", default="r1")
    p.add_argument("--fixtures", type=Path, default=REPO / "data/lab/gpu_s42/data/fixtures")
    p.add_argument("--gt-dir", type=Path, default=REPO / "data/fixtures")
    a = p.parse_args()
    from blur import blur_plan

    cfg = yaml.safe_load((Path(__file__).parent / "config.yaml").read_text(encoding="utf-8"))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    db = a.out.with_suffix(".db")
    db.unlink(missing_ok=True)
    fixture = a.fixtures / f"lab_{a.session}_{a.run}.jsonl"
    subprocess.run(
        [sys.executable, "-m", "mct", "--source", str(fixture), "--db", str(db),
         "--config", "configs/lab/lab.mct.yaml", "--topology", "configs/lab/topology.yaml",
         "--homography-dir", "configs/lab/homography"],
        cwd=REPO, env={**os.environ, "PYTHONPATH": str(REPO / "src")}, check=True,
    )  # fmt: skip
    con = sqlite3.connect(db)
    spans = defaultdict(list)
    for cam, local, s, e, gid in con.execute(
        "SELECT cam_id, local_track_id, start_ms, end_ms, global_id FROM appearances"
    ):
        spans[cam, local].append((s, e, gid))
    con.close()

    run = load(fixture)
    objects, seen, emb = {}, defaultdict(lambda: defaultdict(list)), defaultdict(list)
    for (cam, f), r in sorted(run.items(), key=lambda kv: kv[0][1]):
        rows = []
        for d in r["detections"]:
            local, ts = d["local_track_id"], r["ts_ms"]
            gid = next((g for s, e, g in spans[cam, local] if s <= ts <= e), None)
            rows.append((gid, d["bbox"], d["confidence"], local))
            if gid is not None:
                seen[gid][cam].append(f)
                if d.get("embedding"):
                    emb[gid, cam].append((f, d["embedding"]))
        objects[cam, f] = rows

    from common.schema import read_jsonl  # embeddings are base64 in the JSONL

    vec = {}
    for m in read_jsonl(fixture):
        for d in m.detections:
            if d.embedding is not None:
                vec[m.cam_id, m.frame_id, d.local_track_id] = d.embedding

    def mean_vec(gid, cam, lo, hi):
        vs = [
            vec[cam, f, o[3]]
            for f in seen[gid][cam]
            if lo <= f <= hi
            for o in objects[cam, f]
            if o[0] == gid and (cam, f, o[3]) in vec
        ]
        if not vs:
            return None
        v = np.mean(vs, axis=0)
        return v / np.linalg.norm(v)

    events = defaultdict(list)
    for f, cam, kind, gid, src in derive_events(seen, FPS, **cfg["events"]):
        ev = {"type": kind, "gid": gid}
        if kind == "handoff":
            a_vec = mean_vec(gid, src, 0, f + 25)
            b_vec = mean_vec(gid, cam, f, f + 50)
            sim = None if a_vec is None or b_vec is None else round(float(a_vec @ b_vec), 2)
            ev.update(from_cam=src, to_cam=cam, sim=sim)
        events[cam, f].append(ev)

    gt = load(a.gt_dir / f"lab_{a.session}_gt.jsonl")
    runs = [load(a.fixtures / f"lab_{a.session}_r{i}.jsonl") for i in (1, 2, 3)]
    blur = blur_plan([tracks_of(x) for x in [gt, *runs]])
    cams = sorted({c for c, _ in run})
    last = max(f for _, f in run)
    with a.out.open("w", encoding="utf-8") as fh:
        for f in range(last + 1):
            for cam in cams:
                rec = {
                    "cam": cam,
                    "frame": f,
                    "t": f / FPS,
                    "objects": [
                        {"id": local, "gid": gid, "conf": round(conf, 2),
                         "bbox": [round(x), round(y), round(x + w), round(y + h)]}
                        for gid, (x, y, w, h), conf, local in objects.get((cam, f), [])
                    ],
                    "events": events.get((cam, f), []),
                    "blur": [*blur.get((cam, f), []), [*cfg["blur_zones"][cam], 1]],
                }  # fmt: skip
                fh.write(json.dumps(rec) + "\n")
    print("đã ghi", a.out)
    report_errors(gt, objects)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
