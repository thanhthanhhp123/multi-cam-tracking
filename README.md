<h1 align="center">Multi-Camera People Tracking on NVIDIA DeepStream</h1>

<p align="center">
  <img alt="Python 3.10" src="https://img.shields.io/badge/python-3.10-3776AB?logo=python&logoColor=white">
  <img alt="DeepStream 7.1" src="https://img.shields.io/badge/DeepStream-7.1-76B900?logo=nvidia&logoColor=white">
  <img alt="TensorRT 10" src="https://img.shields.io/badge/TensorRT-10-76B900?logo=nvidia&logoColor=white">
  <img alt="Redis Streams" src="https://img.shields.io/badge/Redis-Streams-DC382D?logo=redis&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-WebSocket-009688?logo=fastapi&logoColor=white">
  <a href="https://github.com/thanhthanhhp123/multi-cam-tracking/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/thanhthanhhp123/multi-cam-tracking/actions/workflows/ci.yml/badge.svg"></a>
</p>

**MTMCT** (Multi-Target Multi-Camera Tracking): follow people across 3–4 IP cameras and assign a
**consistent Global ID** as they move from one camera to the next — for camera pairs with
overlapping fields of view *and* pairs with none.

<p align="center">
  <img src="docs/assets/cross_camera.gif" alt="Live dashboard: three people tracked across two cameras, each keeping one Global ID" width="90%">
  <br><em>Live dashboard — ground-plane map with camera footprints, live positions and per-Global-ID
  trajectory trails. Three identities, each seen in both cameras, each holding a single Global ID
  across the hand-off. (Replayed metadata; see <a href="#demo">Demo</a>.)</em>
</p>

> Graduation thesis project. Every technical decision is written up with its rationale in
> [`docs/worklog/`](docs/worklog/) (50 sessions); every accuracy number in this README is
> reproducible from a recorded fixture with no GPU required.

### Highlights

| | |
|---|---|
| **Cross-camera accuracy** (own 3-camera lab, 8 sessions, leave-one-session-out) | **HOTA 79.5 · IDF1 90.4 · identity hand-over 82 %** (overlap 94 %, non-overlap 80 %) |
| **vs. appearance-only online baseline** (same tracklets, same Re-ID) | **+15.6 HOTA**, +23 pts hand-over — and the same margin on held-out sessions |
| **Real time** (wall clock, 3 × 1080p, RTX A4000) | frame latency p95 **206 ms**, time to Global ID p95 **888 ms** — both under the 1 s target |
| **Throughput** | ~176 FPS/stream on RTX A4000, ~108 FPS/stream on a **Tesla T4** (25 fps needed) |
| **Minimum hardware** (T4, 3 streams, n = 3) | ~1.2 GB free VRAM, ~1 GB free RAM, 1 CPU core — accuracy unchanged down to that point |

---

## Contents

- [What this is](#what-this-is)
- [Architecture](#architecture)
- [Results — self-collected lab data](#results--self-collected-lab-data)
- [Results — WildTrack](#results--wildtrack)
- [Running on weak hardware](#running-on-weak-hardware)
- [Demo](#demo)
- [Quickstart](#quickstart-no-gpu-no-cameras)
- [The multi-camera association engine](#the-multi-camera-association-engine)
- [Self-collected data (M6)](#self-collected-data-m6)
- [Repository layout](#repository-layout)
- [Engineering notes](#engineering-notes)

---

## What this is

A three-tier system, decoupled through **Redis Streams**:

1. **`src/ds_pipeline/`** — an NVIDIA DeepStream pipeline (YOLO11 → TensorRT detector,
   NvDCF tracker with an integrated Re-ID extractor) that runs on an Ubuntu + NVIDIA GPU box
   and publishes per-frame metadata (bbox, per-camera track id, Re-ID embedding, timestamp).
2. **`src/mct/`** — the **multi-camera association engine** (the main contribution). Builds
   tracklets, maintains a per-identity gallery, scores candidate matches with appearance
   (cosine) + spatio-temporal + homography terms, solves assignment with the Hungarian
   algorithm, and writes Global IDs to SQLite. Runs anywhere — **no GPU needed**.
3. **`src/dashboard/`** — a FastAPI + WebSocket dashboard: ground-plane camera map, live
   positions, and trajectory lookup by Global ID.

**Why the Redis Streams boundary is the central design decision:** it lets the real metadata
stream be recorded from the GPU box once, then replayed on a laptop to develop and tune the
association engine — the part that carries the project and needs the most iteration — without
sitting next to the GPU.

The detector and Re-ID model are **pretrained, not trained from scratch** (YOLO11s on COCO,
OSNet from a domain-generalization checkpoint). The engineering contribution is the linkage
module, not the perception models.

## Architecture

```mermaid
flowchart TD
    CAM["IP cameras / video files"] -- RTSP --> DS
    subgraph GPU["src/ds_pipeline  ·  Ubuntu + NVIDIA GPU (Docker)"]
        DS["nvurisrcbin → nvstreammux → nvinfer (YOLO11 → TensorRT)<br/>→ nvtracker (NvDCF + Re-ID) → pad probe"]
    end
    DS -- "XADD mct:frames<br/>(msgpack: bbox + local_track_id + embedding + ts)" --> R
    R(["Redis Streams — the only boundary<br/>record ⇄ replay ⇒ dev needs no GPU"])
    R -- XREADGROUP --> MCT
    subgraph CPU["src/mct  ·  runs anywhere, no GPU"]
        MCT["tracklet builder → gallery → affinity<br/>(cosine + spatio-temporal + homography)<br/>→ Hungarian → Global ID → SQLite"]
    end
    MCT -- "XADD mct:global + SQLite" --> DASH["src/dashboard<br/>FastAPI + WebSocket"]
```

The contract between the two sides is a single message schema
([`src/common/schema.py`](src/common/schema.py)) — there is no other channel. A CI test
(`tests/test_no_gpu_imports.py`) enforces that nothing outside `src/ds_pipeline/` imports
`pyds`, GStreamer, TensorRT or CUDA.

## Results — self-collected lab data

Three Tiandy TC-C131N IP cameras: **cam01/cam02 overlap**, **cam03 does not**, so every session
contains all three hand-over types (overlap, non-overlap through a blind corridor, return to the
same camera). 12 sessions with consenting participants, annotated in CVAT. Pipeline =
YOLO11s 640 FP16 + NvDCF + OSNet (pretrained, **not fine-tuned**), DeepStream 7.1, 3 runs per
session. Scored with TrackEval on a virtual sequence of the 3 cameras (IoU 0.5) plus
**identity hand-over accuracy per pair type** (`eval.eval_handover`, Wilson 95 % CI).

<p align="center">
  <img src="docs/figures/04-camera-layout.svg" alt="Lab camera layout: overlapping pair cam01/cam02, non-overlapping cam03" width="80%">
</p>

Two baselines from the literature replace **only** the association step (same tracklets, same
embeddings, same scoring), with thresholds chosen by the same leave-one-session-out protocol.

**Selection set — 8 sessions, leave-one-session-out, 249 hand-overs**

| Method | HOTA | IDF1 | Overlap | Non-overlap | Return | Hand-over total [95 % CI] | Real time |
|---|---:|---:|---:|---:|---:|---:|:---:|
| Online, appearance only [Gaikwad & Karmakar] | 63.9 | 72.9 | 61 % | 60 % | 51 % | 59 % [52–65] | ✓ |
| **This system (online)** | **79.5** | **90.4** | **94 %** | **80 %** | 58 % | **82 % [77–86]** | ✓ |
| Offline hierarchical clustering [Szűcs et al.] | 81.2 | 93.6 | 94 % | 85 % | 87 % | 89 % [85–92] | ✗ |
| Ceiling: perfect association on the same tracklets | 82.5 | 95.4 | 97 % | 97 % | 87 % | 95 % [92–97] | — |

**Held-out set — 4 sessions, 240 hand-overs.** Configuration frozen first, then one run for all four rows. (Over the whole project this set was scored 7 times, each time only after a decision was frozen.)

| Method | HOTA | IDF1 | Hand-over total [95 % CI] |
|---|---:|---:|---:|
| Online, appearance only | 45.6 | 47.0 | 30 % [25–36] |
| **This system (online)** | **61.2** | **67.2** | **57 % [50–63]** |
| Offline clustering | 70.9 | 79.2 | 70 % [64–75] |
| Ceiling (perfect association) | 75.2 | 88.3 | 75 % [69–80] |

Reading the tables honestly:

- Against the other **online** method the system wins by ~16 HOTA on both sets.
- Offline clustering is better, most clearly on held-out data, because it sees the whole session
  before deciding — it cannot give an ID within 1 s, so it is a reference, not a competitor.
- The held-out sessions are harder than the selection set (crowded scenes, two people in the same
  shirt): non-overlap hand-over drops to 33 % (12/36). Failure cases are documented with images
  in [`docs/report/defense_numbers.md`](docs/report/defense_numbers.md).
- Re-ID was checked as a suspect and cleared: rank-1 across cameras is 94 % on whole tracklets
  but 60 % on the first 5 frames, so the loss is in **deciding too early**. Hence the engine
  assigns immediately and **revises once** after N frames (`association.revise_after_frames`).
  A stronger Re-ID model (CLIP-ReID) was tried and did not help end to end.

## Results — WildTrack

All numbers are measured on the **WildTrack** dataset (7 overlapping HD cameras, 2 fps
annotations, identity labels consistent across cameras), scored with **TrackEval**. Pipeline
runs are not bit-reproducible (NvDCF id assignment varies run to run by ~0.5 HOTA), so every
pipeline number below is a mean ± sample std over **n = 3** independent pipeline runs.

### Cross-camera HOTA, decomposed by layer

Image-box protocol: IoU 0.5 on a virtual sequence concatenating the 7 cameras, full frame.
Real pipeline = YOLO11s 640 FP16 + NvDCF + OSNet Re-ID on a Tesla T4.

| Configuration | HOTA | AssA | IDF1 | DetA |
|---|---:|---:|---:|---:|
| **Real DeepStream pipeline** (this system) | **15.70 ± 0.46** | 10.47 | 20.08 | 24.12 |
| Ground-truth boxes, NvDCF track ids, same engine | 26.14 ± 0.28 | 15.92 | 26.76 | 42.94 |
| Ground-truth boxes **and** ids (oracle tracker), same engine | 39.15 ± 1.78 | 35.00 | 43.31 | 43.85 |
| Same boxes + ids, **perfect** association (ceiling) | 49.31 | 53.87 | 62.20 | 45.14 |

Reading the ladder: the largest single loss is **detection coverage** — even the ceiling only
covers ~45% of the ground-truth boxes. Of the association accuracy lost below that ceiling,
roughly **half is the per-camera tracker** (NvDCF fragments/mixes identities at 2 fps) and
**half is the cross-camera engine** — there is no single bottleneck.

Scored the way WildTrack papers do it (one ground-plane point per person, matched within 1 m,
inside the annotated 12 × 36 m area, no NMS), the real pipeline reaches **HOTA 31.1 ± 0.9**.
It is still not directly comparable to those papers: they fuse views inside a network trained
on WildTrack; this system trains nothing on WildTrack.

Key measured decisions (see [`docs/worklog/`](docs/worklog/README.md)):

- **Same-camera tracklet stitching** using position + walking-speed continuity through the
  camera's own homography: HOTA 14.37 → **16.21**, AssA 8.75 → **11.13** (same recorded
  stream, engine is deterministic). A control that only loosens the cost threshold instead
  makes it *worse* — the gain is a real geometric constraint.
- **Run the Hungarian solver per camera, not globally**: a one-to-one match across cameras
  loses N−1 tracklets for anyone seen in N cameras (pairwise recall 0.06 → 0.37 when fixed,
  measured with ideal single-camera tracking).
- **Online beats offline** here: geometric constraints are functions of time, so near-real-time
  assignment gives trajectories that actually overlap in time (F1 0.93 vs 0.77, again with
  ideal single-camera tracking — an upper bound, not system performance).

### Pipeline performance

Measured on rented GPUs, DeepStream 7.1 / CUDA 12.6 / TensorRT 10, YOLO11s FP16 640:

| Metric | Value | Setup |
|---|---|---|
| Throughput with Re-ID | 175 FPS/stream | 4 × 1080p, RTX 3090, `sync=false` |
| Throughput without Re-ID | 193 FPS/stream | same |
| Re-ID cost | −9.4% FPS | same |
| VRAM (4 streams + Re-ID) | 1.57 GB | same |
| Frame latency (camera frame → shown on `mct:global`), p50 / p95 | ≈ 0.13 s / ≈ 0.19 s | ~31 fps replay, position path at 100 ms (+~75 ms pipeline) |
| — same, position path off (updates only when the window closes) | 0.61 s / 1.05 s | 4 × 1080p, Tesla T4, real-time source, `window_ms` 1000 |
| — of which is not waiting for the association window | ≈ 80 ms (p99) | same |
| Time to Global ID (person's first frame in a camera → first Global ID on `mct:global`), p50 / p95 | ≈ 0.55 s / ≈ 0.94 s | ~31 fps replay, `window_ms` 500 (default), `min_frames` 5 (+~75 ms pipeline) |
| — same, `window_ms` 1000 (default until session 33) | ≈ 0.94 s / ≈ 1.11 s | same |

**Latency definition** (fixed in session 32, `docs/worklog/2026-10-02-32-*`). The < 1 s target
applies to two quantities, both measured from the frame reaching DeepStream to the result
appearing on `mct:global` (the dashboard's only source), and both must be below 1 s at **p95**:

- *frame latency*: for every frame of a person who already has a Global ID, how late it shows up;
- *time to Global ID*: from a person's first frame in a camera to their first Global ID.

If the engine only publishes when an association window closes, a frame that arrives early in
the window waits for almost the whole `window_ms`. The older "106 ms median" only measured the
newest frame of each update, which is the best point of that sawtooth. Re-emissions when a
tracklet closes and the final flush at end of input are excluded, because they carry no new
information. `python -m tools.latency_report` grades both quantities.

**Position path** (`publish.position_interval_ms`, default 100). Once a tracklet has a Global ID
it never changes owner, so the engine publishes its new position as soon as the frame arrives, at
most once per interval. The position path does not wait for the window. It only reads the
gallery, so association results are unchanged. On WildTrack r1 the SQLite output with the path on
and off is identical row for row. The cost is about 7× more updates on `mct:global` (190/s
instead of 28/s on 4 streams) and about 4% engine throughput.

Thesis targets: 3–4 streams at ≥ 15 FPS/stream — met with headroom (7 crowded WildTrack
streams on a T4 give 13.5 FPS/stream). < 1 s latency — met for frame latency (≈ 0.19 s p95), and
for time to Global ID since the default window became 500 ms (≈ 0.94 s p95; 1000 ms gave ≈ 1.11 s).
On WildTrack (n = 3, both protocols) the 500 ms window costs no measurable accuracy. On the lab
data the **wall-clock** measurement (RTX A4000, 12 sessions × 3 runs, 3 × 1080p at 25 fps)
confirms both: frame latency p95 206 ms, time to Global ID p95 888 ms (95 % of tracklets under
1 s; the misses are people already in view when the pipeline starts).

## Running on weak hardware

Measured on a **Tesla T4** (the cheapest datacenter GPU on the rental market), 3 × 1080p, lab
session s2_1, each case run 3 times. Resources were taken away with a CUDA/RAM ballast and a CPU
quota (`cpulimit`) on the DeepStream process.

| Resource | Still runs | Breaks | How it breaks |
|---|---|---|---|
| Free VRAM | ≥ 1200 MiB — 110 FPS/stream, p95 205 ms | 1000 MiB | tracker Re-ID out of memory → exit code 1 |
| | | 600 MiB | **hangs silently** (GPU 0 %) → caught by the frame watchdog, exit code 2 |
| Free RAM | ≥ 1 GB — unchanged | 512 MiB | OOM killer (137) |
| CPU | 1 core — 65 FPS/stream, p95 208 ms | 0.5 core | degrades: p95 465 ms, time to Global ID > 1 s |
| All three at once | VRAM 1200 MiB + RAM 1 GB + 2 cores — unchanged | — | — |

Accuracy (HOTA 86.1, hand-over 27/27 on this session) is identical in every case that runs.

**When the engine process dies.** Frames are acknowledged only after the engine has taken
them, so a crash loses none. In-memory state (gallery, open tracklets) used to be lost: a
SIGKILL + restart on s2_1 gave everyone in view a new Global ID (HOTA 86.1 → 62–66). The engine
now **warm-starts**: it is deterministic, so on restart it replays from Redis every entry it
had consumed since it first started on this database, with the ID counters reset to that
point and nothing re-published. Killed at 25 %, 50 % and 75 % of the session, the SQLite output
is identical row for row to an uninterrupted run, and the replay takes under a second. Limit:
the stream must still hold that history (≈ 22 min for 3 streams at the default `MAXLEN`).
`python -m ds_pipeline` exits **1** on a GStreamer error, **2** on a stall
(`--startup-timeout-s`, `--stall-timeout-s`) and **3** when no frame ever reached the probe, so
a wrapper script always knows it failed.

When the association engine itself falls behind, the optional `realtime:` block (off by default)
drops the **oldest** frames from the live path — lag measured with Redis' own clock — while
SQLite keeps everything: p95 frame latency 4.1 s → 0.25 s at the cost of ~8 HOTA. Leaky queues
inside the GStreamer pipeline (`queues:`) were measured too and dropped nothing with file
sources, even under real GPU contention; they stay off.

## Demo

The clip above is the real dashboard driven by the association engine on replayed metadata —
no GPU, no cameras. **One command** (Docker only):

```bash
docker compose -f docker/compose.yml -f docker/compose.demo.yml up -d --build   # or: make demo
# -> http://localhost:8000
```

This starts Redis, the engine, the dashboard and a replayer that loops a synthetic 2-camera
scene. Every service restarts on crash (`restart: unless-stopped`), and the dashboard has a
health check (`/health`). Without Docker, the same thing in three shells:

```bash
docker compose -f docker/compose.yml up -d redis
python -m tools.make_synthetic_fixture --out tests/fixtures/two_cam_walk.jsonl

# shell 1 — engine: Redis frames → Global IDs → mct:global + SQLite
python -m mct --source redis --db data/demo.db \
    --topology configs/cameras/topology.yaml \
    --homography-dir configs/demo/synthetic_homography --publish

# shell 2 — dashboard
MCT_DB_PATH=data/demo.db MCT_HOMOGRAPHY_DIR=configs/demo/synthetic_homography \
    uvicorn dashboard.app:app --port 8000        # http://localhost:8000

# shell 3 — replay the metadata into Redis at original timing
python -m tools.replay_metadata --fixture tests/fixtures/two_cam_walk.jsonl
```

The demo runs on the **synthetic 2-camera fixture** (`make_synthetic_fixture` — a controllable
Re-ID model, documented in [`tests/fixtures/README.md`](tests/fixtures/README.md)); the
ground-plane calibration under `configs/demo/synthetic_homography/` is a stand-in for that
scene, not a real camera calibration. The WildTrack numbers in [Results](#results) use the
real 7-camera dataset. See [`docs/assets/README.md`](docs/assets/README.md) for how the
capture was made.

## Quickstart (no GPU, no cameras)

```bash
make dev            # venv + CPU dependencies (pip install -e ".[dev]")
make test           # GPU-marked tests are skipped automatically
make lint
```

Run the full data path end-to-end without a camera or a GPU:

```bash
make up                                      # start Redis
make fixture                                 # synthesize a 2-camera scene + ground truth
make replay                                  # replay into Redis at the original timing
make engine                                  # Redis → Global IDs → SQLite + mct:global
make dashboard                               # http://localhost:8000
```

`make help` lists every target.

**Environment split:** `src/ds_pipeline/` needs Ubuntu + an NVIDIA GPU (DeepStream does not
run on macOS/Windows). Everything else is designed to run GPU-free and is tested that way.
Tests and lint run on Python 3.10 to match the DeepStream 7.x container.

## The multi-camera association engine

<p align="center">
  <img src="docs/figures/03-association-algorithm.svg" alt="Association algorithm: query embedding, candidate gating, cost matrix, per-camera Hungarian, threshold, revise" width="85%">
</p>

For each local tracklet updated/closed at camera `c` at time `t`:

1. **Query embedding** = weighted mean of the tracklet's top-k highest-confidence embeddings
   (blurry/occluded crops dropped), L2-normalized.
2. **Candidate filtering** — exclusion constraint (drop any global track with a *time-overlapping*
   tracklet at the same camera) + spatio-temporal gating from `topology.yaml`
   (`t − t_last ∈ [t_min, t_max]` for the camera transition).
3. **Cost matrix** = `1 − cosine_similarity`; for overlapping camera pairs add `λ · d_ground`,
   the distance between foot points mapped to a common reference plane via homography, compared
   *at matching timestamps*.
4. **Hungarian** (`scipy.optimize.linear_sum_assignment`) on the masked matrix, **per camera**.
5. Accept a pair if `cost < τ`, else mint a new Global ID. `τ` can differ for cells backed by
   ground-plane evidence (`association.max_cost_geometric`): appearance-only pairs need a tight
   threshold, geometry-backed pairs a loose one, and a mixed overlap/non-overlap deployment
   cannot serve both with one number. When set, Hungarian runs on cost ÷ cell threshold.
6. Update the gallery (bounded append + EMA), write SQLite.
7. **Revise once** after `revise_after_frames` frames, when the tracklet has enough appearance
   evidence: the early decision is re-scored and corrected if a better owner exists.

Lab-only refinements, each kept only if it won under leave-one-session-out: a foot point
estimated from the head plane when feet are occluded (`foot_from_height`), a soft transit
window that admits late arrivals at a stricter cost (`transit_overdue_max_cost`), and
same-camera stitching that only relaxes when there is no competing candidate.

Two modes are kept: `online` (the delivered product, used for latency measurement) and
`offline` (batch Hungarian over completed tracklets, for comparison). Every threshold lives in
[`configs/mct.yaml`](configs/mct.yaml) — nothing is hardcoded, so the parameter sweep in M6
is a config change.

## Self-collected data (M6)

Recorded with three IP cameras: an overlapping pair plus one non-overlapping camera, so a single
session contains all three hand-over types. The full procedure — camera layout, floor markers,
recording scenarios, sync, CVAT conventions, GPU runs, scoring — is in
[`docs/m6/README.md`](docs/m6/README.md) (Vietnamese), with a printable
[recording-day checklist](docs/m6/checklist-ngay-quay.md) and the
[recording-laptop setup](docs/m6/laptop-ghi-hinh.md). The toolchain:

| Step | Tool |
|---|---|
| record all RTSP streams on one laptop (stream copy, stdlib + ffmpeg only) and measure inter-camera offsets from the laptop's receive clock | `tools.record_rtsp` |
| cut to a common window with those offsets (or a clap, for phones), VFR → CFR | `tools.sync_recordings` |
| floor points → homography (refuses the placeholder template) | `tools.calibrate_homography` |
| CVAT (frame step, abs/rel numbering auto-detected) → MOT GT + GT fixture | `tools.cvat_to_mot --fixture-out` |
| transit times between cameras from a calibration walk | `tools.estimate_transit` |
| pre-flight check before renting a GPU (catches the silent failures seen so far) | `tools.check_lab_setup` |
| pipeline runs + wall-clock latency on the GPU box | `docker/vast_lab.sh` |
| GT for pipeline tracklets (generic IoU + vote) | `tools.assign_gt` |
| n runs × config variants → TrackEval + **identity hand-over accuracy per pair type** (overlap / non-overlap / same-camera re-entry) | `eval.run_lab_eval`, `eval.eval_handover` |

The chain was rehearsed end to end on a synthetic session (`tools.make_synthetic_lab`: four
cameras with true homographies, CVAT XML with frame step 5 in both numbering styles, noisy
pipeline fixtures with id switches and false positives) with the real TrackEval.

## Repository layout

```
configs/     nvinfer/nvtracker configs, camera topology + homography, engine params (mct.yaml)
  lab/       self-collected data (M6): topology, floor points, streams, engine params — templates
src/
  common/    schema.py (the boundary), streams.py, config.py, logging.py   — shared, no GPU
  ds_pipeline/  builder.py, probes.py, reid_meta.py, sink.py               — GPU box only
  mct/       tracklet.py, gallery.py, affinity.py, associator.py, topology.py,
             homography.py, store.py, learned.py, realtime.py, baselines.py
  dashboard/ app.py, live.py, static/, templates/
  tools/     replay_metadata.py, record_metadata.py, calibrate_homography.py, ...
eval/        run_trackeval.py, diagnostics, ground truth (MOT format + global_id table)
tests/       fixtures/*.jsonl + test_*.py  (runs on a clean clone, no Redis, no GPU)
vidgen/      vertical demo-video renderer from recorded fixtures
docs/        thesis outline + worklog/ (per-session log) + adr/ (architecture decisions)
```

Every package under `src/` is runnable with `python -m <name>`.

## Engineering notes

The [`docs/worklog/`](docs/worklog/README.md) directory is a per-session log kept for the
thesis: each entry records what was decided, **why**, which alternatives were rejected, and the
numbers measured — with the GPU/model/resolution/stream-count config attached so results stay
reproducible. Highlights:

- **Measurement discipline.** NVIDIA's `NvMultiObjectTracker` silently ignores unknown or
  misplaced config keys, so "no warning in the log" is not proof a parameter took effect —
  every tracker parameter was verified by a falsifiable experiment (set it to an extreme value,
  check the behavior changed).
- **Upper bound vs system performance.** Numbers from the ground-truth-box fixture are always
  labelled "upper bound (ideal SCT)" — F1 0.75 there vs 0.17 on the real DeepStream stream is
  the honest gap.
- **Decomposing the error.** The 433 Global IDs the engine produces for 313 identities were
  broken down by an identity-conservation equation: ~50% junk (boxes matching no annotated
  person + per-camera id-switches, both outside `src/mct`), the rest fragmentation vs merge.
  A later check showed most "false positive" boxes are real people standing *outside* the
  area WildTrack annotates, so full-frame scores understate the detector — hence the second,
  ground-plane protocol above.

---

<sub>Thesis outline (Vietnamese, 7 chapters):
[`docs/DoAn_MultiCameraTracking_DeepStream.docx`](docs/DoAn_MultiCameraTracking_DeepStream.docx)
· Contributor guide: [`CLAUDE.md`](CLAUDE.md)</sub>
