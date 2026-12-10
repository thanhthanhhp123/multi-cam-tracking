::: {custom-style="Center"}
**PHENIKAA UNIVERSITY**

**FACULTY OF [TODO: faculty]**

**CAPSTONE DESIGN REPORT**

**REAL-TIME MULTI-TARGET MULTI-CAMERA TRACKING ON NVIDIA DEEPSTREAM**
:::

| Student name | Student ID | Cohort |
|---|---|---|
| [TODO: student name] | [TODO] | [TODO] |

Course Instructor: [TODO: supervisor name, title]

Sponsor/Client: none (academic project)

[TODO: month], 2026

*This report is submitted to the Faculty of [TODO], School of Engineering, Phenikaa University in partial fulfillment of the requirements of the Capstone Project course [TODO: course code].*

# LETTER OF TRANSMITTAL

To: [TODO: supervisor name], Faculty of [TODO], School of Engineering, Phenikaa University, Hanoi, Vietnam.

Dear [TODO: supervisor name],

We have been working on the design of a real-time multi-target multi-camera tracking (MTMCT) system built on NVIDIA DeepStream. The design process aimed to give every person a single Global ID while they move between three IP cameras, both where the views overlap and where they do not, under the constraints of: (1) a latency below 1 s, (2) pretrained detector and re-identification models only, (3) a three-camera lab built from low-cost IP cameras, and (4) consent-based handling of recordings of real people. We tested and evaluated the solution on the public WildTrack dataset and on 12 self-recorded lab sessions processed by the real DeepStream pipeline.

This is the final report of the project. If you have any concerns, questions, or feedback, please contact the team at [TODO: e-mail]@st.phenikaa-uni.edu.vn.

Sincerely,

[TODO: signature, student name]

# LIST OF TABLES

[TODO: regenerate after final edit; Word: References → Insert Table of Figures.]

# LIST OF PICTURES AND GRAPHS

[TODO: regenerate after final edit.]

# LIST OF ABBREVIATIONS

| No. | Abbreviation | Detail |
|---|---|---|
| 1 | MTMCT | Multi-Target Multi-Camera Tracking |
| 2 | SCT | Single-Camera Tracking |
| 3 | Re-ID | Person re-identification |
| 4 | HOTA | Higher Order Tracking Accuracy |
| 5 | IDF1 | Identity F1 score |
| 6 | AssA / DetA | Association / Detection accuracy (HOTA components) |
| 7 | LOSO | Leave-one-session-out cross-validation |
| 8 | LC | Linking ceiling: perfect association on the real tracklets |
| 9 | NvDCF | NVIDIA discriminative correlation filter tracker |
| 10 | RTSP | Real Time Streaming Protocol |
| 11 | MV3DT | NVIDIA multi-view 3D tracking (baseline) |

# 1. EXECUTIVE SUMMARY

## 1.1. Project summary

The goal of this project is a system that keeps one consistent **Global ID** for each person as they walk through the fields of view of three IP cameras. Two kinds of camera pairs matter. In *overlapping* pairs the same floor area is seen from two angles, so positions can be compared. In *non-overlapping* pairs a person disappears for several seconds, so only appearance and travel time are available. A person who leaves a camera and returns to it is a third case. Figure 1 shows the output of the finished system on one of our recordings: the same person carries ID 1 in cam01 and cam02, while two other people in cam03 carry IDs 3 and 4.

![Figure 1. Output of the system on lab session s2_1 (run 1, t = 26 s). The three camera views carry the Global ID assigned by the association engine; the panel at the bottom right lists the IDs on screen. Heads are blurred.](media/real_layout.jpg){width=100%}

The need comes from security, retail analytics and smart buildings, where per-camera tracking alone cannot answer "where did this person go next?". The design is constrained by a real-time requirement (3–4 streams, at least 15 FPS per stream, end-to-end latency below 1 s), by the use of off-the-shelf models, and by the privacy of the people recorded.

Technically, detection (YOLO11s), single-camera tracking (NvDCF) and re-identification (OSNet x1.0) run in an NVIDIA DeepStream 7.1 pipeline on a GPU. The main contribution is a GPU-free **association module** (`src/mct/`, about 947 automated tests) that combines appearance, camera topology (transit-time windows) and ground-plane geometry (homography), solved online with a per-camera Hungarian assignment. The GPU and the association module are decoupled by Redis Streams, so every association experiment can be replayed on a laptop.

On the lab sessions used to select parameters, the final configuration reaches HOTA 79.5, IDF1 90.4 and 82% identity-handover accuracy. On a held-out group of harder sessions (crowds, same-colour clothing) it reaches HOTA 61.2, IDF1 67.2 and 57% handover accuracy. The 95th-percentile time to Global ID is 679 ms on the fixture clock and 888 ms on a real clock.

## 1.2. Problem definition and background / technical review

Multi-camera tracking is hard for three reasons. A person looks different from different angles and under different lighting. Cameras may not overlap, so geometry says nothing during the gap. And the decision must be made while the person is still on screen, which leaves only a few frames of evidence.

The stakeholders are the operators who need a consistent identity across cameras, and the people being recorded, whose privacy must be protected. Existing commercial systems are expensive and closed. Research systems usually report results on public datasets in which all cameras overlap, and the best of them (for example NVIDIA MV3DT, IDF1 96.5 on WildTrack) handle overlapping cameras only. This project addresses the mixed case, in real time, on low-cost hardware.

## 1.3. Design process

**Process.** The project followed four steps.

1. We built the three-tier architecture (GPU pipeline, Redis Streams, association engine) and a replay tool so that development did not require a GPU.
2. We measured the error of each layer on WildTrack before tuning anything. Replacing detection and tracking with ground truth doubled ground-plane HOTA (31.1 to 63.8), so most of the loss was in the input layers, not in association (Section 3.2.1). Two alternative detectors (PeopleNet Transformer, YOLO26s) were tested and did not beat YOLO11s.
3. We recorded our own three-camera lab dataset (12 sessions) and developed the association module on it with leakage-free cross-validation.
4. We evaluated on a held-out group and wrote down the failures.

**Materials.**

| Component | What was used |
|---|---|
| Cameras | 3 Tiandy TC-C131N IP cameras, 3 MP, 4 mm lens, 25 fps, recorded at 1920×1080 on one laptop with `ffmpeg` |
| GPU | NVIDIA RTX A4000 (16 GB), rented per session on Vast.ai; driver 580, DeepStream 7.1 container, TensorRT FP16 |
| Detector | YOLO11s, COCO pretrained, 640×640 input, person class only, not fine-tuned |
| Re-ID | OSNet x1.0, MSMT17 domain-generalization checkpoint, 512-d, not fine-tuned |
| Tracker | NvDCF (NvMultiObjectTracker) with the built-in ReID extractor |
| Message bus / storage | Redis Streams, MessagePack, SQLite |
| Dashboard | FastAPI with WebSocket, browser front-end |
| Evaluation | TrackEval (HOTA, IDF1), annotations with CVAT |
| Languages / tools | Python 3.10, SciPy (Hungarian), NumPy, pytest (947 tests), ruff |

: Table 1. Materials.

**Project schedule.** [TODO: replace with the actual calendar from the proposal; see Appendix 3.]

## 1.4. Results

Table 2 summarises the results. Accuracy is reported on two groups of lab sessions. The *selection* group (8 sessions, 2–4 people) was used for leave-one-session-out parameter selection. The *held-out* group (4 sessions: overlap, crowd and same-colour scenarios) was scored once with the frozen configuration.

| Item | Selection group | Held-out group |
|---|---|---|
| HOTA | 79.5 | 61.2 |
| IDF1 | 90.4 | 67.2 |
| Handover accuracy, total [95% CI] | 82% [77–86] | 57% [50–63] |
| Overlapping handovers | 94% | 54% |
| Non-overlapping handovers | 80% | 33% |
| Return to same camera | 58% | 92% |
| Time to first Global ID, p95 | 679 ms (fixture clock) | 680 ms (fixture clock) |

: Table 2. Headline accuracy on the lab dataset (3 pipeline runs per session; real DeepStream metadata).

The main weakness is the non-overlapping handover on the held-out group (33%, n = 36). It fails when two people enter a camera at the same time, and when they wear the same colour (mean OSNet cosine between the two people is 0.84, against 0.67 in the selection group).

## 1.5. Recommendations

The system meets the speed and latency targets with a wide margin and gives usable identities in sparse scenes. It is not yet reliable in crowds or with similar clothing. We recommend, in order:

1. Record new sessions for testing. The held-out group has been inspected seven times, so further tuning on it would be biased.
2. Diagnose the 58% return accuracy on the selection group, the largest remaining error there.
3. Measure the cam02–cam03 transit window, which is currently a placeholder.
4. Evaluate a stronger re-ID checkpoint or a clothing-independent cue for the same-colour case.

# 2. PROBLEM DEFINITION AND BACKGROUND

## 2.1. Problem statement

Given $M$ cameras, the system must detect each person, track them inside each camera, and link the per-camera tracks (*tracklets*) into identities that persist across cameras. The target deployment has three cameras in a mixed topology (Figure 2):

- cam01 and cam02 **overlap** over a shared floor area;
- cam03 covers a corridor 12.4 m away and does **not** overlap with the others;
- people may **return** to a camera they have left.

Every session therefore contains the three handover types. The system must publish Global IDs fast enough to be shown on a live dashboard.

![Figure 2. Lab camera layout and the three handover types.](fig/04-camera-layout.png){width=90%}

Figure 3 summarises the three tiers of the system and the only interface between them.

![Figure 3. System architecture. The association engine never imports GPU libraries; it reads `mct:frames` and publishes Global IDs to `mct:global` and SQLite.](fig/01-architecture.png){width=60%}

## 2.2. Background and technical review

**Per-camera building blocks.** Person detection with YOLO-family detectors is mature. Single-camera tracking associates detections over time with motion and appearance. Re-ID models such as OSNet map a person crop to an embedding whose cosine similarity indicates identity. These parts are used as they are; the technical contribution is how their outputs are linked across cameras.

**Related systems.**

| System | Cameras | Real time | Used here as |
|---|---|---|---|
| NVIDIA MV3DT (DeepStream 8, arXiv 2606.13127) | overlapping only | yes (27 FPS reported) | reference for the overlapping part; needs DeepStream 8 and driver ≥ 580 |
| Gaikwad and Karmakar (2021), online appearance-only association | any | yes | baseline 1 (implemented) |
| Szűcs et al. (2023), offline hierarchical clustering | any | no | baseline 2 (implemented) |
| MVDet, EarlyBird, TrackTacular | overlapping only | – | not comparable: they learn view fusion on WildTrack itself |

: Table 3. Related systems.

**Why a separate association module.** The proposal asks for mixed topologies in real time. In a mixed topology neither pure geometry (fails when views do not overlap) nor pure appearance (fails for similar clothing) is enough, so the association combines both with topology constraints.

## 2.3. Design criteria and constraints

### 2.3.1. Design criteria

Table 4 lists the specifications from the project proposal and how they were verified (Section 4.1).

| Specification | Unit | Target | Source |
|---|---|---|---|
| Number of simultaneous streams | streams | 3–4 | Proposal |
| Throughput per stream | FPS | ≥ 15 | Proposal |
| Per-frame latency, p95 | s | < 1 | Proposal |
| Time to first Global ID, p95 | s | < 1 | Proposal (definition fixed in project) |
| Detector and re-ID weights | – | pretrained, not trained on test data | Project decision |
| Camera pairs | – | overlapping and non-overlapping | Proposal |

: Table 4. Design specifications.

The proposal does not set a numeric target for identity accuracy. Accuracy is therefore reported with a confidence interval and compared with baselines and with the linking ceiling, not judged pass/fail.

### 2.3.2. Constraints

| Constraint | Description | Relation to the project |
|---|---|---|
| Technical | DeepStream needs a matching driver, CUDA and TensorRT; it does not run on macOS or on the development laptop. | The GPU pipeline is isolated in `src/ds_pipeline`. All other code imports no GPU library, which an automatic test enforces. |
| Economic | No sponsor; the GPU is rented by the hour. | Only short GPU sessions were used (about USD 0.4–0.7 each); every experiment other than pipeline runs is replayed on a CPU. |
| Schedule | One semester. | Pretrained models only; no training from scratch. |
| Legal and ethical | Recordings show real people. Consent forms prohibit uploading raw video or trajectories to cloud or GitHub. | Data stays on lab machines (`data/` is git-ignored). Faces are blurred in any published image. |
| Interoperability | The GPU side and the engine must evolve independently. | The only interface is a versioned message schema (`src/common/schema.py`). |
| Usability | Operators need a live view. | A web dashboard shows the camera layout, coverage and current Global IDs. |

: Table 5. Constraints.

# 3. DESIGN SOLUTIONS

## 3.1. Analysis and Synthesis

### 3.1.1. Architecture and message contract

The GPU pipeline writes one message per frame to the Redis stream `mct:frames`. The association engine reads it through a consumer group (`mct-engine`), and publishes Global IDs to `mct:global` and to SQLite. The dashboard reads from these. Because a stream can be recorded to a file (JSONL fixture) and replayed, every association experiment in this report is reproducible on a CPU, and the engine can be developed without access to a GPU.

The only interface is the schema in `src/common/schema.py`. Messages are MessagePack with the embedding as raw `float32` bytes (JSON would triple the size); fixtures use JSONL with base64 embeddings so that they can be read and edited by hand.

| Field | Meaning |
|---|---|
| `cam_id` | stable camera name (`cam01`…), matches the topology file; never the muxer index |
| `frame_id`, `frame_pts_ns` | frame counter and GStreamer PTS (internal sync) |
| `ts_ms` | wall-clock epoch in ms; all cross-camera time constraints use this |
| `frame_width`, `frame_height` | native resolution of the camera |
| `detections[]` | per person: `local_track_id`, `bbox = [x, y, w, h]` in native pixels, `confidence`, `embedding` |
| `embed_dim` | embedding length (512 for OSNet) |
| `stamps` | pipeline timestamps used for latency measurement |

: Table 6. Per-frame message (`FrameMessage`).

Two conventions removed classic bugs. First, DeepStream reports boxes in the resolution of `nvstreammux`, so the probe scales them back to the camera resolution. Second, embeddings are L2-normalised at the producer, so cosine similarity is a dot product. `local_track_id` is unique only inside one camera, so the global key of a track is `(cam_id, local_track_id)`.

### 3.1.2. DeepStream pipeline

![Figure 4. DeepStream pipeline on the GPU machine.](fig/02-deepstream-pipeline.png){width=36%}

`nvurisrcbin` decodes each camera (NVDEC), `nvstreammux` batches the streams, `nvinfer` runs YOLO11s (TensorRT FP16, person class only), and `nvtracker` (NvDCF) tracks and extracts a 512-d OSNet embedding per track (Figure 4). A pad probe rescales boxes, L2-normalises the embedding, stamps a wall-clock timestamp, and publishes the message.

**Model choice.** Detector and re-ID weights are not fine-tuned. The pretrained weights were already trained on the datasets one would fine-tune on (COCO for YOLO, Market-1501/MSMT17 for OSNet), so fine-tuning on a subset of the same data would cost GPU time without a measurable gain. On WildTrack a domain-generalization re-ID checkpoint outperformed a Market-1501 checkpoint by 25% in F1 (0.346 vs. 0.277), so generalisation beats in-domain specialisation here. Fine-tuning would only make sense with a measured domain gap, and it would be reported as an ablation.

**Silent-failure pitfalls found and fixed.** The pipeline produced no error in any of these cases, so each is recorded:

- `outputReidTensor: 1` is mandatory in the tracker config. Without it the tracker still extracts features internally but does not attach them to the metadata, and the pipeline "succeeds" without producing any usable embedding.
- NvMultiObjectTracker silently ignores unknown or misplaced keys. A parameter was verified only by an experiment that could be refuted (setting it to an extreme value and checking that behaviour changes).
- Installing `ultralytics` upgraded NumPy to 2.x inside the DeepStream image, and `nvtracker` then crashed without a message while building the ReID engine. NumPy is pinned to 1.26.4.
- Two of three rented GPU machines had a broken video decoder (the pipeline hung in `PREROLLING`) although every library was present. A 30-second decode test is now the first step on every new machine.

### 3.1.3. Cross-camera association

![Figure 5. Online association loop, executed every 500 ms of data time.](fig/03-association-algorithm.png){width=88%}

Every 500 ms of data time, each updated tracklet $T$ in camera $c$ is matched against the active Global tracks $G$ (Figure 5).

**Tracklets.** Detections of one `(cam_id, local_track_id)` form a tracklet. A tracklet takes part in association after $n_{\min} = 5$ frames and ends after 2 s without detections. Each tracklet keeps up to 32 embeddings and a ground-plane path.

**Ground-plane geometry.** Each camera is calibrated to one shared floor coordinate system with a homography $H_c$, estimated from tape-measured floor points (Section 3.1.4). The foot point is $(u,v) = (x + w/2,\; y + h)$ and

$$\begin{bmatrix} X \\ Y \\ 1 \end{bmatrix} \sim H_c \begin{bmatrix} u \\ v \\ 1 \end{bmatrix}.$$

When the feet are occluded the box bottom is unreliable. A second homography $H^{\mathrm{head}}_c$, fitted by least squares on unoccluded boxes, maps the head point to the ground (*head-plane foot model*), and the predicted foot point is $\hat{\mathbf p}_{\text{image}} = H_c^{-1}\,H^{\mathrm{head}}_c\,(x + w/2,\, y,\, 1)^{\top}$.

**Appearance.** The query embedding of a tracklet is the confidence-weighted mean of its $k = 8$ highest-confidence embeddings $\mathcal K$, L2-normalised, not the embedding of the last frame (which is often blurred or occluded):

$$\mathbf q_T = \frac{\sum_{i\in\mathcal K} s_i\,\mathbf f_i}{\bigl\lVert \sum_{i\in\mathcal K} s_i\,\mathbf f_i \bigr\rVert_2}.$$

Each Global track keeps a gallery of at most 32 embeddings (updated with an exponential moving average, $\alpha = 0.3$), and similarity is the best match in the gallery:

$$\mathrm{sim}(T,G) = \max_{\mathbf g \in \mathcal G_G} \mathbf g^{\top}\mathbf q_T .$$

**Ground distance.** Positions are compared at the *same time*. With $\mathcal S$ the set of shared timestamps (tolerance 200 ms),

$$d_{\text{ground}}(T,G) = \operatorname*{median}_{t \in \mathcal S} \lVert \mathbf p_T(t) - \mathbf p_G(t) \rVert_2 .$$

Without shared timestamps (gap $\Delta t$), a speed gate keeps only physically reachable pairs: $d \le d_{\max} + v_{\max}\Delta t$, with $d_{\max} = 3$ m and $v_{\max} = 2.5$ m/s. The first design compared the *end* of one trajectory with the *start* of another; on WildTrack this made the result worse, and it was replaced.

**Feasibility constraints.** A pair $(T,G)$ is infeasible ($C = \infty$) if $G$ already owns a tracklet in the same camera whose time span overlaps $T$ (mutual exclusion), or if the transit time from the last camera $c'$ falls before $t_{\min}^{c'\to c}$ of the topology window (Table 8). Two consecutive tracklets in one camera are *not* excluded: they are the signature of a tracker id switch and must be linkable.

**Soft upper window.** Diagnosis of the first-decision errors showed that 12 of 86 came from people who walked slower than $t_{\max}$ (26–37 s). Late arrivals are therefore kept, but only with stronger appearance evidence; early arrivals stay infeasible:

$$\Delta t > t_{\max} \;\Longrightarrow\; \text{feasible} \iff 1 - \mathrm{sim}(T,G) < \tau_{\text{late}} = 0.35 .$$

**Cost and assignment.**

$$C(T,G) = \bigl(1-\mathrm{sim}(T,G)\bigr) + \lambda\, d_{\text{ground}}(T,G), \qquad \lambda = 0.2 .$$

Cells with and without position evidence need opposite thresholds (appearance-only must be strict; with geometry, tightening appearance only rejects correct pairs), so each cell has its own budget: $\tau = 0.90$ with position evidence (overlap, or same-camera stitch) and $\tau = 0.40$ for appearance only. The Hungarian algorithm runs **per camera** on budget-normalised costs, and a pair is accepted when $C/\tau < 1$; otherwise a new Global ID is created:

$$\pi^\star = \arg\min_{\pi} \sum_{T} \frac{C\bigl(T,\pi(T)\bigr)}{\tau\bigl(T,\pi(T)\bigr)} .$$

One-to-one matching is valid only inside one camera. Applying it across cameras made a person seen by $N$ cameras lose $N-1$ tracklets to new IDs (recall 0.06 to 0.37 when fixed).

**Deferred revision.** Re-ID needs about 1 s of frames to be reliable (cross-camera rank-1 of 60% with the first 5 frames, against 94% with the whole tracklet), but the latency target forces a decision after about 0.4 s. The engine therefore publishes a provisional ID at 5 frames and revisits it once, when the tracklet reaches $N = 50$ frames ($\approx 2$ s at 25 fps):

$$G_0 = \pi^\star(T)\big|_{|T| = n_{\min}}, \qquad G_1 = \pi^\star\bigl(T \mid \mathbf q_T^{(N)}\bigr), \qquad G_1 \neq G_0 \Rightarrow T \text{ moves to } G_1 .$$

Latency is unchanged because the provisional ID is published immediately.

**Per-frame position path.** To meet the per-frame latency target, a person who already has a Global ID is published as soon as a frame arrives (at most every 100 ms), without waiting for the 500 ms association window. This lowered the p95 per-frame latency from 1.05 s to about 0.2 s without changing any association result.

**Pseudocode.**

```text
every window_ms (500 ms of data time):
  for each tracklet T updated in this window:
      q  = weighted mean of top-8 embeddings of T      # L2-normalised
      for each Global track G:
          if same-camera overlap with T:      C[T,G] = inf    # exclusion
          elif arrival earlier than t_min:    C[T,G] = inf    # topology
          elif arrival later than t_max and 1-sim >= 0.35: C[T,G] = inf  # soft window
          else: C[T,G] = (1 - sim(q, gallery(G))) + 0.2 * d_ground(T,G)
  for each camera c:
      assign = Hungarian( C[tracklets of c, :] / tau )
      for (T,G) in assign:
          if C[T,G] / tau < 1: T joins G  else: T gets a new Global ID
  for each T reaching 50 frames: recompute once; move T if the best G changes
```

**Parameters.** All thresholds live in `configs/lab/lab.mct.yaml` and are never hard-coded.

| Parameter | Value | Meaning |
|---|---|---|
| `window_ms` | 500 | association window (data time) |
| `tracklet.min_frames` | 5 | frames before the first decision |
| `gallery.topk_query` | 8 | embeddings averaged for the query |
| `gallery.max_size`, `ema_alpha` | 32, 0.3 | gallery size and update rate |
| `homography_weight` ($\lambda$) | 0.2 | weight of ground distance in the cost |
| `max_cost` | 0.40 | budget, appearance-only cells |
| `max_cost_geometric` | 0.90 | budget, cells with position evidence |
| `transit_overdue_max_cost` | 0.35 | appearance limit after $t_{\max}$ |
| `revise_after_frames` | 50 | deferred revision |
| `max_ground_dist_m`, `max_speed_m_s` | 3.0, 2.5 | geometric gate |
| `ground_time_tol_ms` | 200 | tolerance for shared timestamps |
| `global_track_ttl_ms` | 120000 | a Global track is dropped after 2 min unseen |
| `publish.position_interval_ms` | 100 | per-frame position path |

: Table 7. Main association parameters of the final configuration.

**Two modes.** *Online* is the deliverable. *Offline* runs the Hungarian algorithm in batch on all finished tracklets. It was expected to be an upper bound, but on WildTrack it was less accurate (F1 0.765 against 0.929), because geometry needs trajectories that overlap in time. Both modes are kept for comparison.

### 3.1.4. Calibration and topology

**Homographies.** The corridor floor is a checkerboard of tiles, which gave regular control points. Points were measured with a tape and written to `configs/lab/ground_points.yaml`; all three cameras share one floor coordinate system, with $x$ along the corridor. Figure 6 shows the fitted grid projected back on each view; the mean reprojection error is 1.3 cm (cam01), 0.7 cm (cam02) and 1.1 cm (cam03). The error is much larger away from the calibrated area: cam01 is accurate to about 11 cm up to 5.5 m, but lens distortion makes it wrong by up to 40 cm at 10 m. For that reason cam01 detections are used only for $x < 6$ m (a region of interest in software), and the pipeline filters ground truth through the same rule.

![Figure 6. Calibration check: the floor grid obtained from the homography (green) and the measured control points (red). Mean reprojection error 1.3 cm / 0.7 cm / 1.1 cm for cam01 / cam02 / cam03.](media/calib_grid.jpg){width=100%}

**Transit windows.** Travel times between cameras were measured on dedicated calibration recordings (people walking slowly, normally and fast), never on scored sessions, with `tools.estimate_transit` (margin 0.3, slack 2 s).

| From → to | $t_{\min}$ | $t_{\max}$ | Distance | Source |
|---|---|---|---|---|
| cam01 ↔ cam03 | 3.22 s | 19.42 s | 12.4 m | measured, n = 5 + 5 slow walks; faster calibration walks (n = 6 + 4, 3.8–6.2 s and 4.0–5.8 s) fall inside the window |
| cam02 ↔ cam03 | 3.0 s | 30.0 s | 16.4 m | placeholder (not measured) |
| cam01 ↔ cam02 | 0 | – | overlap | the cameras overlap, so there is no gap |

: Table 8. Camera topology (`configs/lab/topology.yaml`).

### 3.1.5. Data

**WildTrack.** Public, 7 overlapping cameras of 1920×1080, with annotations on a 12×36 m grid. It was used for development and layer-wise error analysis. Nothing is trained on WildTrack.

**Lab dataset.** About 7 consenting participants walk through the corridor in scripted scenarios: s1 (overlap, 1–3 people), s2 (non-overlap and return, 2–4 people), s3 (crowd of 4–7 people with occlusion), s4 (people in the same colour). The cameras have no NTP in the field, so offsets are measured against the laptop clock and the printed time on the picture is not used. Ground truth was annotated with CVAT at 5 fps (every 5th frame of 25 fps video) and converted to MOT format. Each person has an anonymous label (P01…P07).

| Group | Scenario | Sessions | Duration (s) | Overlap | Non-overlap | Return |
|---|---|---|---|---|---|---|
| Selection | s2: non-overlap and return, 2–4 people | 8 | 697 | 35 | 33 | 15 |
| Held-out | s1: overlap, 1–3 people | 1 | 96 | 8 | 0 | 3 |
| Held-out | s3: crowd, 4–7 people, occlusion | 2 | 166 | 39 | 6 | 11 |
| Held-out | s4: same-colour clothing | 1 | 148 | 10 | 6 | 1 |
| Total | | 12 | 1107 | 92 | 45 | 30 |

: Table 9. Scored sessions (handovers counted per pipeline run).

Each session was processed three times by the real DeepStream pipeline, giving 36 metadata fixtures (16,596 annotated frames, 18,645 ground-truth boxes). With three runs per session, the 36 fixtures give 240 non-trivial handovers in the held-out group and 249 in the selection group.

![Figure 7. Data workflow from recording to scoring.](fig/05-data-workflow.png){width=95%}

### 3.1.6. Evaluation protocol

**Metrics.** Cross-camera HOTA and IDF1 are computed with TrackEval on a virtual sequence that concatenates all cameras (image-box protocol, IoU 0.5, annotated frames only):

$$\mathrm{HOTA} = \frac{1}{|\mathcal A|}\sum_{\alpha \in \mathcal A}\sqrt{\mathrm{DetA}_\alpha \cdot \mathrm{AssA}_\alpha}, \qquad \mathrm{IDF1} = \frac{2\,\mathrm{IDTP}}{2\,\mathrm{IDTP} + \mathrm{IDFP} + \mathrm{IDFN}} .$$

Because HOTA mixes all cameras, we also report **handover accuracy** per pair type $k$. Each ground-truth camera transition is *correct*, *split* (same person, two IDs) or *wrong* (merged with another person):

$$\mathrm{Acc}_k = \frac{n^{\text{correct}}_k}{n^{\text{correct}}_k + n^{\text{split}}_k + n^{\text{wrong}}_k},$$

with a 95% Wilson confidence interval.

**Strict scoring of revisions.** When a decision is revised, the frames already shown under the provisional ID are scored with that ID, as a dashboard viewer saw them.

**Latency.** "Under 1 s" means that the 95th percentile of both quantities is below 1 s, measured from frame arrival in DeepStream to publication on `mct:global`: (i) per-frame latency for people who already have a Global ID, and (ii) the time from the first frame of a tracklet to its first Global ID. Camera, network and browser delays are not included.

**Leakage-free parameter selection.** The same people appear in every session, so nothing is learned from embeddings and nothing is fine-tuned. Only geometry (the foot model) is fitted, and configuration keys are chosen from a fixed candidate list $\Theta$ by leave-one-session-out cross-validation on the 8 selection sessions $\mathcal S$ (Figure 8):

$$\hat\theta_{-s} = \arg\max_{\theta\in\Theta,\; p_{95}(\theta) < 1\,\mathrm{s}} \frac{1}{|\mathcal S|-1}\sum_{s'\neq s}\mathrm{HOTA}(\theta; s'), \qquad \mathrm{Score}_{\mathrm{LOSO}} = \frac{1}{|\mathcal S|}\sum_{s\in\mathcal S}\mathrm{HOTA}(\hat\theta_{-s}; s).$$

The final configuration is selected once on all 8 sessions and scored on the held-out group without changes afterwards.

![Figure 8. Evaluation protocol.](fig/06-evaluation-protocol.png){width=70%}

### 3.1.7. Dashboard

The dashboard (FastAPI with WebSocket) shows the floor plane with the coverage polygon of each camera, the tracks as they move, the list of people currently tracked with the cameras that see them, and a lookup of the full path of one Global ID (Figure 9). It reads only from `mct:global` and SQLite, so it runs on any machine.

![Figure 9. Dashboard replaying session s2_1 at t = 30 s. Left: floor plane with the coverage of the three cameras (tracks are drawn as short trails). Right: people currently tracked with their cameras, and a lookup of the path of one Global ID. The interface text is in Vietnamese.](media/dashboard_s2_1_t30.jpg){width=100%}

### 3.1.8. Software quality and reproducibility

- The code that must not need a GPU (`src/common`, `src/mct`, `src/dashboard`, `src/tools`, `eval`) is checked by an automatic test that fails if any of it imports `pyds`, `gi`, TensorRT or CUDA.
- 965 tests pass (5 skipped) on Python 3.10, the version of the DeepStream 7.1 container; `ruff check` and `ruff format --check` are clean. GitHub Actions runs the tests, the linter and a Docker image build on every push.
- The engine, dashboard and Redis are packaged with Docker Compose (restart on failure, health check on the dashboard). One command starts a demonstration that needs no GPU and no camera.
- Every experiment is a deterministic replay of a recorded fixture, so the numbers in this report can be recomputed on a laptop. The tools are `tools.replay_metadata`, `eval.run_lab_eval` and `eval.eval_handover`.
- A work log records every session: decisions, rejected options, and measurements with their configuration.

## 3.2. Generating multiple solutions

Alternatives were generated at four levels. For each, the variable that changed and the result are listed.

### 3.2.1. Where the error comes from (WildTrack)

Before tuning anything, the error of each layer was measured by replacing that layer with ground truth (image-box protocol, 400 frames, real pipeline, 3 runs; Figure 10).

![Figure 10. WildTrack HOTA when layers are replaced by ground truth. A: real pipeline. C: ground-truth boxes with NvDCF ids. B: ground-truth boxes and ids. LC and LB: perfect linking on C and B.](fig/c01_wildtrack_layers.png){width=88%}

Subtracting the steps gives the loss budget of Figure 11: the detector accounts for about 51 HOTA points, the NvDCF tracker for about 12, and the association module for about 11. This is the evidence for the principle adopted in the project: *separate the error by layer before optimising any layer*. For many sessions the association module was tuned although most of the loss lay in its input.

![Figure 11. Approximate loss budget on WildTrack (HOTA points out of 100). The split between tracker and association depends on the order of replacement (50–56% for the tracker), so the numbers are indicative.](fig/c02_error_budget.png){width=88%}

### 3.2.2. Detector

| Configuration | HOTA (image boxes) | HOTA (ground plane) | Speed per stream (RTX A4000) |
|---|---|---|---|
| YOLO11s 640 + NvDCF + association (chosen) | 15.79 ± 0.47 | 31.1 ± 0.8 | 106 FPS |
| PeopleNet Transformer v1.1 | 13.87 ± 0.33 | 28.4 ± 1.1 | 25 FPS |
| PeopleNet Transformer v2 | lower | – | 9 FPS |
| Ground-truth boxes and IDs, same engine (oracle) | – | 63.8 | – |

: Table 10. Detector comparison on WildTrack (400 frames, 3 runs, multi-stream pipeline). Ground-plane protocol: in-grid, T = 1 m.

PeopleNet Transformer finds more people, but 84% of its additional false positives lie outside the annotated grid, and these ghost tracks also damage association. A ground-plane region of interest did not rescue it (28.4 → 28.0, against 31.1 → 32.5 for YOLO). YOLO26s showed no detector-level gain on CPU: recall 0.552 against 0.572, precision in the grid 0.734 against 0.741. YOLO11s 640 was kept.

```{=latex}
\newpage
```

### 3.2.3. Association window

The window length trades accuracy against latency (Figure 12, Table 11). Each variant changes one key of the final configuration. The rule was "highest HOTA on the selection group among variants whose p95 time to ID is below 1 s".

![Figure 12. Window length: accuracy against time to first Global ID (selection group). w1000 has the highest HOTA but is the only variant above 1 s, so it is rejected.](fig/c08_window_tradeoff.png){width=70%}

| Variant | HOTA (sel.) | IDF1 | Handover | p95 time to ID | Within 1 s |
|---|---|---|---|---|---|
| `window_ms` 250 | 68.3 | 73.9 | 68% | 440 ms | 98.5% |
| **`window_ms` 500 (chosen)** | **73.0** | 80.5 | 76% | 679 ms | 98.3% |
| `window_ms` 1000 | 75.3 | 85.0 | 81% | 1120 ms (rejected) | 87.4% |
| `min_frames` 3 | 70.6 | 76.7 | 71% | 599 ms | 98.4% |
| `min_frames` 10 | 68.7 | 75.5 | 74% | 879 ms | 98.7% |

: Table 11. Window and minimum-frame sweep on the baseline configuration (before foot model and revision; 12 sessions × 3 runs, real pipeline). The scores are in-sample for fixed configurations, so they are not comparable with the LOSO scores of Table 12.

### 3.2.4. Association components

Table 12 and Figure 13 give the cumulative ablation on the selection group, with leave-one-session-out. Each row adds one change to the previous row.

| Configuration | HOTA | AssA | IDF1 | Overlap | Non-ovl. | Return | Total [95% CI] |
|---|---|---|---|---|---|---|---|
| Baseline | 69.9 | – | – | 79% | – | – | 70% |
| + head-plane foot model | 71.5 | 62.0 | 78.8 | 91% | 65% | 53% | 74% [68–79] |
| + soft transit window | 71.8 | 62.6 | 79.2 | 92% | 68% | 53% | 76% [70–80] |
| + deferred revision (N = 50) | **79.5** | **75.8** | **90.4** | **94%** | **80%** | **58%** | **82% [77–86]** |

: Table 12. LOSO on 8 selection sessions × 3 runs. Handover counts pooled over folds.

![Figure 13. Cumulative ablation on the selection group.](fig/c03_loso_ablation.png){width=88%}

Deferred revision is the largest single gain (+7.7 HOTA), and wrong merges did not increase (18 to 15).

**Rejected variants.**

- *Embedding quality filter* (drop occluded or border crops): no effect on any metric. Occluded crops already have low detector confidence and fall outside the top-8, and border crops are often the nearest, most informative views.
- *Evidence time budget* (`evidence_max_gap_ms`): better on the selection group but −7 HOTA on the held-out group.
- *Entry zones*: return accuracy fell from 53% to 40%.
- *End-to-start position comparison*: worse on WildTrack.
- *Offline batch association as the main mode*: not real time, and not better on WildTrack.

## 3.3. Selected/Optimal solution

The selected system is the online association of Section 3.1.3 (head-plane foot model, soft transit window and a single deferred revision at 50 frames) behind the unmodified YOLO11s + NvDCF + OSNet pipeline. It is operated as follows.

1. Start Redis and the engine (`make up`). Start the DeepStream pipeline on the GPU machine with the camera list in `configs/pipeline/streams.yaml`.
2. The pipeline publishes per-frame metadata. The engine publishes Global IDs and writes SQLite.
3. Open the web dashboard to see the camera layout, the coverage of each camera on the floor plane and the current Global IDs, or query the history of one Global ID.
4. For offline evaluation, replay a recorded fixture with `tools.replay_metadata` and score it with `eval.run_lab_eval`.

# 4. EVALUATION AND RECOMMENDATION

## 4.1. Verification

All lab numbers come from the real DeepStream pipeline (YOLO11s 640, NvDCF, OSNet x1.0 MSMT17, DeepStream 7.1, three 1080p streams, RTX A4000), three runs per session.

### 4.1.1. Streams and throughput

The pipeline processed 3 lab streams at 25 fps at about 176 FPS per stream with about 1.2 GB VRAM, well above 15 FPS. In the 7-camera WildTrack runs the pipeline measured 106 FPS per stream. *Result: target met for 3 streams. Four simultaneous live cameras were not tested because only three cameras were available.*

### 4.1.2. Latency

| Measurement | p50 | p95 | Target |
|---|---|---|---|
| Per-frame latency (people with a Global ID) | – | about 205 ms | < 1 s: met |
| Time to Global ID, fixture clock, 8 selection sessions | 439 ms | 679 ms | < 1 s: met |
| Time to Global ID, real clock, all 12 sessions | – | 888 ms | < 1 s: met |
| Same, excluding the first 3 s of start-up | – | 762 ms | – |
| Real clock, 8 selection sessions, foot model, including start-up | – | 1003 ms | borderline |

: Table 13. Latency.

The one value above 1 s includes pipeline start-up: people already visible in the first frame wait for the first inference (37 of 51 samples above 1 s were of this kind). Cameras running continuously meet this only once, when the system is switched on. The data-time p95 shows no tail (680 ms; 98.4% of samples below 1 s).

### 4.1.3. Qualitative results: correct handovers

The three handover types are shown on session s2_1. In all three the engine keeps the same ID, and the decision cost is logged by the engine.

**Overlapping handover (Figure 14).** P01 stands in the overlap of cam01 and cam02 and has ID 1 in both. The cam02 tracklet joined ID 1 with a cost of 0.270 (appearance plus $0.2 \times$ ground distance); the next candidate cost 0.667.

![Figure 14. Overlapping handover: ID 1 in cam01 and cam02 (s2_1, run 1, frame 650).](media/ok_overlap.jpg){width=100%}

**Non-overlapping handover (Figure 15).** P01 leaves cam01 at frame 765 and appears in cam03 at frame 950, after a blind gap of 6.8 s, still as ID 1. At entry, ID 1 cost 0.163 (below the 0.40 budget and inside the transit window) and the other candidate (P02) cost 0.461. The revision confirmed it (0.187).

![Figure 15. Non-overlapping handover: cam01 frame 765 to cam03 frame 950, ID 1 kept.](media/ok_non_overlap.jpg){width=100%}

**Return to the same camera (Figure 16).** P01 leaves cam03 and comes back 17.2 s later, again as ID 1. The decision on re-entry (frame 1507) cost 0.424, below the budget of 0.90 for cells with position evidence; at 57 frames the revision confirmed it (0.131).

![Figure 16. Return: cam03 frame 1030 and again at frame 1520 after 17.2 s, ID 1 kept.](media/ok_return.jpg){width=100%}

### 4.1.4. Comparison with baselines

Two association baselines from the literature were implemented in the same code base (`src/mct/baselines.py`) and run on the same tracklets, so the only difference is the association step:

- *Online, appearance only* (Gaikwad and Karmakar): active and sleeping Global tracks, cosine plus Hungarian per camera with a single threshold; no homography, no transit window, no revision.
- *Offline hierarchical clustering* (Szűcs et al.): average-linkage clustering after the session; same-camera overlap is forbidden and a non-overlapping merge needs a tracklet pair inside the transit window.

The threshold of each baseline was selected by the same LOSO procedure on the same grid (online 0.45, offline 0.35 in all 8 folds). The linking ceiling LC assigns every real tracklet to its ground-truth person; it bounds any association method on the same detector and tracker.

| Method | HOTA | IDF1 | Handover, total [95% CI] | p95 time to ID |
|---|---|---|---|---|
| *Selection group (LOSO, 249 handovers)* | | | | |
| Online, appearance only | 63.9 | 72.9 | 59% [52–65] | 679 ms |
| Offline hierarchical clustering | 81.2 | 93.6 | 89% [85–92] | after session end |
| **Proposed system (online)** | **79.5** | **90.4** | **82% [77–86]** | **679 ms** |
| Linking ceiling (LC) | 82.5 | 95.4 | 95% [92–97] | – |
| *Held-out group (240 handovers)* | | | | |
| Online, appearance only | 45.6 | 47.0 | 30% [25–36] | 679 ms |
| Offline hierarchical clustering | 70.9 | 79.2 | 70% [64–75] | after session end |
| **Proposed system (online)** | **61.2** | **67.2** | **57% [50–63]** | **680 ms** |
| Linking ceiling (LC) | 75.2 | 88.3 | 75% [69–80] | – |

: Table 14. Comparison with baselines (all rows use the same real-pipeline fixtures).

![Figure 17. HOTA and IDF1 of the four methods on both groups.](fig/c05_baselines.png){width=95%}

Within the online class the system beats the appearance-only baseline by 15.6 HOTA on both groups. Offline clustering is higher because it sees the whole session before deciding (it almost never merges two people wrongly: 3 wrong merges against 15 for the proposed system on the selection group), but it cannot publish IDs in real time, so it serves as a reference for the latency trade-off and not as a like-for-like competitor. On the selection group the system is 3.0 HOTA below the ceiling; on the held-out group the gap grows to 14.0, and the loss is in online association in crowds and similar clothing, conditions that the selection group does not contain.

![Figure 18. Handover accuracy by pair type for the four methods.](fig/c06_handover_methods.png){width=95%}

### 4.1.5. Held-out group

Table 15 shows the held-out group with the same configuration steps as the ablation. The last row was run once after the configuration was approved. The group had been inspected in earlier sessions (seven times in total), so this is a repeated check and not a first blind test.

| Configuration | HOTA | AssA | IDF1 | Overlap | Non-ovl. | Return | Total [95% CI] |
|---|---|---|---|---|---|---|---|
| c0 (baseline) | 53.4 | 36.6 | 55.7 | 32% | 44% | 67% | 39% [33–45] |
| + foot model | 53.0 | 36.0 | 56.0 | 42% | 53% | 72% | 48% [42–55] |
| + soft window + revision | **61.2** | **47.6** | **67.2** | **54%** | 33% | **92%** | **57% [50–63]** |

: Table 15. Held-out group (s1_1, s3_1, s3_2, s4_1) × 3 runs.

![Figure 19. Held-out handover accuracy by pair type.](fig/c04_heldout_handover.png){width=88%}

HOTA (+8.2), IDF1 (+11.2), overlap and return handovers improve. **Non-overlapping handovers drop from 53% to 33%** ($n = 36$), opposite to the selection group, and wrong merges rise slightly (54 to 57). This could not be reproduced on any selection session, which points at conditions present only in the held-out scenarios. Per session (Figure 20), the proposed system is close to the ceiling in the easy overlap session (74.4 against 81.9) and furthest from it in the two crowd sessions (54.4 and 54.0 against 78.4 and 66.2).

![Figure 20. HOTA per held-out session.](fig/c07_heldout_sessions.png){width=88%}

### 4.1.6. Failure analysis

The three failures below are logged cases, with the engine cost of the wrong and the right candidate.

**Provisional ID that corrects itself (Figure 21, s2_1b).** P02 enters cam03 2.3 s after P01 left it and receives P01's ID 3 (cost 0.280, against 0.389 for the right ID 1). After 54 frames the revision moves it to ID 1 (cost 0.269). The wrong ID was visible for 2.1 s, and strict scoring still counts one wrong merge. Without deferred revision this error would have remained.

![Figure 21. Provisional-ID error corrected by the revision: cam03 frame 1180 (wrong ID 3) and frame 1235 (corrected to ID 1).](media/fail_provisional.jpg){width=100%}

**Crowd (Figure 22, s3_1, frame 800).** Four people stand in the overlap of cam01 and cam02. P01 is correct (ID 1 in both views). P05 in cam02 receives ID 7, which is P02's ID in cam01 (cost 0.486 under the 0.90 budget; the right ID 2 cost 1.21). P02 then loses its best candidate to P05 and receives a new ID 9, and P07 splits into IDs 6 and 8. The revision cannot help: everyone stands so close on the floor that position does not separate them. At frame 395 the engine is correct for all four people; the swap happens later, when the group returns to the overlap.

![Figure 22. Crowd failure: IDs swap between people standing close together in the overlap (s3_1, frame 800).](media/fail_crowd.jpg){width=100%}

**Same-colour clothing (Figure 23, s4_1, run 3).** P01 leaves cam01 and enters cam03 7.4 s later. The right ID 1 costs 0.402, just above the 0.40 budget; P02's ID 3 (last seen in cam03) is accepted at 0.413 because the cell has position evidence and a 0.90 budget. The cause was verified from the embeddings: the mean cross-camera cosine between P01 and P02 is 0.84 in s4_1, against 0.67–0.68 in s2_1 and s2_3b, while the same person scores 0.96. The revision after 58 frames corrects it (ID 1, cost 0.042), but the wrong ID was shown for 2.3 s.

![Figure 23. Same-colour failure: cam01 frame 2230 and cam03 frame 2460 (s4_1, run 3), wrong ID 3 for P01 before the revision.](media/fail_samecolor.jpg){width=100%}

Other non-overlapping failures in the held-out group: in s3_1 two people leave cam01 1.6 s apart and enter cam03 together at frame 1320, so P02 takes P01's ID and P01 receives another one (in all 3 runs); in s3_2 one cam02 to cam03 handover is merged with another person.

### 4.1.7. Robustness: weak hardware and process failure

**Weak hardware.** The pipeline was run on a Tesla T4, the cheapest data-centre GPU on the rental market (driver 560.35.03, DeepStream 7.1, same models, three 1080p streams of session s2_1). It reached about 108 FPS per stream with a per-frame p95 latency of 205 ms, the same as the RTX A4000. Resources were then taken away one at a time: VRAM with a CUDA allocation that holds memory, RAM with a locked allocation, and CPU with a quota (`cpulimit`) on the DeepStream process. Each case was run three times.

| Resource left | Result | Exit code | Throughput / latency | Accuracy |
|---|---|---|---|---|
| VRAM 1200 MiB | runs (3/3) | 0 | 109.8 FPS/stream, p95 205 ms | HOTA 86.1, 27/27 |
| VRAM 1000 MiB | fails (3/3): tracker Re-ID out of memory | 1 | – | – |
| VRAM 600 MiB | hangs, GPU at 0%, no error (3/3) | 2 (watchdog) | – | – |
| RAM 1 GB | runs (3/3) | 0 | 109.5 FPS/stream, p95 205 ms | HOTA 86.2, 27/27 |
| RAM 512 MiB | killed by the operating system (3/3) | 137 | – | – |
| CPU quota 1 core | runs (3/3) | 0 | 64.6 FPS/stream, p95 208 ms | HOTA 86.2, 27/27 |
| CPU quota 0.5 core | runs, degraded (3/3) | 0 | 32.8 FPS/stream, p95 465 ms; time to ID > 1 s | HOTA 86.2, 27/27 |
| VRAM 1200 MiB + RAM 1 GB + 2 cores | runs (3/3) | 0 | 108.8 FPS/stream, p95 206 ms | HOTA 86.1, 27/27 |

: Table 16. Resource limits on a Tesla T4 (session s2_1, 3 streams, 3 runs per case).

The system therefore needs about 1.2 GB of free VRAM, 1 GB of free RAM and one CPU core for three streams. Accuracy does not change in any case that runs. The silent hang at 600 MiB was the most dangerous failure, because the process neither progressed nor exited. A frame watchdog was added: the pipeline now exits with code 1 on a GStreamer error, 2 when no frame arrives within a time limit, and 3 when no frame ever reached the probe, so a supervisor can restart it. The CPU quota limited only the DeepStream process, not the association engine.

**Overload.** When the association engine falls behind, an optional mode drops the *oldest* frames from the live path (lag measured with the Redis clock) while SQLite keeps every frame. With the engine pinned to about 5% of one core, per-frame p95 fell from 4.1 s to 0.25 s at a cost of about 8 HOTA. Leaky queues inside the GStreamer pipeline were also tried under real GPU contention (four competing TensorRT processes). They dropped no frame, because with file sources back-pressure slows the decoder instead of queuing frames, so they stay disabled. They were not tested with live RTSP sources.

**Engine crash.** Frames are acknowledged in Redis only after the engine has taken them, so a crash loses no frame. The state held in memory (gallery, open tracklets) was lost, however, and everyone in view received a new Global ID after a restart. The engine now *warm-starts*. Because it is deterministic, on restart it replays from Redis every entry it had consumed since it first started on the database, with the ID counters reset to that point and without re-publishing. The engine was killed with SIGKILL at 25%, 50% and 75% of session s2_1 and restarted immediately:

| Case | HOTA | IDF1 | Global IDs | Handover |
|---|---|---|---|---|
| No crash | 86.11 | 97.72 | 3 | 9/9 |
| Crash, before warm start (25 / 50 / 75%) | 66.2 / 62.4 / 66.3 | 66.7 / 59.3 / 69.1 | 6 | 7/9, 8/9, 9/9 |
| Crash, with warm start (25 / 50 / 75%) | 86.11 | 97.72 | 3 | 9/9 |

: Table 17. Engine killed during session s2_1 (real-pipeline fixture, one run per crash point).

With warm start, the database is identical row for row to the uninterrupted run, and the replay takes under one second. The limit is the Redis stream length: the replay needs the history since the engine first started (about 22 minutes for three streams at the default length). A longer continuous deployment would need periodic checkpoints. Camera disconnection and a Redis crash were not tested.

### 4.1.8. Summary of verification

| Requirement | Result | Verdict |
|---|---|---|
| 3–4 streams | 3 live lab streams; WildTrack run with 7 cameras | met (3); 4 live not tested |
| ≥ 15 FPS per stream | about 176 FPS (3 streams), 106 FPS (7 streams) | met |
| Per-frame latency p95 < 1 s | about 205 ms | met |
| Time to Global ID p95 < 1 s | 679 ms (data time), 888 ms (real clock) | met; 1003 ms including start-up on one subset |
| Pretrained models, no test-data training | no fine-tuning | met |
| Overlapping and non-overlapping pairs | 94% / 80% (selection), 54% / 33% (held-out) | met in sparse scenes; weak in crowds |
| Runs on modest hardware | T4: 108 FPS/stream; needs ~1.2 GB VRAM, 1 GB RAM, 1 core | met |
| Recovers from an engine crash | no frame lost; identical output after warm start | met (within stream history) |

: Table 18. Verification summary.

## 4.2. Evaluation - Cost/Benefit Analysis/Risk Review

**Primary criteria** (project fails without them): real-time operation under 1 s, mixed overlapping/non-overlapping topology, no training on test data. All three are met.

**Secondary criteria**: identity accuracy under hard conditions, four live streams, an edge deployment. Accuracy is good in sparse scenes (82% handover) and weak in crowded or same-colour scenes (57%). Four live streams and an edge device (Jetson) were not tested.

**Strengths.**

- The association module runs without a GPU and replays deterministically, so every number can be reproduced.
- The parameter-selection protocol avoids leakage, and negative results are recorded.
- The per-type handover metric shows where the system fails, which HOTA alone hides.
- The deferred revision recovers most first-decision errors at no latency cost.

**Weaknesses.**

- Non-overlapping handover on the held-out group is 33% (12 of 36). The failures are two people entering a camera together (s3_1) and same-colour clothing (s4_1).
- Only about 7 people appear in all sessions, so generalisation of appearance to unseen people was not measured separately.
- The held-out group has been viewed seven times, so its numbers are a repeated check and not a first blind test.
- The cam02–cam03 transit window is a placeholder.
- Homography error reaches about 0.7 m far from the cameras, comparable to the distance between two people walking side by side.

**Cost/benefit.** The hardware cost is three low-cost IP cameras and one GPU machine. The GPU was rented only for pipeline runs: one 12-session run cost about USD 0.4–0.7, so the full experimental programme cost a few US dollars of rented GPU time (exact total in Appendix 1). The module is open-source and uses no paid software. Compared with commercial multi-camera systems, this is a very low cost, at the price of lower accuracy in hard scenes.

**Risks.**

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Rented GPU is faulty (NVDEC broken, thermal throttling) | Medium | Lost time and money | Run a 30-second decode check first; check clocks under load |
| Camera clocks drift | High (no NTP in the field) | Wrong transit constraint | Measure offsets against the laptop clock; calibrate windows separately |
| Privacy breach | Low | High | Data stays local and git-ignored; blur faces before publishing |
| Overfitting to the lab people | Medium | Over-optimistic result | Leave-one-session-out; no learned appearance; held-out group |
| Silent configuration failure in DeepStream | Medium | No usable data without an error | Refutable experiments; config tests (`tests/test_pipeline_configs.py`) |
| GPU memory exhausted, pipeline hangs | Low on a dedicated GPU | Tracking stops without an error | Frame watchdog exits with a non-zero code; keep ≥ 1.2 GB VRAM free (Table 16) |
| Engine process crashes | Low | Identities split after restart | Ack after processing; warm start from the Redis stream (Table 17) |

: Table 19. Risk review.

## 4.3. Recommendation

1. Record new sessions, ideally with more people and with people who are not in the earlier sessions, to obtain a first-time blind test.
2. Diagnose returns to the same camera (58% on the selection group).
3. Handle simultaneous entries and same-colour clothing, for example by delaying the decision when two candidates are close in cost, or by adding a second cue such as height or gait.
4. Measure the cam02–cam03 window and re-measure wall-clock latency on the GPU with the final configuration.
5. Optionally port the pipeline to an edge device (Jetson) and test four live streams.
6. Test camera disconnection and live RTSP sources under GPU overload; add periodic engine checkpoints for deployments longer than the Redis stream history.

# 5. REFLECTION

## 5.1. Earlier course work

[TODO: list the courses and topics actually used, for example: Linear Algebra (homography, SVD), Probability and Statistics (confidence intervals), Computer Vision and Image Processing, Machine Learning / Deep Learning (CNN, re-ID embeddings), Data Structures and Algorithms (Hungarian assignment), Computer Networks (RTSP, streaming), Databases (SQLite), Software Engineering (testing, Git). Check against the student's transcript.]

## 5.2. Complex engineering problems

The project shows the following characteristics.

- **Having no obvious solution.** Linking identities across non-overlapping cameras in real time has no standard solution. Section 3.2 lists the variants that were tried and rejected.
- **Involving wide-ranging or conflicting technical issues.** Latency conflicts with accuracy (a decision after 0.4 s is less reliable than one after 2 s; deferred revision in Section 3.1.3, window sweep in Table 11). Real-time operation conflicts with the benefit of seeing the whole session (online against offline, Table 14).
- **Including many component parts or sub-problems.** Detection, tracking, re-identification, geometry, topology, storage and dashboard, each with its own failure modes (Section 3.1).
- **Having significant consequences in a range of contexts.** Tracking people across cameras raises privacy questions (Section 5.3).

## 5.3. Design Engineering

**Privacy and safety.** The recordings show real people. Participants gave written consent, the consent form prohibits uploading raw video or trajectories to cloud or GitHub, and the repository ignores `data/` and the ground-truth folders. Faces are blurred in anything published (all photographs in this report are blurred). Video shown only inside the defence session was approved to be unblurred, and a blurred version is always kept in parallel.

**Social and ethical.** Re-identification across cameras can be used for surveillance. The system stores Global IDs and positions only, not names, and the dataset has no labels beyond anonymous person numbers.

**Economic.** Pretrained models, low-cost IP cameras and rented hourly GPUs keep the cost low (Section 4.2).

**Environmental.** Rented GPU time was kept short, and all experiments other than the pipeline runs run on a laptop CPU.

## 5.4. Potential impacts

- **Global/economic:** multi-camera tracking supports retail analytics, building management and safety monitoring without a dedicated vendor system.
- **Societal:** the same technology can be misused for mass tracking. Deployment would need a legal basis, notice to the people recorded, and retention limits (the engine already drops a Global track after 2 minutes unseen).
- **Environmental:** computing is moderate; the system runs at about 1.2 GB VRAM on a mid-range GPU.

## 5.5. General reflection

*Challenges and lessons.*

1. **Measure each layer before tuning any layer.** We spent many sessions tuning the association module before measuring that most of the loss was in the input (Figure 11). Separating detector, single-camera tracker and association errors early would have saved time.
2. **Upper-bound numbers can mislead.** Association results on ideal single-camera tracks (F1 0.752) were four times higher than on the real pipeline (0.170). Every number must state its input.
3. **The "obvious" direction can be wrong.** Offline association, thought to be an upper bound, was worse than online on WildTrack.
4. **Hardware is unreliable.** Two out of three rented machines had a broken video decoder, and one throttled to a fifth of its speed. A 30-second check at the start of each rental avoids most of the loss.
5. **Silent failures need refutable tests.** Several configuration mistakes produced no error. An experiment that can prove a parameter has no effect is more useful than the absence of a warning.
6. **Do not tune on the test set.** The held-out group was seen seven times, so its result is only a repeated check. New test data would be needed for a true blind test.

# 6. ACKNOWLEDGEMENT

[TODO: write in the student's own words. Suggested points: thanks to the supervisor [name] for guidance; to the lab for equipment and recording space; to the participants who consented to be recorded; to the WildTrack, TrackEval, DeepStream-Yolo and torchreid projects whose open-source work this project builds on.]

# REFERENCES

[TODO: build the final list in Zotero and format it in the required style. The works used in this report are listed below.]

1. L. Chavdarova et al., "WILDTRACK: A multi-camera HD dataset for dense unscripted pedestrian detection," CVPR, 2018.
2. J. Luiten et al., "HOTA: A higher order metric for evaluating multi-object tracking," IJCV, 2021 (TrackEval).
3. K. Zhou et al., "Omni-scale feature learning for person re-identification," ICCV, 2019 (OSNet; torchreid).
4. G. Jocher and J. Qiu, "Ultralytics YOLO11," 2024.
5. NVIDIA, "DeepStream SDK 7.1 documentation" and "NvMultiObjectTracker (NvDCF)," NVIDIA Developer.
6. NVIDIA, "MV3DT: multi-view 3D tracking in DeepStream," arXiv:2606.13127.
7. V. Gaikwad and S. Karmakar, "Online multi-camera tracking by appearance-based association," 2021; as used in the baseline of Specker and Beyerer, EUSIPCO 2022.
8. L. Szűcs et al., "Multi-camera multi-object tracking by hierarchical clustering," 2023 (`regob/vehicle_mtmc`).
9. H. W. Kuhn, "The Hungarian method for the assignment problem," Naval Research Logistics Quarterly, 1955.
10. E. B. Wilson, "Probable inference, the law of succession, and statistical inference," JASA, 1927.
11. H. Schulzrinne et al., "Real Time Streaming Protocol (RTSP)," RFC 2326, 1998.
12. R. Hartley and A. Zisserman, *Multiple View Geometry in Computer Vision*, 2nd ed., 2004.

# APPENDICES

Appendix 1 – Finance report. Appendix 2 – Standards. Appendix 3 – Assignment and timelines. Appendix 4 – Supporting materials.

# APPENDIX 1 – FINANCE REPORT

**Component choice.** The cost-driving choices were the cameras, the GPU and the software.

| Specification | Tiandy TC-C131N (used) | Alternative: phone as RTSP camera |
|---|---|---|
| Resolution | 3 MP, 4 mm lens | Phone dependent |
| Stream | RTSP, stable frame rate | RTSP over app, higher latency and jitter |
| Clock | Recorded on the laptop clock | Unsynchronised |
| Suitability | Overlap pair needing accurate homography | Not suitable for overlap pairs |
| Price | [TODO: unit price] | Owned |

: Table A1. Camera options.

| GPU option | Cost | Note |
|---|---|---|
| Rented RTX A4000 (Vast.ai) | about USD 0.088 per hour | Used; each lab run about USD 0.4–0.7 |
| Owned GPU workstation | [TODO] | Not purchased |

: Table A2. GPU options.

**Expenditure.**

| Item | Quantity | Cost |
|---|---|---|
| 3 IP cameras | 3 | [TODO] |
| Laptop for recording | 1 (existing) | USD 0 |
| Rented GPU, all sessions | [TODO: total hours] | [TODO: total, from the Vast.ai billing page] |
| Software | – | USD 0 (open source / free NVIDIA SDK) |

: Table A3. Expenditure. Known from the work log: one 12-session run cost about USD 0.69 (including two failed attempts), another about USD 0.37.

# APPENDIX 2 – STANDARDS

| Standard / specification | Use in the project |
|---|---|
| RTSP, RFC 2326 | Camera streaming and recording |
| H.264 / ISO/IEC 14496-10 | Video encoding of the camera streams (decoded by NVDEC) |
| MOT Challenge format | Ground truth and prediction files for TrackEval |
| ONNX | Model exchange format for YOLO11s and OSNet before TensorRT |
| Python 3.10 | Target language version of the DeepStream 7.1 container |
| MessagePack | Wire format of the messages on Redis Streams |

No national or international standard governs multi-camera tracking accuracy. For privacy, the project follows the written consent form signed by participants. [TODO: add the Vietnamese personal-data regulation that applies, after confirming it with the supervisor.]

# APPENDIX 3 – ASSIGNMENT AND TIMELINES

## Assignment

| Member | Responsibilities |
|---|---|
| [TODO: student name] | [TODO: fill in; the repository shows one author] |

## Timelines

The work followed the milestones of the proposal. [TODO: insert the Gantt chart with real dates from `docs/worklog/README.md`.]

| Milestone | Content |
|---|---|
| M0 | Repository skeleton, message schema, Redis wrapper, replay tool, synthetic fixtures |
| M1–M3 | DeepStream pipeline, YOLO11s detector, OSNet re-ID, recorded real fixtures |
| M4 | Cross-camera association module (main contribution) |
| M5 | SQLite store and real-time dashboard |
| M6 | Self-recorded dataset, CVAT annotation, TrackEval, parameter selection |
| M7 | Report and defence |

# APPENDIX 4 – SUPPORTING MATERIALS

- Source code: repository `multicam-tracking-deepstream` (`src/mct/` is the association module).
- Work log: `docs/worklog/` (one file per session: decisions, rejected options, measurements).
- Full result tables: `docs/report/defense_numbers.md`.
- Comprehensive summary report in LaTeX: `docs/report/summary.tex`.
- Defence slides: `defense_en.pptx` (kept outside git, contains images of people).
- Recordings, ground truth and trajectories of the participants are **not** included, in line with the consent form.

**How to reproduce a number.**

```text
# replay a recorded fixture through the engine and score it (CPU only)
python -m tools.replay_metadata <fixture.jsonl> ...
python -m eval.run_lab_eval --session s2_1 ...
python -m eval.eval_handover ...          # handover accuracy, Wilson 95% CI
```

The exact commands, fixtures and configuration of each table are given in `docs/report/defense_numbers.md` and in the work-log session named there.
