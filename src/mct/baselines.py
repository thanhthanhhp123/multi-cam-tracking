"""Two association baselines from the literature, run on the SAME tracklets and embeddings.

Only the association step changes: `build_engine` swaps the `Associator` for one of these when
the config has a `baseline:` block, so the tracklet builder, ROI filter, SQLite store and the
whole scoring chain (`eval.run_lab_eval`, `eval.loso_eval`) stay identical to the system.

    baseline:
      method: online_appearance | offline_hac
      max_cost: 0.4        # the ONE threshold, on 1 - cosine

**`online_appearance`** — the appearance-only online tracker of Gaikwad & Karmakar (2021), as
used as the baseline in Specker & Beyerer (EUSIPCO 2022). A global track is *active* while one
of its tracklets is still live and *sleeping* once all have ended. A new tracklet is decided
ONCE, when it first reaches the engine: Hungarian per camera on `1 - cosine` against every
sleeping track and every track active in ANOTHER camera, accept below `max_cost`, otherwise a
new ID. No homography, no transit window, no revision, no same-camera stitching rule. The only
constraint is the one any tracker needs: a track that has a tracklet in this camera overlapping
the new one in time cannot be the same person. (Including tracks active in another camera is a
generous reading: with sleeping tracks only, every overlapping-camera handover would fail.)

**`offline_hac`** — the offline hierarchical clustering of Szűcs et al. (2023),
`regob/vehicle_mtmc` `mtmc/mtmc_clustering.py`. Waits for the end of the session, then:
one cluster per tracklet; greedy best-first merging (heap, stale entries skipped) on
AVERAGE-linkage cosine similarity over all cross pairs; stop when the best pair is below
`1 - max_cost` (their `MIN_SIM`). A merge is forbidden when any cross pair is in the same
camera and overlaps in time, and needs at least one cross pair compatible with the topology
(existential, as in their `any_compatible`): same camera without overlap, an overlapping
camera pair, or `t2_start <= t1_end + max_ms and t1_end + min_ms <= t2_end` in one direction.
Differences from the original, both forced by people instead of cars: their rule allows at most
one tracklet per camera per cluster (cars do not come back); here only time-overlapping
tracklets of one camera are exclusive, so returns and tracker fragments can merge. Their
tracklet feature is the box-area-weighted mean; ours does not keep box areas per embedding, so
both baselines use the plain mean of the embeddings the tracklet keeps (`max_embeddings`).
"""

from __future__ import annotations

import heapq
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from common.schema import l2_normalize
from mct.affinity import costs_for_hungarian
from mct.associator import Assignment, AssociatorStats
from mct.topology import Topology
from mct.tracklet import Tracklet

METHODS = ("online_appearance", "offline_hac")


def tracklet_feature(tracklet: Tracklet) -> np.ndarray | None:
    """Plain mean of the tracklet's embeddings, L2-normalised (None without embeddings)."""
    embeddings = tracklet.embeddings()
    if not embeddings:
        return None
    return l2_normalize(np.mean(np.stack(embeddings).astype(np.float32), axis=0))


def _overlap(a: Tracklet, b: Tracklet) -> bool:
    return a.start_ms <= b.end_ms and b.start_ms <= a.end_ms


@dataclass(eq=False)
class BaselineTrack:
    global_id: int
    members: list[Tracklet] = field(default_factory=list)

    @property
    def cameras(self) -> set[str]:
        return {t.cam_id for t in self.members}

    @property
    def active(self) -> bool:
        return any(not t.closed for t in self.members)

    def feature(self) -> np.ndarray | None:
        feats = [f for f in map(tracklet_feature, self.members) if f is not None]
        return l2_normalize(np.mean(np.stack(feats), axis=0)) if feats else None


class BaselineBook:
    """The slice of `Gallery` the engine uses: ID counter, owner lookup, `get`."""

    def __init__(self) -> None:
        self.tracks: dict[int, BaselineTrack] = {}
        self._owner: dict[int, BaselineTrack] = {}
        self._next_id = 1

    def reserve_ids_from(self, first_id: int) -> None:
        self._next_id = max(self._next_id, int(first_id))

    def create(self, tracklet: Tracklet) -> BaselineTrack:
        track = BaselineTrack(self._next_id)
        self._next_id += 1
        self.tracks[track.global_id] = track
        self.add(track, tracklet)
        return track

    def add(self, track: BaselineTrack, tracklet: Tracklet) -> None:
        track.members.append(tracklet)
        self._owner[tracklet.tracklet_id] = track

    def find_by_tracklet(self, tracklet: Tracklet) -> BaselineTrack | None:
        return self._owner.get(tracklet.tracklet_id)

    def get(self, global_id: int) -> BaselineTrack | None:
        return self.tracks.get(global_id)


class OnlineAppearance:
    """Gaikwad & Karmakar: active/sleeping tracks, cosine + Hungarian, one threshold."""

    def __init__(self, max_cost: float) -> None:
        self.max_cost = float(max_cost)
        self.gallery = BaselineBook()
        self.stats = AssociatorStats()
        self.ground_mapper = None

    def assign(self, tracklets: Sequence[Tracklet]) -> list[Assignment]:
        self.stats.windows += 1
        results: list[Assignment] = []
        new: dict[str, list[Tracklet]] = {}
        for tracklet in tracklets:
            owner = self.gallery.find_by_tracklet(tracklet)
            if owner is None:
                new.setdefault(tracklet.cam_id, []).append(tracklet)
                continue
            self.stats.updated += 1
            results.append(Assignment(tracklet, owner.global_id, 0.0, False, is_update=True))
        for cam_id in sorted(new):
            results.extend(self._match_one_camera(new[cam_id]))
        return results

    def _match_one_camera(self, rows: list[Tracklet]) -> list[Assignment]:
        tracks = list(self.gallery.tracks.values())
        costs = np.full((len(rows), len(tracks)), np.inf)
        for j, track in enumerate(tracks):
            # Sleeping, or active in another camera: a candidate. Active in THIS camera at the
            # same time: not (the `busy` check below), the one constraint kept.
            feat = track.feature()
            for i, tracklet in enumerate(rows):
                query = tracklet_feature(tracklet)
                busy = any(
                    m.cam_id == tracklet.cam_id and _overlap(m, tracklet) for m in track.members
                )
                if feat is not None and query is not None and not busy:
                    costs[i, j] = 1.0 - float(query @ feat)
        matched: dict[int, int] = {}
        if tracks:
            rows_, cols = linear_sum_assignment(costs_for_hungarian(costs, self.max_cost))
            for i, j in zip(rows_, cols, strict=True):
                if costs[i, j] < self.max_cost:
                    matched[int(i)] = int(j)
        out = []
        for i, tracklet in enumerate(rows):
            if i in matched:
                track = tracks[matched[i]]
                self.gallery.add(track, tracklet)
                self.stats.matched += 1
                cost = float(costs[i, matched[i]])
                out.append(Assignment(tracklet, track.global_id, cost, False))
            else:
                track = self.gallery.create(tracklet)
                self.stats.created += 1
                out.append(Assignment(tracklet, track.global_id, float("inf"), True))
        return out

    def prune(self, now_ms: int) -> list[Any]:
        return []  # ponytail: sleeping tracks never expire; a lab session is ~2 min


class OfflineHAC:
    """Szűcs et al.: offline average-linkage clustering with time / topology constraints."""

    def __init__(self, max_cost: float, topology: Topology | None = None) -> None:
        self.min_sim = 1.0 - float(max_cost)
        self.topology = topology
        self.gallery = BaselineBook()
        self.stats = AssociatorStats()
        self.ground_mapper = None
        self._seen: dict[int, Tracklet] = {}

    def assign(self, tracklets: Sequence[Tracklet]) -> list[Assignment]:
        """Online calls only collect: nothing is decided before the stream ends."""
        self.stats.windows += 1
        for tracklet in tracklets:
            self._seen[tracklet.tracklet_id] = tracklet
        return []

    def prune(self, now_ms: int) -> list[Any]:
        return []

    def compatible(self, a: Tracklet, b: Tracklet) -> bool:
        """Pair compatibility (their `tracks_compatible`, same camera generalised)."""
        if a.cam_id == b.cam_id:
            return not _overlap(a, b)
        topo = self.topology
        if topo is None or topo.is_overlapping(a.cam_id, b.cam_id):
            return True
        for x, y in ((a, b), (b, a)):
            tr = topo.transition(x.cam_id, y.cam_id)
            if tr is None:
                if topo.unknown_pair_policy == "allow":
                    return True
                continue
            if y.start_ms <= x.end_ms + tr.max_ms and x.end_ms + tr.min_ms <= y.end_ms:
                return True
        return False

    def finalize(self) -> list[Assignment]:
        """Cluster every tracklet seen; called once by `Engine.finish`."""
        items = sorted(self._seen.values(), key=lambda t: (t.start_ms, t.cam_id, t.tracklet_id))
        n = len(items)
        feats = [tracklet_feature(t) for t in items]
        dim = next((f.shape[0] for f in feats if f is not None), 1)
        f = np.stack([np.zeros(dim, np.float32) if x is None else x for x in feats])
        has = np.array([x is not None for x in feats])
        sim = np.where(has[:, None] & has[None, :], f @ f.T, -np.inf)
        compat = np.zeros((n, n), bool)
        clash = np.zeros((n, n), bool)
        for i in range(n):
            for j in range(i + 1, n):
                compat[i, j] = compat[j, i] = self.compatible(items[i], items[j])
                clash[i, j] = clash[j, i] = items[i].cam_id == items[j].cam_id and _overlap(
                    items[i], items[j]
                )

        clusters: dict[int, list[int]] = {i: [i] for i in range(n)}
        stamp = 0
        last_mod = [0] * n
        heap = [
            (-sim[i, j], 0, i, j)
            for i in range(n)
            for j in range(i + 1, n)
            if compat[i, j] and not clash[i, j] and sim[i, j] >= self.min_sim
        ]
        heapq.heapify(heap)
        while heap:
            neg, t, i, j = heapq.heappop(heap)
            if -neg < self.min_sim:
                break
            if i not in clusters or j not in clusters or t < max(last_mod[i], last_mod[j]):
                continue
            clusters[i].extend(clusters.pop(j))
            stamp += 1
            last_mod[i] = last_mod[j] = stamp
            for k, members in clusters.items():
                if k == i:
                    continue
                block = np.ix_(clusters[i], members)
                if clash[block].any() or not compat[block].any():
                    continue
                s = float(sim[block].mean())
                if s >= self.min_sim:
                    heapq.heappush(heap, (-s, stamp, min(i, k), max(i, k)))

        out: list[Assignment] = []
        for members in sorted(clusters.values(), key=min):
            track: BaselineTrack | None = None
            for idx in sorted(members):
                tracklet = items[idx]
                if track is None:
                    track = self.gallery.create(tracklet)
                    self.stats.created += 1
                    out.append(Assignment(tracklet, track.global_id, float("inf"), True))
                else:
                    self.gallery.add(track, tracklet)
                    self.stats.matched += 1
                    out.append(Assignment(tracklet, track.global_id, 0.0, False))
        return out


def from_mapping(data: dict[str, Any], *, topology: Topology | None) -> Any:
    """`baseline:` block of the config -> a baseline associator."""
    method = data.get("method")
    if method == "online_appearance":
        return OnlineAppearance(float(data["max_cost"]))
    if method == "offline_hac":
        return OfflineHAC(float(data["max_cost"]), topology)
    raise ValueError(f"baseline.method phải thuộc {METHODS}, nhận {method!r}")
