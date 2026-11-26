"""Literature baselines (mct.baselines): decisions, constraints, and the engine hook."""

from __future__ import annotations

import numpy as np

from common.schema import CLASS_PERSON, Detection, FrameMessage, l2_normalize
from mct.__main__ import build_engine
from mct.baselines import OfflineHAC, OnlineAppearance
from mct.topology import Topology
from mct.tracklet import Tracklet, TrackletBuilder, TrackletConfig

TOPO = Topology.from_mapping(
    {
        "cameras": {
            "cam01": {"overlaps_with": ["cam02"]},
            "cam02": {"overlaps_with": ["cam01"]},
            "cam03": {"overlaps_with": []},
        },
        "transitions": [
            {"from": "cam01", "to": "cam03", "bidirectional": True, "min_ms": 3000, "max_ms": 20000}
        ],
    }
)


def _messages(cam_id: str, local_id: int, start_ms: int, emb: np.ndarray, n: int = 6) -> list:
    return [
        FrameMessage(
            cam_id=cam_id,
            frame_id=i,
            ts_ms=start_ms + i * 40,
            frame_pts_ns=i * 40_000_000,
            frame_width=1920,
            frame_height=1080,
            detections=[
                Detection(
                    local_track_id=local_id,
                    bbox=(100.0, 200.0, 80.0, 200.0),
                    confidence=0.9,
                    embedding=emb,
                    class_id=CLASS_PERSON,
                )
            ],
            embed_dim=emb.shape[0],
        )
        for i in range(n)
    ]


_next_id = iter(range(1, 10_000))


def _tracklet(
    cam_id: str, local_id: int, start_ms: int, emb: np.ndarray, *, closed=True
) -> Tracklet:
    builder = TrackletBuilder(TrackletConfig(min_frames=1))
    for msg in _messages(cam_id, local_id, start_ms, emb):
        builder.update(msg)
    tracklet = builder.flush()[0] if closed else builder.get(cam_id, local_id)
    tracklet.tracklet_id = next(_next_id)
    return tracklet


def _emb(seed: int) -> np.ndarray:
    return l2_normalize(np.random.default_rng(seed).standard_normal(64).astype(np.float32))


def test_online_ghep_nguoi_cu_va_tach_nguoi_moi():
    a, b = _emb(1), _emb(2)
    base = OnlineAppearance(max_cost=0.3)
    [first] = base.assign([_tracklet("cam01", 1, 0, a)])
    # Same person far later in a non-overlapping camera: no transit window, still matched.
    [again] = base.assign([_tracklet("cam03", 1, 600_000, a)])
    [other] = base.assign([_tracklet("cam03", 2, 700_000, b)])
    assert first.is_new and not again.is_new and again.global_id == first.global_id
    assert other.is_new and other.global_id != first.global_id


def test_online_khong_xet_lai_va_cam_trung_thoi_gian_cung_camera():
    a = _emb(1)
    base = OnlineAppearance(max_cost=0.3)
    live = _tracklet("cam01", 1, 0, a, closed=False)
    [first] = base.assign([live])
    # Identical appearance, same camera, same time: exclusive, so a new ID.
    [twin] = base.assign([_tracklet("cam01", 2, 0, a)])
    [update] = base.assign([live])
    assert twin.is_new and twin.global_id != first.global_id
    assert update.is_update and update.global_id == first.global_id


def _offline_ids(*tracklets: Tracklet) -> list[int]:
    base = OfflineHAC(max_cost=0.3, topology=TOPO)
    assert base.assign(list(tracklets)) == []  # nothing decided before the end
    gid = {r.tracklet.tracklet_id: r.global_id for r in base.finalize()}
    return [gid[t.tracklet_id] for t in tracklets]


def test_offline_ton_trong_cua_so_transit_va_loai_tru_cung_camera():
    a = _emb(1)
    inside = _offline_ids(_tracklet("cam01", 1, 0, a), _tracklet("cam03", 1, 10_000, a))
    late = _offline_ids(_tracklet("cam01", 1, 0, a), _tracklet("cam03", 1, 200_000, a))
    clash = _offline_ids(_tracklet("cam01", 1, 0, a), _tracklet("cam01", 2, 0, a))
    back = _offline_ids(_tracklet("cam01", 1, 0, a), _tracklet("cam01", 2, 300_000, a))
    assert inside[0] == inside[1]
    assert late[0] != late[1]
    assert clash[0] != clash[1]
    assert back[0] == back[1]  # same camera, no overlap: a return is allowed


def test_offline_lien_ket_trung_binh_dung_o_nguong():
    a, b = _emb(1), _emb(2)
    base = OfflineHAC(max_cost=0.3, topology=None)
    base.assign([_tracklet("cam01", 1, 0, a), _tracklet("cam02", 1, 0, a)])
    base.assign([_tracklet("cam02", 2, 0, b)])
    assert len({r.global_id for r in base.finalize()}) == 2


def test_engine_chay_baseline_offline_va_ghi_sqlite(tmp_path):
    config = {"baseline": {"method": "offline_hac", "max_cost": 0.3}}
    engine = build_engine(config, db_path=str(tmp_path / "b.db"))
    a = _emb(1)
    msgs = sorted(
        _messages("cam01", 1, 0, a, n=20) + _messages("cam02", 7, 0, a, n=20),
        key=lambda m: m.ts_ms,
    )
    for msg in msgs:
        assert all(u.global_id for u in engine.feed(msg))
    final = engine.finish()
    assert {u.cam_id for u in final} == {"cam01", "cam02"}
    assert len({u.global_id for u in final}) == 1
    assert engine.store.summary()["n_cross_camera"] == 1
