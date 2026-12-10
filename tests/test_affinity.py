"""Test ma trận chi phí (src/mct/affinity.py).

Mỗi ô bị loại phải bị loại vì ĐÚNG lý do của nó — đó là thứ dùng để truy nguyên khi một
match đúng bị trượt ở tuần tinh chỉnh tham số, nên lý do được test như một phần của hành vi.
"""

from __future__ import annotations

import numpy as np
import pytest

from common.schema import CLASS_PERSON, Detection, FrameMessage, l2_normalize
from mct.affinity import (
    INFEASIBLE,
    AffinityConfig,
    build_cost_matrix,
    costs_for_hungarian,
)
from mct.gallery import Gallery, GalleryConfig
from mct.topology import Topology
from mct.tracklet import Tracklet, TrackletBuilder, TrackletConfig

SEED = 7
DIM = 32

TOPO = Topology.from_mapping(
    {
        "cameras": {"cam01": {}, "cam02": {}},
        "transitions": [
            {"from": "cam01", "to": "cam02", "bidirectional": True, "min_ms": 3000, "max_ms": 15000}
        ],
    }
)

OVERLAP_TOPO = Topology.from_mapping(
    {
        "cameras": {
            "cam01": {"overlaps_with": ["cam02"]},
            "cam02": {"overlaps_with": ["cam01"]},
        }
    }
)


def _tracklet(
    cam_id: str,
    local_track_id: int,
    *,
    start_ms: int,
    embedding: np.ndarray | None = None,
    n_frames: int = 6,
    tracklet_id: int | None = None,
    bbox: tuple[float, float, float, float] = (100.0, 200.0, 80.0, 200.0),
) -> Tracklet:
    builder = TrackletBuilder(TrackletConfig(min_frames=1))
    for i in range(n_frames):
        builder.update(
            FrameMessage(
                cam_id=cam_id,
                frame_id=i,
                ts_ms=start_ms + i * 66,
                frame_pts_ns=i * 66_666_667,
                frame_width=1920,
                frame_height=1080,
                detections=[
                    Detection(
                        local_track_id=local_track_id,
                        bbox=bbox,
                        confidence=0.9,
                        embedding=embedding,
                        class_id=CLASS_PERSON,
                    )
                ],
                embed_dim=0 if embedding is None else embedding.shape[0],
            )
        )
    tracklet = builder.flush()[0]
    if tracklet_id is not None:
        tracklet.tracklet_id = tracklet_id
    return tracklet


class _FakeGround:
    """GroundMapper giả: trả khoảng cách đặt sẵn, hoặc None = cặp chưa hiệu chỉnh.

    `project` luôn trả None nên đường "so quỹ đạo theo thời gian" bị tắt và affinity rơi
    về đường một-điểm — đúng thứ các test dưới đây muốn kiểm.
    """

    def __init__(self, distance: float | None) -> None:
        self.distance = distance
        self.calls: list[tuple[str, str]] = []

    def project(self, cam_id, point):
        return None

    def distance_m(self, cam_a, point_a, cam_b, point_b):
        self.calls.append((cam_a, cam_b))
        return self.distance


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(SEED)


# --------------------------------------------------------------------------- #
# Chi phí ngoại hình
# --------------------------------------------------------------------------- #


def test_chi_phi_bang_mot_tru_cosine(rng):
    a = l2_normalize(rng.standard_normal(DIM))
    b = l2_normalize(0.8 * a + 0.6 * l2_normalize(rng.standard_normal(DIM)))

    gallery = Gallery()
    track = gallery.create(_tracklet("cam01", 1, start_ms=0, embedding=a, tracklet_id=1))
    later = _tracklet("cam02", 1, start_ms=10_000, embedding=b, tracklet_id=2)

    matrix = build_cost_matrix([later], [track], topology=TOPO)
    expected = 1.0 - float(track.similarity(b, "max"))

    assert matrix.shape == (1, 1)
    assert matrix.costs[0, 0] == pytest.approx(expected)
    assert matrix.reason(0, 0) == ""
    assert matrix.feasible_pairs() == [(0, 0, pytest.approx(expected))]


def test_tracklet_khong_co_embedding_thi_bat_kha_thi(rng):
    vec = l2_normalize(rng.standard_normal(DIM))
    gallery = Gallery()
    track = gallery.create(_tracklet("cam01", 1, start_ms=0, embedding=vec, tracklet_id=1))

    no_emb = _tracklet("cam02", 1, start_ms=10_000, tracklet_id=2)
    matrix = build_cost_matrix([no_emb], [track], topology=TOPO)

    assert matrix.costs[0, 0] == INFEASIBLE
    assert "chưa có embedding" in matrix.reason(0, 0)
    assert matrix.feasible_pairs() == []


def test_global_track_chua_co_ngoai_hinh_thi_bat_kha_thi(rng):
    gallery = Gallery()
    track = gallery.create(_tracklet("cam01", 1, start_ms=0, tracklet_id=1))  # ReID tắt

    vec = l2_normalize(rng.standard_normal(DIM))
    tracklet = _tracklet("cam02", 1, start_ms=10_000, embedding=vec, tracklet_id=2)
    matrix = build_cost_matrix([tracklet], [track], topology=TOPO)

    assert matrix.costs[0, 0] == INFEASIBLE
    assert "chưa có embedding để so" in matrix.reason(0, 0)


def test_tracklet_dang_thuoc_track_thi_chi_phi_bang_khong(rng):
    """Tracklet đang chạy phải giữ nguyên Global ID của nó, không phải cạnh tranh lại."""
    vec = l2_normalize(rng.standard_normal(DIM))
    gallery = Gallery()
    tracklet = _tracklet("cam01", 1, start_ms=0, embedding=vec, tracklet_id=1)
    track = gallery.create(tracklet)

    longer = _tracklet("cam01", 1, start_ms=0, embedding=vec, n_frames=20, tracklet_id=1)
    matrix = build_cost_matrix([longer], [track], topology=TOPO)

    assert matrix.costs[0, 0] == 0.0


def test_global_track_da_dong_bi_loai(rng):
    vec = l2_normalize(rng.standard_normal(DIM))
    gallery = Gallery(GalleryConfig(global_track_ttl_ms=1_000))
    track = gallery.create(_tracklet("cam01", 1, start_ms=0, embedding=vec, tracklet_id=1))
    gallery.prune(now_ms=500_000)

    tracklet = _tracklet("cam02", 1, start_ms=600_000, embedding=vec, tracklet_id=2)
    matrix = build_cost_matrix([tracklet], [track], topology=TOPO)

    assert matrix.costs[0, 0] == INFEASIBLE
    assert "đã đóng" in matrix.reason(0, 0)


# --------------------------------------------------------------------------- #
# Ràng buộc
# --------------------------------------------------------------------------- #


def test_di_qua_nhanh_bi_loai_du_ngoai_hinh_giong_het(rng):
    """Ràng buộc thời gian phải chặn được thứ mà đặc trưng Re-ID không tự chặn nổi."""
    vec = l2_normalize(rng.standard_normal(DIM))
    gallery = Gallery()
    track = gallery.create(_tracklet("cam01", 1, start_ms=0, embedding=vec, tracklet_id=1))

    too_soon = _tracklet("cam02", 1, start_ms=1_000, embedding=vec, tracklet_id=2)
    matrix = build_cost_matrix([too_soon], [track], topology=TOPO)

    assert matrix.costs[0, 0] == INFEASIBLE
    assert "quá nhanh" in matrix.reason(0, 0)
    assert "LOẠI" in matrix.explain(0, 0)


def test_di_qua_lau_bi_loai(rng):
    vec = l2_normalize(rng.standard_normal(DIM))
    gallery = Gallery()
    track = gallery.create(_tracklet("cam01", 1, start_ms=0, embedding=vec, tracklet_id=1))

    too_late = _tracklet("cam02", 1, start_ms=90_000, embedding=vec, tracklet_id=2)
    matrix = build_cost_matrix([too_late], [track], topology=TOPO)

    assert matrix.costs[0, 0] == INFEASIBLE
    assert "quá lâu" in matrix.reason(0, 0)


def test_khong_truyen_topology_thi_bo_qua_rang_buoc_thoi_gian(rng):
    """Dùng khi cố ý đo phần đóng góp riêng của đặc trưng Re-ID (chương 6)."""
    vec = l2_normalize(rng.standard_normal(DIM))
    gallery = Gallery()
    track = gallery.create(_tracklet("cam01", 1, start_ms=0, embedding=vec, tracklet_id=1))

    too_soon = _tracklet("cam02", 1, start_ms=1_000, embedding=vec, tracklet_id=2)
    matrix = build_cost_matrix([too_soon], [track], topology=None)

    assert matrix.costs[0, 0] == pytest.approx(0.0, abs=1e-6)


def test_rang_buoc_loai_tru_cung_camera(rng):
    vec = l2_normalize(rng.standard_normal(DIM))
    gallery = Gallery()
    track = gallery.create(_tracklet("cam01", 1, start_ms=0, embedding=vec, tracklet_id=1))

    other = _tracklet("cam01", 2, start_ms=100, embedding=vec, tracklet_id=2)
    matrix = build_cost_matrix([other], [track], topology=TOPO, config=AffinityConfig())

    assert matrix.costs[0, 0] == INFEASIBLE
    assert "ràng buộc loại trừ" in matrix.reason(0, 0)


def test_het_cua_so_loai_tru_thi_khop_lai_duoc(rng):
    """Người rời cam01 rồi quay lại chính cam01 vẫn phải nhận lại Global ID cũ."""
    vec = l2_normalize(rng.standard_normal(DIM))
    gallery = Gallery()
    track = gallery.create(_tracklet("cam01", 1, start_ms=0, embedding=vec, tracklet_id=1))

    comeback = _tracklet("cam01", 9, start_ms=60_000, embedding=vec, tracklet_id=2)
    matrix = build_cost_matrix([comeback], [track], topology=TOPO, config=AffinityConfig())

    assert np.isfinite(matrix.costs[0, 0])


# --------------------------------------------------------------------------- #
# Thành phần hình học (homography)
# --------------------------------------------------------------------------- #


def test_cap_chong_lan_cong_them_khoang_cach_mat_dat(rng):
    vec = l2_normalize(rng.standard_normal(DIM))
    gallery = Gallery()
    track = gallery.create(_tracklet("cam01", 1, start_ms=0, embedding=vec, tracklet_id=1))
    tracklet = _tracklet("cam02", 1, start_ms=200, embedding=vec, tracklet_id=2)

    config = AffinityConfig(homography_weight=0.4, max_ground_dist_m=3.0)
    mapper = _FakeGround(1.5)
    matrix = build_cost_matrix(
        [tracklet], [track], topology=OVERLAP_TOPO, config=config, ground_mapper=mapper
    )

    base = 1.0 - float(track.similarity(vec, "max"))
    assert matrix.costs[0, 0] == pytest.approx(base + 0.4 * 1.5)
    assert mapper.calls == [("cam01", "cam02")]


def test_vuot_khoang_cach_mat_dat_thi_loai_thang(rng):
    vec = l2_normalize(rng.standard_normal(DIM))
    gallery = Gallery()
    track = gallery.create(_tracklet("cam01", 1, start_ms=0, embedding=vec, tracklet_id=1))
    tracklet = _tracklet("cam02", 1, start_ms=200, embedding=vec, tracklet_id=2)

    matrix = build_cost_matrix(
        [tracklet],
        [track],
        topology=OVERLAP_TOPO,
        config=AffinityConfig(max_ground_dist_m=3.0),
        ground_mapper=_FakeGround(9.0),
    )

    assert matrix.costs[0, 0] == INFEASIBLE
    assert "mặt phẳng tham chiếu" in matrix.reason(0, 0)


def test_cap_khong_chong_lan_khong_dung_toi_homography(rng):
    """Hai đầu hành lang cách nhau chục mét vẫn là cùng một người — khoảng cách vô nghĩa."""
    vec = l2_normalize(rng.standard_normal(DIM))
    gallery = Gallery()
    track = gallery.create(_tracklet("cam01", 1, start_ms=0, embedding=vec, tracklet_id=1))
    tracklet = _tracklet("cam02", 1, start_ms=10_000, embedding=vec, tracklet_id=2)

    mapper = _FakeGround(50.0)
    matrix = build_cost_matrix([tracklet], [track], topology=TOPO, ground_mapper=mapper)

    assert np.isfinite(matrix.costs[0, 0])
    assert mapper.calls == [], "cặp không chồng lấn thì không được gọi tới homography"


def test_cap_chua_hieu_chinh_thi_bo_qua_thanh_phan_hinh_hoc(rng):
    vec = l2_normalize(rng.standard_normal(DIM))
    gallery = Gallery()
    track = gallery.create(_tracklet("cam01", 1, start_ms=0, embedding=vec, tracklet_id=1))
    tracklet = _tracklet("cam02", 1, start_ms=200, embedding=vec, tracklet_id=2)

    matrix = build_cost_matrix(
        [tracklet],
        [track],
        topology=OVERLAP_TOPO,
        ground_mapper=_FakeGround(None),  # chưa hiệu chỉnh cặp này
    )

    # Both sides are ~0 and computed in float32: compare at float32 resolution, not 1e-12
    # (an x86 CI runner gave 2.4e-7).
    assert matrix.costs[0, 0] == pytest.approx(1.0 - float(track.similarity(vec, "max")), abs=1e-6)


# --------------------------------------------------------------------------- #
# Tiện ích
# --------------------------------------------------------------------------- #


def test_costs_for_hungarian_thay_inf_bang_gia_tri_lon_hon_nguong():
    raw = np.array([[0.1, INFEASIBLE], [INFEASIBLE, INFEASIBLE]])
    padded = costs_for_hungarian(raw, max_cost=0.3)

    assert np.isfinite(padded).all()
    assert padded[0, 0] == 0.1
    assert (padded[0, 1] > 0.3) and (padded[1, 1] > 0.3)


def test_costs_for_hungarian_chan_luon_o_vuot_nguong():
    """Ô >= max_cost phải bị chặn TRƯỚC khi ghép, không phải lọc sau."""
    raw = np.array([[0.25, 0.35], [0.05, 0.28]])
    padded = costs_for_hungarian(raw, max_cost=0.30)

    assert padded[0, 1] > 0.30  # 0.35 bị chặn
    assert padded[0, 0] == pytest.approx(0.25)
    assert padded[1, 1] == pytest.approx(0.28)


def test_gate_truoc_hungarian_giu_duoc_cap_ma_gate_sau_lam_mat():
    """Ma trận tối thiểu chứng minh vì sao ngưỡng phải đặt trước Hungarian.

    Lọc SAU: Hungarian thấy 0.35 rẻ hơn ô chặn nên đẩy hàng 0 vào đó để hàng 1 lấy 0.05,
    và hàng 0 mất cặp hợp lệ 0.25. Chặn TRƯỚC: ghép (0→0.25, 1→0.28), nhận cả hai.
    """
    from scipy.optimize import linear_sum_assignment

    raw = np.array([[0.25, 0.35], [0.05, 0.28]])
    max_cost = 0.30

    gate_sau = np.where(np.isfinite(raw), raw, max_cost * 10.0 + 1.0)
    rows, cols = linear_sum_assignment(gate_sau)
    assert sum(raw[r, c] < max_cost for r, c in zip(rows, cols, strict=True)) == 1

    rows, cols = linear_sum_assignment(costs_for_hungarian(raw, max_cost))
    assert sum(raw[r, c] < max_cost for r, c in zip(rows, cols, strict=True)) == 2


def test_ma_tran_rong_khong_no():
    matrix = build_cost_matrix([], [], topology=TOPO)
    assert matrix.shape == (0, 0)
    assert matrix.feasible_pairs() == []


def test_config_doc_duoc_tu_mct_yaml(repo_root):
    """AffinityConfig phải khớp đúng các khoá đang có trong configs/mct.yaml."""
    from common.config import load_yaml

    data = load_yaml(repo_root / "configs" / "mct.yaml")
    config = AffinityConfig.from_mapping(data)

    assert config.max_cost == data["association"]["max_cost"]
    assert config.homography_weight == data["association"]["homography_weight"]
    assert config.max_ground_dist_m == data["association"]["max_ground_dist_m"]
    assert config.exclusion_slack_ms == data["association"]["exclusion_slack_ms"]
    assert config.topk_query == data["gallery"]["topk_query"]


# --------------------------------------------------------------------------- #
# Lọc nhiễu điểm chân (ground_smooth)
# --------------------------------------------------------------------------- #


class _MetricGround:
    """GroundMapper giả nhưng CÓ chiếu thật: 100 px = 1 m, hai camera cùng hệ toạ độ.

    Khác `_FakeGround` (luôn trả None ở `project`, nên chỉ chạm đường một-điểm): ở đây
    đường "so quỹ đạo tại cùng mốc thời gian" mới hoạt động — đúng chỗ bộ lọc nhiễu tác động.
    """

    def project(self, cam_id, point):
        return (point[0] / 100.0, point[1] / 100.0)

    def distance_m(self, cam_a, point_a, cam_b, point_b):
        a, b = self.project(cam_a, point_a), self.project(cam_b, point_b)
        return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def _walking_tracklet(
    cam_id: str,
    local_track_id: int,
    embedding: np.ndarray,
    *,
    tracklet_id: int,
    y_offsets: list[float] | None = None,
    n_frames: int = 9,
    step_ms: int = 500,
) -> Tracklet:
    """Người đi ngang với tốc độ không đổi; `y_offsets` thêm nhiễu vào đáy bbox từng khung."""
    builder = TrackletBuilder(TrackletConfig(min_frames=1))
    for i in range(n_frames):
        dy = 0.0 if y_offsets is None else y_offsets[i]
        builder.update(
            FrameMessage(
                cam_id=cam_id,
                frame_id=i,
                ts_ms=i * step_ms,
                frame_pts_ns=i * step_ms * 1_000_000,
                frame_width=1920,
                frame_height=1080,
                detections=[
                    Detection(
                        local_track_id=local_track_id,
                        bbox=(100.0 + 20.0 * i, 200.0 + dy, 80.0, 200.0),
                        confidence=0.9,
                        embedding=embedding,
                        class_id=CLASS_PERSON,
                    )
                ],
                embed_dim=embedding.shape[0],
            )
        )
    tracklet = builder.flush()[0]
    tracklet.tracklet_id = tracklet_id
    return tracklet


def _ground_cost(tracklet, track, config) -> float:
    matrix = build_cost_matrix(
        [tracklet],
        [track],
        topology=OVERLAP_TOPO,
        config=config,
        ground_mapper=_MetricGround(),
    )
    return float(matrix.costs[0, 0])


@pytest.fixture
def _noisy_pair(rng):
    """Cùng một người ở hai camera chồng lấn; camera 2 có hộp rung như hộp của detector."""
    vec = l2_normalize(rng.standard_normal(DIM))
    gallery = Gallery(GalleryConfig())
    clean = _walking_tracklet("cam01", 1, vec, tracklet_id=1)
    track = gallery.create(clean)
    # Nhiễu ở MỌI khung, biên độ khác nhau (100 px = 1 m) — đúng dạng sai số đáy bbox của
    # detector. Không phải vài khung lệch hẳn: xem test_nhieu_dot_bien_...
    jitter = [200.0, 120.0, -80.0, 160.0, -140.0, 60.0, 240.0, -100.0, 80.0]
    noisy = _walking_tracklet("cam02", 1, vec, tracklet_id=2, y_offsets=jitter)
    return track, noisy, vec


def test_loc_diem_chan_keo_khoang_cach_mat_dat_xuong(_noisy_pair):
    """Cùng dữ liệu, chỉ bật bộ lọc: d_ground phải nhỏ đi (chi phí = base + λ·d_ground)."""
    track, noisy, vec = _noisy_pair
    base = 1.0 - float(track.similarity(vec, "max"))

    raw = _ground_cost(noisy, track, AffinityConfig(ground_smooth="none", max_ground_dist_m=9.0))
    smoothed = _ground_cost(
        noisy, track, AffinityConfig(ground_smooth="median", max_ground_dist_m=9.0)
    )

    d_raw = (raw - base) / 0.4
    d_smoothed = (smoothed - base) / 0.4
    assert d_raw > 1.0, "kịch bản phải có nhiễu đáng kể để phép so có nghĩa"
    assert d_smoothed < d_raw * 0.7


def test_loc_diem_chan_cuu_duoc_cap_dung_bi_nguong_hinh_hoc_loai_oan(_noisy_pair):
    """Đây mới là lý do làm việc này: nhiễu điểm chân đẩy cặp ĐÚNG vượt ngưỡng.

    Ngưỡng 1.0 m là giá trị của `configs/mct.yaml`; với hộp detector, d_ground trung vị
    đo được là 0.74 m — sát ngưỡng, nên nhiễu điểm chân là đủ để loại oan
    (docs/worklog/2026-09-05-13-*).
    """
    track, noisy, _ = _noisy_pair

    raw = _ground_cost(noisy, track, AffinityConfig(ground_smooth="none", max_ground_dist_m=1.0))
    smoothed = _ground_cost(
        noisy, track, AffinityConfig(ground_smooth="median", max_ground_dist_m=1.0)
    )

    assert raw == INFEASIBLE, "kịch bản phải vượt ngưỡng khi chưa lọc"
    assert np.isfinite(smoothed)


def test_nhieu_dot_bien_da_co_median_theo_thoi_gian_lo_va_mean_lam_te_di(rng):
    """Giới hạn của việc lọc: `_synchronized_distance` vốn đã lấy TRUNG VỊ theo thời gian.

    Vài khung lệch hẳn (bị che một lúc) không ảnh hưởng gì tới d_ground kể cả khi không
    lọc — và bộ lọc `mean` còn làm TỆ ĐI vì nó rải sai số của khung xấu sang các khung
    lành. Lọc điểm chân chỉ có nghĩa với nhiễu xuất hiện ở MỌI khung; ghi lại ở đây để
    không ai kết luận rằng bật lọc thì mọi loại nhiễu đều giảm.
    """
    vec = l2_normalize(rng.standard_normal(DIM))
    gallery = Gallery(GalleryConfig())
    track = gallery.create(_walking_tracklet("cam01", 1, vec, tracklet_id=1))
    spikes = [0.0, 0.0, 300.0, 0.0, 0.0, -300.0, 0.0, 0.0, 0.0]
    noisy = _walking_tracklet("cam02", 1, vec, tracklet_id=2, y_offsets=spikes)
    base = 1.0 - float(track.similarity(vec, "max"))

    def d_ground(method: str) -> float:
        config = AffinityConfig(ground_smooth=method, max_ground_dist_m=9.0)
        return (_ground_cost(noisy, track, config) - base) / 0.4

    assert d_ground("none") == pytest.approx(0.0, abs=1e-6)  # float32
    assert d_ground("median") == pytest.approx(0.0, abs=1e-6)  # float32
    assert d_ground("mean") > 0.5


def test_loc_diem_chan_khong_doi_ket_qua_khi_quy_dao_sach(rng):
    """Bộ lọc không được tự tạo ra chênh lệch trên dữ liệu vốn đã sạch."""
    vec = l2_normalize(rng.standard_normal(DIM))
    gallery = Gallery(GalleryConfig())
    track = gallery.create(_walking_tracklet("cam01", 1, vec, tracklet_id=1))
    other = _walking_tracklet("cam02", 1, vec, tracklet_id=2)

    raw = _ground_cost(other, track, AffinityConfig(ground_smooth="none"))
    for method in ("median", "mean", "linear"):
        assert _ground_cost(other, track, AffinityConfig(ground_smooth=method)) == pytest.approx(
            raw, abs=1e-9
        )


def test_ground_smooth_la_khoa_doc_duoc_tu_yaml_va_kiem_gia_tri():
    config = AffinityConfig.from_mapping(
        {"association": {"ground_smooth": "linear", "ground_smooth_window": 7}}
    )
    assert (config.ground_smooth, config.ground_smooth_window) == ("linear", 7)

    with pytest.raises(ValueError, match="ground_smooth"):
        AffinityConfig(ground_smooth="savgol")
    with pytest.raises(ValueError, match="ground_smooth_max_gap_ms"):
        AffinityConfig(ground_smooth_max_gap_ms=0)


# --------------------------------------------------------------------------- #
# `ground_gap_policy=reject` chỉ được áp khi hai bên CÙNG TỒN TẠI một lúc
# --------------------------------------------------------------------------- #

_THREE_CAM_TOPO = Topology.from_mapping(
    {
        "cameras": {
            "cam01": {"overlaps_with": ["cam03"]},
            "cam02": {},
            "cam03": {"overlaps_with": ["cam01"]},
        }
    }
)


def test_reject_khong_bi_kich_hoat_boi_quy_dao_cu_o_camera_chong_lan(rng):
    """cam01 (chồng lấn cam03) → cam02 → cam03: quỹ đạo cam01 đã CŨ, không được dùng để loại.

    Hai quỹ đạo cách nhau hàng chục giây thì vốn dĩ không thể có mốc thời gian chung, nên
    "không có mốc chung" ở đây không phải bằng chứng phủ định — chỉ khi hai bên cùng tồn
    tại một lúc thì mệnh đề của `reject` mới có nghĩa (worklog 2026-09-06-17).
    """
    vec = l2_normalize(rng.standard_normal(DIM))
    gallery = Gallery()
    track = gallery.create(_tracklet("cam01", 1, start_ms=0, embedding=vec, tracklet_id=1))
    gallery.assign(track, _tracklet("cam02", 1, start_ms=10_000, embedding=vec, tracklet_id=2))

    muon = _tracklet("cam03", 1, start_ms=20_000, embedding=vec, tracklet_id=3)
    matrix = build_cost_matrix(
        [muon],
        [track],
        topology=_THREE_CAM_TOPO,
        config=AffinityConfig(ground_gap_policy="reject", max_cost=0.9),
        ground_mapper=_MetricGround(),
    )
    assert np.isfinite(matrix.costs[0, 0]), matrix.reason(0, 0)


def test_reject_van_loai_khi_hai_quy_dao_trung_thoi_gian_ma_khong_khop_moc(rng):
    """Đối chứng: cùng khoảng thời gian, camera chồng lấn, nhưng lệch pha mốc lấy mẫu."""
    vec = l2_normalize(rng.standard_normal(DIM))
    gallery = Gallery()
    track = gallery.create(
        _walking_tracklet("cam01", 1, vec, tracklet_id=1, n_frames=9, step_ms=500)
    )
    # Dịch NỬA bước lấy mẫu: hai quỹ đạo phủ cùng khoảng thời gian nhưng không mốc nào
    # trùng nhau trong dung sai. Dịch trọn một bước (bội của 500 ms) thì chúng lại khớp
    # mốc y như cũ và test không kiểm được gì.
    lech_pha = _walking_tracklet("cam03", 1, vec, tracklet_id=2, n_frames=9, step_ms=500)
    lech_pha.ground_path = [(ts + 250, p) for ts, p in lech_pha.ground_path]
    lech_pha.start_ms, lech_pha.end_ms = lech_pha.start_ms + 250, lech_pha.end_ms + 250

    matrix = build_cost_matrix(
        [lech_pha],
        [track],
        topology=_THREE_CAM_TOPO,
        config=AffinityConfig(ground_gap_policy="reject", max_cost=0.9, ground_time_tol_ms=100),
        ground_mapper=_MetricGround(),
    )
    assert matrix.costs[0, 0] == INFEASIBLE
    assert "mốc thời gian chung" in matrix.reason(0, 0)


# --------------------------------------------------------------------------- #
# Nối hai mảnh tracklet của CÙNG một camera
# --------------------------------------------------------------------------- #

_SAME_CAM_TOPO = Topology.from_mapping({"cameras": {"cam01": {}}})


def _stitch_cost(track, tracklet, config) -> tuple[float, str]:
    matrix = build_cost_matrix(
        [tracklet],
        [track],
        topology=_SAME_CAM_TOPO,
        config=config,
        ground_mapper=_MetricGround(),
    )
    return float(matrix.costs[0, 0]), matrix.reason(0, 0)


def _shifted(tracklet, *, dt_ms: int, dx_px: float):
    """Cùng một mảnh nhưng dời theo thời gian và theo trục x (100 px = 1 m)."""
    tracklet.ground_path = [(ts + dt_ms, (x + dx_px, y)) for ts, (x, y) in tracklet.ground_path]
    tracklet.start_ms += dt_ms
    tracklet.end_ms += dt_ms
    return tracklet


def test_hai_manh_lien_tuc_cung_camera_duoc_noi(rng):
    """Mảnh sau bắt đầu ngay cạnh chỗ mảnh trước dừng → khả thi, và có thưởng khoảng cách."""
    vec = l2_normalize(rng.standard_normal(DIM))
    gallery = Gallery()
    track = gallery.create(_walking_tracklet("cam01", 1, vec, tracklet_id=1))

    # Mảnh trước kết thúc ở x = 100 + 20*8 = 260 px; mảnh sau bắt đầu 50 px (0.5 m) sau đó,
    # 1 giây sau — thừa sức đi được.
    tiep = _shifted(_walking_tracklet("cam01", 2, vec, tracklet_id=2), dt_ms=5_000, dx_px=210.0)
    cost, reason = _stitch_cost(track, tiep, AffinityConfig(max_cost=0.9))

    assert reason == ""
    assert np.isfinite(cost)


def test_hai_manh_cung_camera_cach_xa_qua_toc_do_di_bo_bi_loai(rng):
    """Cùng ngoại hình, cùng camera, nhưng nhảy 60 m trong 1 giây → không phải một người."""
    vec = l2_normalize(rng.standard_normal(DIM))
    gallery = Gallery()
    track = gallery.create(_walking_tracklet("cam01", 1, vec, tracklet_id=1))

    nhay_xa = _shifted(
        _walking_tracklet("cam01", 2, vec, tracklet_id=2), dt_ms=5_000, dx_px=6_000.0
    )
    cost, reason = _stitch_cost(track, nhay_xa, AffinityConfig(max_cost=0.9))

    assert cost == INFEASIBLE
    assert "ngân sách" in reason and "cùng cam01" in reason


def test_tat_noi_manh_thi_khoang_cach_khong_con_loai_duoc(rng):
    """Cờ `same_camera_stitch: false` phải trả về đúng hành vi cũ (chỉ ngoại hình)."""
    vec = l2_normalize(rng.standard_normal(DIM))
    gallery = Gallery()
    track = gallery.create(_walking_tracklet("cam01", 1, vec, tracklet_id=1))
    nhay_xa = _shifted(
        _walking_tracklet("cam01", 2, vec, tracklet_id=2), dt_ms=5_000, dx_px=6_000.0
    )

    cost, reason = _stitch_cost(
        track, nhay_xa, AffinityConfig(max_cost=0.9, same_camera_stitch=False)
    )

    assert np.isfinite(cost)
    assert reason == ""


def test_noi_manh_sau_khoang_ho_dai_khong_con_la_bang_chung_vi_tri(rng):
    """`evidence_max_gap_ms`: cổng vẫn cho qua, nhưng ô chỉ là "có vị trí" khi khoảng hở ngắn."""
    vec = l2_normalize(rng.standard_normal(DIM))
    gallery = Gallery()
    track = gallery.create(_walking_tracklet("cam01", 1, vec, tracklet_id=1))
    tiep = _shifted(_walking_tracklet("cam01", 2, vec, tracklet_id=2), dt_ms=5_000, dx_px=210.0)

    def build(config: AffinityConfig):
        return build_cost_matrix(
            [tiep], [track], topology=_SAME_CAM_TOPO, config=config, ground_mapper=_MetricGround()
        )

    old = build(AffinityConfig(max_cost=0.9))
    loose = build(AffinityConfig(max_cost=0.9, evidence_max_gap_ms=10_000_000))
    tight = build(AffinityConfig(max_cost=0.9, evidence_max_gap_ms=0))

    assert old.geometric is not None and old.geometric[0, 0]
    assert loose.geometric[0, 0]
    assert not tight.geometric[0, 0]
    # Chỉ đổi cờ bằng chứng, không đổi chi phí hay tính khả thi.
    assert tight.costs[0, 0] == pytest.approx(old.costs[0, 0])
    limits = tight.limits(AffinityConfig(max_cost=0.3, max_cost_geometric=0.9))
    assert limits is not None and limits[0, 0] == pytest.approx(0.3)


def test_noi_manh_bi_canh_tranh_moi_mat_ngan_sach_hinh_hoc(rng):
    """`stitch_contested_max_gap_ms`: chỉ hạ ô nối cùng camera khi hàng có ứng viên khác."""
    vec = l2_normalize(rng.standard_normal(DIM))
    gallery = Gallery()
    cu = gallery.create(_walking_tracklet("cam01", 1, vec, tracklet_id=1))
    doi_thu = gallery.create(_walking_tracklet("cam02", 7, vec, tracklet_id=3))
    tiep = _shifted(_walking_tracklet("cam01", 2, vec, tracklet_id=2), dt_ms=5_000, dx_px=210.0)
    config = AffinityConfig(max_cost=0.3, max_cost_geometric=0.9, stitch_contested_max_gap_ms=0)

    def build(tracks, cfg):
        return build_cost_matrix([tiep], tracks, config=cfg, ground_mapper=_MetricGround())

    mot_minh = build([cu], config)
    canh_tranh = build([cu, doi_thu], config)
    tat = build([cu, doi_thu], AffinityConfig(max_cost=0.3, max_cost_geometric=0.9))
    nguong_rong = build(
        [cu, doi_thu],
        AffinityConfig(max_cost=0.3, max_cost_geometric=0.9, stitch_contested_max_gap_ms=10**9),
    )

    assert mot_minh.geometric is not None and mot_minh.geometric[0, 0]
    assert canh_tranh.geometric is not None and not canh_tranh.geometric[0, 0]
    assert tat.geometric is not None and tat.geometric[0, 0]
    assert nguong_rong.geometric is not None and nguong_rong.geometric[0, 0]
    assert canh_tranh.costs[0, 0] == pytest.approx(tat.costs[0, 0])
    with pytest.raises(ValueError):
        AffinityConfig(stitch_contested_max_gap_ms=-1)
    assert (
        AffinityConfig.from_mapping(
            {"association": {"stitch_contested_max_gap_ms": 1500}}
        ).stitch_contested_max_gap_ms
        == 1500
    )


def test_noi_manh_sau_khoang_ho_dai_van_bi_loai_khi_qua_xa(rng):
    vec = l2_normalize(rng.standard_normal(DIM))
    gallery = Gallery()
    track = gallery.create(_walking_tracklet("cam01", 1, vec, tracklet_id=1))
    nhay_xa = _shifted(
        _walking_tracklet("cam01", 2, vec, tracklet_id=2), dt_ms=5_000, dx_px=6_000.0
    )
    cost, reason = _stitch_cost(track, nhay_xa, AffinityConfig(max_cost=0.9, evidence_max_gap_ms=0))
    assert cost == INFEASIBLE
    assert "ngân sách" in reason


def test_evidence_max_gap_ms_doc_tu_yaml_va_kiem_gia_tri():
    cfg = AffinityConfig.from_mapping({"association": {"evidence_max_gap_ms": 1500}})
    assert cfg.evidence_max_gap_ms == 1500
    assert AffinityConfig.from_mapping({"association": {}}).evidence_max_gap_ms is None
    with pytest.raises(ValueError):
        AffinityConfig(evidence_max_gap_ms=-1)


def test_noi_manh_khong_dung_cho_hai_manh_chong_thoi_gian(rng):
    """Chồng thời gian là việc của ràng buộc loại trừ; nối mảnh không được nói gì thêm."""
    vec = l2_normalize(rng.standard_normal(DIM))
    gallery = Gallery()
    track = gallery.create(_walking_tracklet("cam01", 1, vec, tracklet_id=1))
    chong = _walking_tracklet("cam01", 2, vec, tracklet_id=2)

    cost, reason = _stitch_cost(track, chong, AffinityConfig(max_cost=0.9))

    assert cost == INFEASIBLE
    assert "ràng buộc loại trừ" in reason


# --------------------------------------------------------------------------- #
# Ngưỡng riêng cho ô có bằng chứng vị trí (`max_cost_geometric`)
# --------------------------------------------------------------------------- #


def _similar(vec: np.ndarray, rng, cos: float) -> np.ndarray:
    """Vector đơn vị có cosine với `vec` đúng bằng `cos`."""
    noise = rng.standard_normal(vec.shape[0])
    noise -= noise.dot(vec) * vec
    noise /= np.linalg.norm(noise)
    return l2_normalize(cos * vec + np.sqrt(1 - cos**2) * noise)


def test_o_co_khoang_cach_mat_dat_duoc_danh_dau_hinh_hoc(rng):
    vec = l2_normalize(rng.standard_normal(DIM))
    gallery = Gallery()
    track = gallery.create(_tracklet("cam01", 1, start_ms=0, embedding=vec, tracklet_id=1))
    near = _tracklet("cam02", 1, start_ms=200, embedding=vec, tracklet_id=2)

    overlap = build_cost_matrix(
        [near], [track], topology=OVERLAP_TOPO, ground_mapper=_FakeGround(0.5)
    )
    assert overlap.geometric is not None and overlap.geometric[0, 0]

    # Cặp không chồng lấn: không đo khoảng cách → chỉ có ngoại hình.
    far = _tracklet("cam02", 1, start_ms=10_000, embedding=vec, tracklet_id=3)
    plain = build_cost_matrix([far], [track], topology=TOPO, ground_mapper=_FakeGround(0.5))
    assert not plain.geometric[0, 0]

    # Chồng lấn nhưng chưa hiệu chỉnh: cũng không có bằng chứng vị trí.
    blind = build_cost_matrix(
        [near], [track], topology=OVERLAP_TOPO, ground_mapper=_FakeGround(None)
    )
    assert not blind.geometric[0, 0]


def test_nguong_theo_o_chi_khi_dat_max_cost_geometric(rng):
    vec = l2_normalize(rng.standard_normal(DIM))
    gallery = Gallery()
    track = gallery.create(_tracklet("cam01", 1, start_ms=0, embedding=vec, tracklet_id=1))
    tracklet = _tracklet("cam02", 1, start_ms=200, embedding=vec, tracklet_id=2)
    matrix = build_cost_matrix(
        [tracklet], [track], topology=OVERLAP_TOPO, ground_mapper=_FakeGround(0.5)
    )
    assert matrix.limits(AffinityConfig(max_cost=0.3)) is None
    limits = matrix.limits(AffinityConfig(max_cost=0.3, max_cost_geometric=0.9))
    assert limits is not None and limits[0, 0] == pytest.approx(0.9)


def test_max_cost_geometric_doc_tu_yaml_va_kiem_gia_tri():
    cfg = AffinityConfig.from_mapping({"association": {"max_cost_geometric": 0.85}})
    assert cfg.max_cost_geometric == pytest.approx(0.85)
    assert AffinityConfig.from_mapping({"association": {}}).max_cost_geometric is None
    assert (
        AffinityConfig.from_mapping(
            {"association": {"max_cost_geometric": None}}
        ).max_cost_geometric
        is None
    )
    with pytest.raises(ValueError):
        AffinityConfig(max_cost_geometric=0.0)


def test_associator_nguong_hinh_hoc_long_hon_nguong_ngoai_hinh(rng):
    """Cùng cosine 0.5 (cost ≈ 0.5 + λ·d): cặp chồng lấn đo được vị trí thì nhận với ngưỡng
    hình học 0.9; cùng ngoại hình đó ở cặp không chồng lấn thì vẫn bị ngưỡng 0.3 chặn.
    Không đặt ngưỡng hình học thì cả hai bị chặn — hành vi cũ."""
    from mct.associator import Associator

    vec = l2_normalize(rng.standard_normal(DIM))
    other = _similar(vec, rng, 0.5)

    def run(config: AffinityConfig, topology: Topology, start_ms: int) -> bool:
        assoc = Associator(topology=topology, config=config, ground_mapper=_FakeGround(0.2))
        first = assoc.assign([_tracklet("cam01", 1, start_ms=0, embedding=vec, tracklet_id=1)])
        second = assoc.assign(
            [_tracklet("cam02", 1, start_ms=start_ms, embedding=other, tracklet_id=2)]
        )
        return second[0].global_id == first[0].global_id

    split = AffinityConfig(max_cost=0.3, max_cost_geometric=0.9)
    assert run(split, OVERLAP_TOPO, 200)  # có vị trí: nhận
    assert not run(split, TOPO, 10_000)  # chỉ ngoại hình: chặn
    assert not run(AffinityConfig(max_cost=0.3), OVERLAP_TOPO, 200)  # hành vi cũ


def test_cua_so_mem_giu_o_qua_han_khi_ngoai_hinh_du_giong(rng):
    vec = l2_normalize(rng.standard_normal(DIM))
    other = l2_normalize(rng.standard_normal(DIM))
    gallery = Gallery()
    track = gallery.create(_tracklet("cam01", 1, start_ms=0, embedding=vec, tracklet_id=1))
    late_same = _tracklet("cam02", 1, start_ms=90_000, embedding=vec, tracklet_id=2)
    late_other = _tracklet("cam02", 2, start_ms=90_000, embedding=other, tracklet_id=3)
    too_soon = _tracklet("cam02", 3, start_ms=1_000, embedding=vec, tracklet_id=4)
    soft = AffinityConfig(transit_overdue_max_cost=0.3)
    matrix = build_cost_matrix(
        [late_same, late_other, too_soon], [track], topology=TOPO, config=soft
    )

    assert matrix.costs[0, 0] == pytest.approx(0.0, abs=1e-6), "same look: kept despite the delay"
    assert not matrix.geometric[0, 0], "an overdue cell is never position evidence"
    assert matrix.costs[1, 0] == INFEASIBLE and "ô quá hạn" in matrix.reason(1, 0)
    assert matrix.costs[2, 0] == INFEASIBLE and "quá nhanh" in matrix.reason(2, 0), (
        "min_ms stays hard"
    )
    off = build_cost_matrix([late_same], [track], topology=TOPO)
    assert off.costs[0, 0] == INFEASIBLE, "null: the old hard window"
    assert AffinityConfig.from_mapping({}).transit_overdue_max_cost is None
    with pytest.raises(ValueError, match="transit_overdue_max_cost"):
        AffinityConfig(transit_overdue_max_cost=0.0)
