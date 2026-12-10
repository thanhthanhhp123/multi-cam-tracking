"""Test các file cấu hình nvinfer trong `configs/pipeline/`.

Chạy được trên máy không GPU: chỉ đọc file `.txt` bằng `configparser`, không đụng tới
DeepStream. Lý do có bộ test này: từ M2 (2026-09-04) đồ án dùng THẲNG weight YOLO11s gốc
COCO 80 lớp thay vì fine-tune một head 1 lớp, nên việc "chỉ lấy người" nằm hoàn toàn trong
khối `[class-attrs-*]`. Xoá nhầm khối đó thì pipeline vẫn chạy, vẫn ra số FPS đẹp, chỉ có
điều nvtracker đi bám cả ô tô và ghế — một lỗi không có triệu chứng, đúng loại mà test
cấu hình sinh ra để chặn.
"""

from __future__ import annotations

import configparser
from pathlib import Path

import pytest
import yaml

# Lớp person trong labels.txt của COCO — trùng CLASS_PERSON mà probes.py lọc lần hai.
PERSON_CLASS_ID = 0

# Một file config nvinfer cho mỗi batch size: engine TensorRT gắn chặt với batch, và
# nvinfer chỉ nạp lại engine đã build khi `model-engine-file` trùng đúng tên.
# Mỗi họ: một model, nhiều batch. YOLO26 (phiên 32) là ablation cho tầng detector.
PGIE_FAMILIES = {
    "yolo11": {
        "config_infer_yolo11.txt": 1,
        "config_infer_yolo11_b3.txt": 3,
        "config_infer_yolo11_b4.txt": 4,
        "config_infer_yolo11_b7.txt": 7,
    },
    "yolo26": {
        "config_infer_yolo26_b4.txt": 4,
        "config_infer_yolo26_b7.txt": 7,
    },
}
PGIE_BATCHES = {name: batch for fam in PGIE_FAMILIES.values() for name, batch in fam.items()}
PGIE_CONFIGS = sorted(PGIE_BATCHES)
PGIE_FAMILY_PATHS = {
    fam: {f"configs/pipeline/{name}" for name in names} for fam, names in PGIE_FAMILIES.items()
}


@pytest.fixture(scope="module")
def pipeline_dir(repo_root: Path) -> Path:
    return repo_root / "configs" / "pipeline"


def _read(path: Path) -> configparser.ConfigParser:
    parser = configparser.ConfigParser(inline_comment_prefixes=("#",))
    parser.read(path, encoding="utf-8")
    return parser


@pytest.fixture(params=PGIE_CONFIGS)
def pgie(request: pytest.FixtureRequest, pipeline_dir: Path) -> configparser.ConfigParser:
    return _read(pipeline_dir / request.param)


def test_chi_lop_person_qua_duoc_nguong(pgie: configparser.ConfigParser) -> None:
    """Mặc định mọi lớp bị chặn, chỉ lớp 0 được hạ ngưỡng xuống mức dùng thật."""
    mac_dinh = pgie.getfloat("class-attrs-all", "pre-cluster-threshold")
    person = pgie.getfloat(f"class-attrs-{PERSON_CLASS_ID}", "pre-cluster-threshold")

    # confidence luôn thuộc [0, 1] nên ngưỡng >= 1.0 là không lớp nào vượt qua được.
    assert mac_dinh >= 1.0
    assert 0.0 < person < 1.0


def test_khong_co_lop_nao_khac_duoc_mo(pgie: configparser.ConfigParser) -> None:
    """Chặn việc lỡ thêm `[class-attrs-2]` (car) rồi quên mất."""
    duoc_phep = {"class-attrs-all", f"class-attrs-{PERSON_CLASS_ID}"}
    mo_them = [s for s in pgie.sections() if s.startswith("class-attrs-") and s not in duoc_phep]
    assert mo_them == []


def test_so_lop_khop_voi_labels(pgie: configparser.ConfigParser, repo_root: Path) -> None:
    """`num-detected-classes` mô tả đầu ra ONNX (80 lớp COCO), không phải số lớp ta cần.

    Bỏ qua nếu `models/` chưa có (gitignored — máy dev có thể chưa kéo weight về).
    """
    labels = repo_root / "models" / "detector" / "labels.txt"
    if not labels.exists():
        pytest.skip("models/detector/labels.txt chưa có trên máy này (gitignored)")

    ten_lop = [d for d in labels.read_text(encoding="utf-8").splitlines() if d.strip()]
    assert pgie.getint("property", "num-detected-classes") == len(ten_lop)
    assert ten_lop[PERSON_CLASS_ID] == "person"


def test_moi_ban_config_chi_khac_batch_va_ten_engine(pipeline_dir: Path) -> None:
    """Mọi bản phải trỏ cùng ONNX/labels/parser — chỉ khác batch size và tên engine.

    Lệch một trong những khoá đó là đo FPS 4 hay 7 luồng trên một model khác với 1 luồng,
    và bảng số liệu chương 6 mất giá trị so sánh.
    """
    for family in PGIE_FAMILIES.values():
        goc = _read(pipeline_dir / min(family))["property"]
        for ten, batch in sorted(family.items()):
            prop = _read(pipeline_dir / ten)["property"]
            for khoa in (
                "onnx-file",
                "labelfile-path",
                "custom-lib-path",
                "parse-bbox-func-name",
                "network-mode",
                "num-detected-classes",
                "cluster-mode",
            ):
                assert goc[khoa] == prop[khoa], f"{khoa} lệch ở {ten}"

            assert prop["batch-size"] == str(batch), ten
            # Tên engine PHẢI mang đúng batch: đây là thứ quyết định engine có được nạp lại
            # hay build lại ~4 phút mỗi lần chạy.
            assert f"_b{batch}_" in prop["model-engine-file"], ten


@pytest.mark.parametrize("batch", [4, 7])
def test_yolo26_chi_khac_yolo11_o_model_va_cluster_mode(pipeline_dir: Path, batch: int) -> None:
    """So detector chỉ công bằng khi MỌI thứ khác giống hệt: tiền xử lý, parser, ngưỡng.

    YOLO26 dùng head một-một nên tắt gom cụm (cluster-mode=4, khuyến nghị DeepStream-Yolo);
    đo CPU 2026-10-02: bật NMS chỉ đổi 2% số hộp (docs/worklog/2026-10-02-32-*).
    """
    y11 = _read(pipeline_dir / f"config_infer_yolo11_b{batch}.txt")
    y26 = _read(pipeline_dir / f"config_infer_yolo26_b{batch}.txt")

    khac = {k for k in y11["property"] if y11["property"][k] != y26["property"].get(k)}
    assert khac == {"onnx-file", "model-engine-file", "cluster-mode"}
    assert y26["property"]["onnx-file"].endswith("/yolo26s.onnx")
    assert y11["property"]["cluster-mode"] == "2" and y26["property"]["cluster-mode"] == "4"
    assert set(y26["property"]) == set(y11["property"])
    for section in ("class-attrs-all", f"class-attrs-{PERSON_CLASS_ID}"):
        assert dict(y26[section]) == dict(y11[section]), section


# --------------------------------------------------------------------------------------
# Tracker + ReID (M3)
# --------------------------------------------------------------------------------------
#
# `config_tracker_*.yml` mở đầu bằng chỉ thị `%YAML:1.0` của OpenCV FileStorage, không
# phải YAML hợp lệ — PyYAML từ chối. Cắt bỏ dòng chỉ thị rồi parse phần còn lại (đúng là
# YAML thuần).

TRACKER_PERF = "config_tracker_NvDCF_perf.yml"
TRACKER_REID = "config_tracker_NvDCF_reid.yml"

# osnet_x1_0 trả feature 512 chiều (xác nhận trên chính file ONNX: output ('features',
# ['batch', 512])). Model resnet50_market1501 kèm DeepStream là 256 — khác model, khác số.
OSNET_FEATURE_SIZE = 512


def _read_tracker(path: Path) -> dict:
    noi_dung = "\n".join(
        d for d in path.read_text(encoding="utf-8").splitlines() if not d.startswith("%")
    )
    return yaml.safe_load(noi_dung)


@pytest.fixture(scope="module")
def tracker_reid(pipeline_dir: Path) -> dict:
    return _read_tracker(pipeline_dir / TRACKER_REID)


def test_reid_duoc_bat_va_xuat_ra_metadata(tracker_reid: dict) -> None:
    """Thiếu `outputReidTensor` là lỗi kinh điển: tracker vẫn trích embedding và vẫn dùng
    nội bộ, nhưng KHÔNG gắn vào user meta — probe đọc ra None và cả pipeline chạy
    "thành công" mà không sinh ra dữ liệu nào cho src/mct."""
    reid = tracker_reid["ReID"]
    assert reid["reidType"] != 0
    assert reid["outputReidTensor"] == 1


def test_kich_thuoc_feature_khop_osnet(tracker_reid: dict) -> None:
    assert tracker_reid["ReID"]["reidFeatureSize"] == OSNET_FEATURE_SIZE


def test_tien_xu_ly_khop_duong_onnx_o_may_dev(tracker_reid: dict) -> None:
    """Hai đường sinh embedding phải cùng tiền xử lý, nếu không so cosine giữa chúng là vô nghĩa.

    Đường 1: pipeline DeepStream (file config này).
    Đường 2: `tools/reid_onnx.py` trên máy dev — thứ đã sinh fixture WildTrack và là chỗ
    ngưỡng `max_cost` trong configs/mct.yaml được chỉnh.
    """
    from tools import reid_onnx

    reid = tracker_reid["ReID"]

    assert reid["inferDims"] == [3, reid_onnx.INPUT_H, reid_onnx.INPUT_W]
    assert reid["inputOrder"] == 0  # NCHW, như batch của reid_onnx
    assert reid["colorFormat"] == 0  # RGB — reid_onnx đảo BGR->RGB trước khi chuẩn hoá

    # reid_onnx resize thẳng bằng cv2.resize, KHÔNG letterbox giữ tỉ lệ.
    assert reid["keepAspc"] == 0

    # y = netScaleFactor * (x - offset) với x là pixel 0..255, so với
    # (x/255 - mean) / std của reid_onnx  =>  offset = 255*mean, scale = 1/(255*std).
    mean = reid_onnx._IMAGENET_MEAN.reshape(-1)
    assert reid["offsets"] == pytest.approx((255.0 * mean).tolist(), abs=1e-3)

    # netScaleFactor là MỘT số vô hướng trong khi std của ImageNet khác nhau theo kênh —
    # buộc phải dùng std trung bình. Test ghim sai số đó lại để nó là lựa chọn có ý thức,
    # không phải thứ trôi đi lúc nào không hay.
    std_tb = float(reid_onnx._IMAGENET_STD.reshape(-1).mean())
    assert reid["netScaleFactor"] == pytest.approx(1.0 / (255.0 * std_tb), rel=2e-3)


def test_hai_config_tracker_chi_khac_khoi_reid(pipeline_dir: Path) -> None:
    """Chênh lệch FPS đo được giữa hai file phải quy về đúng một biến: ReID bật hay tắt."""
    perf = _read_tracker(pipeline_dir / TRACKER_PERF)
    reid = _read_tracker(pipeline_dir / TRACKER_REID)

    bo_qua = {"ReID", "TrajectoryManagement"}  # TrajectoryManagement chứa tham số re-assoc của ReID
    assert {k: v for k, v in perf.items() if k not in bo_qua} == {
        k: v for k, v in reid.items() if k not in bo_qua
    }


def test_streams_reid_chi_khac_streams_multi_o_config_tracker(pipeline_dir: Path) -> None:
    """Cặp đối chứng để đo chi phí ReID: mọi thứ khác phải giống hệt."""
    multi = yaml.safe_load((pipeline_dir / "streams_multi.yaml").read_text(encoding="utf-8"))
    reid = yaml.safe_load((pipeline_dir / "streams_reid.yaml").read_text(encoding="utf-8"))

    assert multi["sources"] == reid["sources"]
    assert multi["streammux"] == reid["streammux"]
    assert multi["pgie"] == reid["pgie"]
    assert multi["sink"] == reid["sink"]

    khac = {k for k in multi["tracker"] if multi["tracker"][k] != reid["tracker"][k]}
    assert khac == {"ll_config_file"}
    assert reid["tracker"]["ll_config_file"].endswith(TRACKER_REID)


# --------------------------------------------------------------------------------------
# WildTrack qua pipeline DeepStream (configs/demo/streams_wildtrack.yaml)
# --------------------------------------------------------------------------------------
#
# Cấu hình này tồn tại để trả lời câu hỏi treo của M3: ngưỡng `max_cost` chỉnh trên
# embedding của đường ONNX Runtime có chuyển sang đường DeepStream không. Nó chỉ trả lời
# được nếu hai bên cùng nhịp thời gian và cùng bộ camera — đó là thứ các test dưới canh.


@pytest.fixture(scope="module")
def streams_wildtrack(repo_root: Path) -> dict:
    path = repo_root / "configs" / "demo" / "streams_wildtrack.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_wildtrack_du_7_camera_va_cam_id_khop_ten_file(streams_wildtrack: dict) -> None:
    """cam_id phải khớp tên file video, nếu không là hoán vị camera — sai mà không lỗi.

    Hoán vị camera làm ràng buộc homography sai hoàn toàn trong khi pipeline chạy bình
    thường và điểm số chỉ tụt một cách khó hiểu.
    """
    sources = streams_wildtrack["sources"]
    assert [s["cam_id"] for s in sources] == [f"cam{i:02d}" for i in range(1, 8)]
    for s in sources:
        assert s["uri"].endswith(f"/{s['cam_id']}.mp4"), s


def test_wildtrack_phat_dung_toc_do_that(streams_wildtrack: dict) -> None:
    """`sink.sync` PHẢI true. Chạy hết tốc lực thì 400 khung dồn vào vài giây ts_ms, cửa
    sổ gán 1000 ms của src/mct nuốt trọn cả đoạn và ràng buộc thời gian mất nghĩa."""
    assert streams_wildtrack["sink"]["sync"] is True


def test_wildtrack_dung_engine_dung_batch(streams_wildtrack: dict) -> None:
    n_luong = len(streams_wildtrack["sources"])
    assert PGIE_BATCHES[Path(streams_wildtrack["pgie"]["config_file"]).name] == n_luong


def test_wildtrack_bat_reid(streams_wildtrack: dict) -> None:
    """Không có ReID thì cả thí nghiệm vô nghĩa: thứ đang đo chính là embedding."""
    assert streams_wildtrack["tracker"]["ll_config_file"].endswith(TRACKER_REID)


def test_wildtrack_streammux_giong_ban_4_luong(streams_wildtrack: dict, pipeline_dir: Path) -> None:
    """Cùng streammux với streams_reid.yaml: bbox scale ngược trong probe phụ thuộc kích
    thước này, và độ phân giải tracker quyết định chất lượng crop đưa vào ReID."""
    reid = yaml.safe_load((pipeline_dir / "streams_reid.yaml").read_text(encoding="utf-8"))
    assert streams_wildtrack["streammux"] == reid["streammux"]
    assert streams_wildtrack["tracker"]["width"] == reid["tracker"]["width"]
    assert streams_wildtrack["tracker"]["height"] == reid["tracker"]["height"]


def test_wildtrack_cam_id_khop_topology_demo(streams_wildtrack: dict, repo_root: Path) -> None:
    """cam_id phải trùng key trong wildtrack.topology.yaml, nếu không mọi tracklet rơi vào
    nhánh "camera lạ" và thành phần hình học bị bỏ qua im lặng (phiên 9, quyết định 3)."""
    topo = yaml.safe_load(
        (repo_root / "configs" / "demo" / "wildtrack.topology.yaml").read_text(encoding="utf-8")
    )
    assert {s["cam_id"] for s in streams_wildtrack["sources"]} == set(topo["cameras"])


def test_streams_latency_chi_khac_streams_reid_o_sink_sync(pipeline_dir: Path) -> None:
    """Config đo độ trễ = config đo FPS + `sync: true`, không khác gì nữa.

    Hai file này sinh ra hai bảng số của chương 6 (FPS và độ trễ). Lệch thêm một khoá nào
    khác là hai bảng đó nói về hai hệ thống khác nhau mà không ai nhận ra.
    """
    reid = yaml.safe_load((pipeline_dir / "streams_reid.yaml").read_text(encoding="utf-8"))
    latency = yaml.safe_load((pipeline_dir / "streams_latency.yaml").read_text(encoding="utf-8"))

    assert latency["sources"] == reid["sources"]
    assert latency["streammux"] == reid["streammux"]
    assert latency["pgie"] == reid["pgie"]
    assert latency["tracker"] == reid["tracker"]

    assert reid["sink"]["sync"] is False
    assert latency["sink"]["sync"] is True


# --------------------------------------------------------------------------------------
# PeopleNet Transformer (phiên 30, docs/worklog/2026-09-28-30-*)
# --------------------------------------------------------------------------------------
#
# Đổi detector đem theo ba lỗi không triệu chứng, cả ba đã lộ ra khi chạy thử ONNX trên
# CPU (tools/check_peoplenet_cpu.py) hoặc khi đọc mã nguồn nvinfer:
#   1. người là lớp 1 chứ không phải 0 -> probe lọc sai lớp thì bỏ sạch hộp;
#   2. chuẩn hoá 1/255 (theo thẻ NGC) thay vì ImageNet -> recall 22/33 tụt còn 2/33;
#   3. topk=20 (config mẫu NVIDIA) cắt mất người ở khung đông, kể cả khi không gom cụm.

PNT_CONFIGS = (
    "config_infer_peoplenet_transformer.txt",
    "config_infer_peoplenet_transformer_v2.txt",
)
PNT_LABELS = ["BG", "Person", "Face", "Bag"]
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


@pytest.fixture(params=PNT_CONFIGS)
def pnt(request: pytest.FixtureRequest, pipeline_dir: Path) -> configparser.ConfigParser:
    return _read(pipeline_dir / request.param)


def _lop_nguoi_cua_pgie(cfg: configparser.ConfigParser) -> int:
    """Lớp DUY NHẤT lọt qua được nvinfer: không nằm trong filter-out-class-ids và có
    pre-cluster-threshold < 1. Dùng chung cho cả kiểu chặn lớp của YOLO (ngưỡng 1.0) lẫn
    kiểu của PeopleNet (filter-out-class-ids)."""
    prop = cfg["property"]
    n = int(prop["num-detected-classes"])
    bi_loc = {int(x) for x in prop.get("filter-out-class-ids", "").split(";") if x.strip()}
    mac_dinh = cfg.getfloat("class-attrs-all", "pre-cluster-threshold")

    def nguong(c: int) -> float:
        muc = f"class-attrs-{c}"
        return cfg.getfloat(muc, "pre-cluster-threshold") if cfg.has_section(muc) else mac_dinh

    qua = [c for c in range(n) if c not in bi_loc and nguong(c) < 1.0]
    assert len(qua) == 1, f"phải đúng một lớp lọt qua nvinfer, thấy {qua}"
    return qua[0]


def test_pnt_chi_lop_nguoi_lot_qua(pnt: configparser.ConfigParser) -> None:
    assert _lop_nguoi_cua_pgie(pnt) == PNT_LABELS.index("Person")


def test_pnt_chuan_hoa_imagenet(pnt: configparser.ConfigParser) -> None:
    """y = net-scale-factor * (x - offset), x là pixel 0..255 RGB. Một hệ số vô hướng nên
    dùng std trung bình, giống config tracker ReID ở trên."""
    prop = pnt["property"]
    offsets = [float(x) for x in prop["offsets"].split(";")]
    assert offsets == pytest.approx([255.0 * m for m in _IMAGENET_MEAN], abs=1e-3)
    std_tb = sum(_IMAGENET_STD) / len(_IMAGENET_STD)
    assert float(prop["net-scale-factor"]) == pytest.approx(1.0 / (255.0 * std_tb), rel=2e-3)
    assert prop["model-color-format"] == "0"  # RGB


def test_pnt_topk_khong_cat_nguoi(pnt: configparser.ConfigParser) -> None:
    """nvinfer cắt top-k theo lớp cả khi cluster-mode=4. 200 = keep_top_k của parser."""
    assert pnt["property"]["cluster-mode"] == "4"
    assert pnt.getint("class-attrs-all", "topk") >= 200


def test_pnt_ten_engine_theo_quy_uoc_nvinfer(pnt: configparser.ConfigParser) -> None:
    """nvinfer tự build thì ghi engine ra <onnx-file>_b<N>_gpu0_fp16.engine. Khai đúng tên đó
    thì lần sau nạp lại, không build lại."""
    prop = pnt["property"]
    assert prop["network-mode"] == "2"
    engine = f"{prop['onnx-file']}_b{prop['batch-size']}_gpu0_fp16.engine"
    assert prop["model-engine-file"] == engine


def test_pnt_hai_ban_chi_khac_file_onnx(pipeline_dir: Path) -> None:
    """So v1 với v2 phải là so đúng một biến: file ONNX."""
    v1, v2 = (_read(pipeline_dir / ten) for ten in PNT_CONFIGS)
    khac_ten_file = {"onnx-file", "model-engine-file"}
    assert {k: v for k, v in v1["property"].items() if k not in khac_ten_file} == {
        k: v for k, v in v2["property"].items() if k not in khac_ten_file
    }
    assert v1.sections() == v2.sections()
    for muc in v1.sections():
        if muc != "property":
            assert dict(v1[muc]) == dict(v2[muc]), muc
    assert v1["property"]["onnx-file"] != v2["property"]["onnx-file"]


def test_pnt_labels(repo_root: Path) -> None:
    """Bỏ qua nếu `models/` chưa có (gitignored)."""
    labels = repo_root / "models" / "detector" / "peoplenet_transformer" / "labels.txt"
    if not labels.exists():
        pytest.skip("models/detector/peoplenet_transformer/labels.txt chưa có (gitignored)")
    dong = labels.read_text(encoding="utf-8").splitlines()
    assert [d.strip() for d in dong if d.strip()] == PNT_LABELS


def _moi_file_streams(repo_root: Path) -> list[Path]:
    return [
        path
        for sub in ("pipeline", "demo", "lab")
        for path in sorted((repo_root / "configs" / sub).glob("streams*.yaml"))
    ]


def test_person_class_id_khop_lop_lot_qua_pgie(repo_root: Path) -> None:
    """Lớp mà probe giữ (`pgie.person_class_id`, mặc định 0) phải đúng là lớp duy nhất mà
    nvinfer cho qua. Lệch là fixture rỗng, hoặc probe giữ nhầm mặt/túi."""
    files = _moi_file_streams(repo_root)
    assert len(files) >= 6
    for path in files:
        pgie = yaml.safe_load(path.read_text(encoding="utf-8")).get("pgie") or {}
        if "config_file" not in pgie:
            continue
        cfg = _read(repo_root / pgie["config_file"])
        assert pgie.get("person_class_id", 0) == _lop_nguoi_cua_pgie(cfg), path.name


@pytest.mark.parametrize("tag", ["pnt", "pnt2"])
def test_wildtrack_pnt_chi_khac_o_pgie(tag: str, streams_wildtrack: dict, repo_root: Path) -> None:
    """Chênh HOTA so với YOLO11s phải quy về đúng một biến: detector."""
    path = repo_root / "configs" / "demo" / f"streams_wildtrack_{tag}.yaml"
    moi = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert {k: v for k, v in moi.items() if k != "pgie"} == {
        k: v for k, v in streams_wildtrack.items() if k != "pgie"
    }
    cfg = _read(repo_root / moi["pgie"]["config_file"])
    assert cfg.getint("property", "batch-size") == len(moi["sources"])


@pytest.mark.parametrize("tag", ["pnt", "pnt2"])
def test_streams_reid_pnt_chi_khac_o_pgie(tag: str, pipeline_dir: Path) -> None:
    """Bảng FPS 4 luồng: chênh lệch so với YOLO11s phải là chi phí của detector, không gì khác."""
    reid = yaml.safe_load((pipeline_dir / "streams_reid.yaml").read_text(encoding="utf-8"))
    moi = yaml.safe_load((pipeline_dir / f"streams_reid_{tag}.yaml").read_text(encoding="utf-8"))
    assert {k: v for k, v in moi.items() if k != "pgie"} == {
        k: v for k, v in reid.items() if k != "pgie"
    }
    assert moi["pgie"]["config_file"].endswith(PNT_CONFIGS[0 if tag == "pnt" else 1])


def test_streams_lab_chi_khac_streams_reid_o_nguon_va_sync(pipeline_dir: Path) -> None:
    """Dữ liệu tự thu (M6) phải đi đúng đường đã đo ở M3/M5 (cùng tracker ReID, cùng
    streammux, cùng model detector) — khác ở nguồn file, `sync: true` bắt buộc, và batch của
    engine theo số camera (3 camera IP từ 2026-10-12)."""
    lab = yaml.safe_load(
        (pipeline_dir.parent / "lab" / "streams_lab.yaml").read_text(encoding="utf-8")
    )
    reid = yaml.safe_load((pipeline_dir / "streams_reid.yaml").read_text(encoding="utf-8"))
    assert lab["sink"]["sync"] is True
    for key in ("streammux", "tracker"):
        assert lab[key] == reid[key], key
    assert [s["cam_id"] for s in lab["sources"]] == ["cam01", "cam02", "cam03"]
    assert all("${LAB_SESSION}" in s["uri"] for s in lab["sources"])
    # builder.py đặt batch = số nguồn; engine khai trong config phải cùng batch, không thì
    # mỗi lần chạy build lại engine (~4 phút tiền thuê GPU).
    pgie = _read(pipeline_dir.parent.parent / lab["pgie"]["config_file"])
    assert pgie.getint("property", "batch-size") == len(lab["sources"])
    assert lab["pgie"]["config_file"] in PGIE_FAMILY_PATHS["yolo11"]


def test_queues_mac_dinh_tat(repo_root: Path) -> None:
    import yaml

    raw = yaml.safe_load((repo_root / "configs/lab/streams_lab.yaml").read_text(encoding="utf8"))
    assert raw["queues"]["enabled"] is False
    assert raw["queues"]["max_size_buffers"] >= 1
