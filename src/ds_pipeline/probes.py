"""Pad probe trên src pad của nvtracker: NvDsBatchMeta -> FrameMessage -> Redis.

CHỈ chạy được trên máy có GPU + DeepStream runtime (CLAUDE.md §2). Import pyds ở đây
là hợp lệ — đây là package DUY NHẤT được phép.

Điểm chỉnh khoá (CLAUDE.md §5), đọc lại trước khi sửa:
  - bbox: NvDsObjectMeta.rect_params là toạ độ theo nvstreammux (đã resize theo
    streammux width/height), KHÔNG phải theo độ phân giải gốc của camera. Phải scale
    ngược bằng frame_width/frame_height gốc trước khi ghi vào Detection.
  - ts_ms: epoch milliseconds theo wall clock, không phải PTS. Lấy từ wall clock TẠI PROBE
    (≈ `t1`), KHÔNG phải từ ntp_timestamp — ntp_timestamp chỉ dùng cho `t0` trong `stamps`.
    Nên ts_ms trễ hơn lúc khung rời camera đúng `t1 - t0`: đo 67.4 ms (p99 69.4), đồng đều
    giữa các camera nên không lệch cặp (worklog 2026-09-18-23). Với RTSP thật có jitter thì
    độ trễ này hết đồng đều — chưa đo; đổi sang `t0` khi đó, và ghi lại fixture cũ lệch mốc.
  - embedding: lấy từ user meta của nvtracker (đường A, CLAUDE.md §11). Chi tiết phụ
    thuộc phiên bản DeepStream nằm gọn trong `ds_pipeline/reid_meta.py` — sửa ở đó,
    không rải rác trong probe.
  - stamps: hai mốc đầu của chuỗi đo độ trễ (`common/latency.py`). `t0` = lúc khung rời
    camera/NVDEC (`ntp_timestamp`), `t1` = lúc probe làm xong. Đây là chỗ DUY NHẤT đo
    được `t0`, vì sau probe thì buffer gốc không còn. Chi phí: hai lần gọi đồng hồ và
    một dict ba phần tử cho mỗi khung — không đáng kể so với suy luận, nhưng vẫn nằm
    trên luồng streaming nên KHÔNG thêm gì nặng hơn vào đây.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

import gi
import pyds

gi.require_version("Gst", "1.0")
from gi.repository import Gst  # noqa: E402

from common.latency import (  # noqa: E402
    T0_CAPTURE,
    T0_IS_NTP,
    T1_PROBE,
    capture_ms,
    now_ms,
)
from common.logging import get_logger  # noqa: E402
from common.schema import Detection, FrameMessage, l2_normalize  # noqa: E402
from ds_pipeline.reid_meta import extract_reid_embedding  # noqa: E402

log = get_logger(__name__)

FrameSink = Callable[[FrameMessage], None]


@dataclass(slots=True, frozen=True)
class CameraGeometry:
    """Kích thước gốc của một camera — để scale ngược bbox từ toạ độ streammux."""

    cam_id: str
    width: int
    height: int


def _scale_bbox(
    rect: pyds.NvBoundingBox,
    mux_w: int,
    mux_h: int,
    cam_w: int,
    cam_h: int,
) -> tuple[float, float, float, float]:
    """rect_params theo toạ độ streammux -> (x, y, w, h) theo độ phân giải camera gốc.

    nvstreammux resize giữ tỉ lệ + letterbox khi enable-padding=1, hoặc kéo méo khi =0.
    Ở đây giả định enable-padding=0 (kéo méo, không viền đen) — khớp streams.yaml mặc
    định. Nếu bật padding, hàm này phải trừ thêm offset viền trước khi scale.
    """
    sx = cam_w / mux_w
    sy = cam_h / mux_h
    return (rect.left * sx, rect.top * sy, rect.width * sx, rect.height * sy)


def make_ingress_counter(
    cam_ids: dict[int, str],
) -> tuple[Callable[[Gst.Pad, Gst.PadProbeInfo, object], Gst.PadProbeReturn], Counter[str]]:
    """Probe for nvstreammux's src pad: counts frames per camera BEFORE any leaky queue.

    Compared with the frames that reach the tracker probe this gives the frames the queues
    dropped (a leaky queue gives no signal of its own).
    """
    counts: Counter[str] = Counter()

    def probe(_pad: Gst.Pad, info: Gst.PadProbeInfo, _user_data: object) -> Gst.PadProbeReturn:
        buf = info.get_buffer()
        if buf is not None:
            l_frame = pyds.gst_buffer_get_nvds_batch_meta(hash(buf)).frame_meta_list
            while l_frame is not None:
                meta = pyds.NvDsFrameMeta.cast(l_frame.data)
                counts[cam_ids.get(meta.source_id, str(meta.source_id))] += 1
                l_frame = l_frame.next
        return Gst.PadProbeReturn.OK

    return probe, counts


def make_probe(
    geometries: dict[int, CameraGeometry],
    mux_width: int,
    mux_height: int,
    sink: FrameSink,
    person_class_id: int = 0,
) -> Callable[[Gst.Pad, Gst.PadProbeInfo, object], Gst.PadProbeReturn]:
    """Trả về hàm probe gắn vào src pad của nvtracker.

    `geometries` ánh xạ source_id (index streammux, ổn định trong một phiên chạy) ->
    CameraGeometry mang cam_id thật + độ phân giải gốc. Một FrameMessage phát ra cho
    mỗi frame của mỗi camera có trong batch.

    `person_class_id` là chỉ số lớp người THEO NHÃN CỦA DETECTOR (YOLO11 COCO: 0,
    PeopleNet Transformer: 1). Detection ra khỏi probe luôn mang `CLASS_PERSON` của
    schema, nên đổi detector không đổi contract (CLAUDE.md §2 quy tắc 2).
    """

    def probe(pad: Gst.Pad, info: Gst.PadProbeInfo, _user_data: object) -> Gst.PadProbeReturn:
        gst_buffer = info.get_buffer()
        if gst_buffer is None:
            return Gst.PadProbeReturn.OK

        batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(gst_buffer))
        l_frame = batch_meta.frame_meta_list
        while l_frame is not None:
            frame_meta = pyds.NvDsFrameMeta.cast(l_frame.data)
            geom = geometries.get(frame_meta.source_id)
            if geom is None:
                log.warning("source_id %d không có trong cấu hình camera, bỏ qua frame")
                l_frame = l_frame.next
                continue

            # ts_ms = wall-clock tại probe, trễ hơn lúc khung rời camera `t1 - t0` (xem docstring
            # module) — đủ cho fixture/dev, KHÔNG phải mốc chụp chính xác cho đối chiếu đa camera.
            probe_ms = now_ms()
            ts_ms = int(probe_ms)

            # t0 lấy TRƯỚC khi duyệt object: mốc phải là lúc khung tới, không phải lúc
            # duyệt xong. Không có ntp_timestamp thì t0 = t1 và cột `t1-t0` ra 0 ms —
            # `t0_is_ntp` cho biết đó là "chưa đo được" chứ không phải "tức thời".
            t0_ms, t0_source = capture_ms(getattr(frame_meta, "ntp_timestamp", 0) or 0, probe_ms)

            detections: list[Detection] = []
            l_obj = frame_meta.obj_meta_list
            while l_obj is not None:
                obj_meta = pyds.NvDsObjectMeta.cast(l_obj.data)
                if obj_meta.class_id == person_class_id:
                    bbox = _scale_bbox(
                        obj_meta.rect_params, mux_width, mux_height, geom.width, geom.height
                    )
                    raw_emb = extract_reid_embedding(obj_meta)
                    embedding = l2_normalize(raw_emb) if raw_emb is not None else None
                    detections.append(
                        Detection(
                            local_track_id=int(obj_meta.object_id),
                            bbox=bbox,
                            confidence=float(obj_meta.confidence),
                            embedding=embedding,
                        )
                    )
                l_obj = l_obj.next

            msg = FrameMessage(
                cam_id=geom.cam_id,
                frame_id=int(frame_meta.frame_num),
                ts_ms=ts_ms,
                frame_pts_ns=int(gst_buffer.pts),
                frame_width=geom.width,
                frame_height=geom.height,
                detections=detections,
            )
            msg.embed_dim = msg.infer_embed_dim()
            # t1 đóng sau khi đã trích xong embedding: đoạn t1-t0 mới bao trọn phần
            # detect + track + ReID mà ta muốn quy trách nhiệm.
            msg.stamps = {
                T0_CAPTURE: t0_ms,
                T0_IS_NTP: 1.0 if t0_source == "ntp" else 0.0,
                T1_PROBE: now_ms(),
            }
            sink(msg)

            l_frame = l_frame.next

        return Gst.PadProbeReturn.OK

    return probe
