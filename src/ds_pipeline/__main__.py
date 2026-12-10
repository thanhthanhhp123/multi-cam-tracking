"""Entrypoint M1: file/RTSP -> YOLO -> nvtracker -> probe -> in ra console hoặc Redis.

    python -m ds_pipeline --config configs/pipeline/streams.yaml
    python -m ds_pipeline --config configs/pipeline/streams.yaml --publish
    python -m ds_pipeline --config configs/pipeline/streams_multi.yaml --stats

Không --publish: chỉ in message ra console (đúng mục tiêu M1, CLAUDE.md §9). Có
--publish: đẩy lên Redis qua FramePublisher — dùng khi đã sẵn sàng ghi fixture (M3).
--stats: không in từng frame, chỉ đếm và báo cáo throughput lúc kết thúc — con số đo
được mới là của pipeline chứ không phải của việc ghi log (CLAUDE.md §7).
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import gi

gi.require_version("Gst", "1.0")
from gi.repository import GLib, Gst  # noqa: E402

from common.logging import get_logger  # noqa: E402
from common.schema import FrameMessage  # noqa: E402
from ds_pipeline.builder import build_pipeline, load_pipeline_config  # noqa: E402
from ds_pipeline.probes import CameraGeometry, make_ingress_counter, make_probe  # noqa: E402
from ds_pipeline.watchdog import EXIT_STALLED, FrameWatchdog  # noqa: E402

log = get_logger(__name__)


def _print_sink(msg: FrameMessage) -> None:
    dets = ", ".join(
        f"id={d.local_track_id} conf={d.confidence:.2f} bbox={tuple(round(v) for v in d.bbox)}"
        for d in msg.detections
    )
    log.info(
        "[%s] frame=%d ts_ms=%d embed_dim=%d n_det=%d %s",
        msg.cam_id,
        msg.frame_id,
        msg.ts_ms,
        msg.embed_dim,
        len(msg.detections),
        dets,
    )


class _StatsSink:
    """Đếm frame/detection theo camera và báo cáo throughput khi pipeline kết thúc.

    Đồng hồ bắt đầu tính từ MESSAGE ĐẦU TIÊN, không phải từ lúc gọi set_state(PLAYING):
    lần chạy đầu còn phải build engine TensorRT (vài phút), gộp vào sẽ ra FPS vô nghĩa.
    """

    def __init__(self, inner=None) -> None:
        self._inner = inner
        self.frames: Counter[str] = Counter()
        self.detections: Counter[str] = Counter()
        self.embed_dims: set[int] = set()
        self.first_ts: float | None = None
        self.last_ts: float | None = None

    def __call__(self, msg: FrameMessage) -> None:
        now = time.perf_counter()
        if self.first_ts is None:
            self.first_ts = now
        self.last_ts = now
        self.frames[msg.cam_id] += 1
        self.detections[msg.cam_id] += len(msg.detections)
        self.embed_dims.add(msg.embed_dim)
        if self._inner is not None:
            self._inner(msg)

    @property
    def elapsed_s(self) -> float:
        if self.first_ts is None or self.last_ts is None:
            return 0.0
        return self.last_ts - self.first_ts

    def report(self, ingress: Counter[str] | None = None) -> None:
        if ingress:
            lost = {c: ingress[c] - self.frames[c] for c in sorted(ingress)}
            log.info(
                "queue leaky: %d khung vào, %d ra probe, %d bị bỏ (%s)",
                sum(ingress.values()),
                sum(self.frames.values()),
                sum(lost.values()),
                ", ".join(f"{c} {n}" for c, n in lost.items()),
            )
        total_frames = sum(self.frames.values())
        elapsed = self.elapsed_s
        if not total_frames or elapsed <= 0:
            log.warning("không có frame nào đi qua probe — không báo cáo được throughput")
            return

        log.info(
            "throughput: %d frame / %.2f s = %.1f FPS gộp trên %d luồng "
            "(embed_dim=%s, tổng %d detection)",
            total_frames,
            elapsed,
            total_frames / elapsed,
            len(self.frames),
            sorted(self.embed_dims),
            sum(self.detections.values()),
        )
        for cam_id in sorted(self.frames):
            frames = self.frames[cam_id]
            log.info(
                "  %s: %d frame, %.1f FPS, %d detection (%.2f/frame)",
                cam_id,
                frames,
                frames / elapsed,
                self.detections[cam_id],
                self.detections[cam_id] / frames,
            )


def _redis_sink() -> tuple[Callable[[FrameMessage], None], Any]:
    """Sink đẩy Redis qua hàng đợi CÓ TRẦN chạy ở luồng nền.

    Không gọi thẳng `FramePublisher.publish()` trong probe: probe chạy trên luồng streaming
    của GStreamer, nên một vòng gọi mạng đồng bộ ở đó nằm chắn ngang đường đi của khung
    hình, và pipeline không có phần tử `queue` nào để hấp thụ. Xem
    `common.streams.QueuedFramePublisher` về chính sách bỏ khung khi đầy.

    Trả về cả publisher để `main()` đóng đúng cách và in thống kê khung bị bỏ — con số đó
    là thứ cho biết engine hay Redis có theo kịp pipeline không.
    """
    from common.streams import QueuedFramePublisher

    publisher = QueuedFramePublisher()
    log.info("publish vào Redis stream '%s' (hàng đợi nền)", publisher.stream)
    return publisher.publish, publisher


def _hard_exit_stalled() -> None:
    log.error("watchdog: pipeline did not stop within 30 s — exiting with code %d", EXIT_STALLED)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(EXIT_STALLED)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="configs/pipeline/streams.yaml", help="đường dẫn streams.yaml"
    )
    parser.add_argument(
        "--publish", action="store_true", help="đẩy lên Redis thay vì chỉ in console"
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="không in từng frame, chỉ báo cáo throughput lúc kết thúc (dùng khi đo FPS)",
    )
    parser.add_argument(
        "--startup-timeout-s",
        type=float,
        default=900.0,
        help="thoát mã 2 nếu chưa có frame nào qua probe sau N giây (gồm build engine); 0 = tắt",
    )
    parser.add_argument(
        "--stall-timeout-s",
        type=float,
        default=60.0,
        help="thoát mã 2 nếu đã có frame nhưng rồi N giây không có frame mới; 0 = tắt",
    )
    args = parser.parse_args(argv)

    if not Path(args.config).is_absolute() and not Path(args.config).exists():
        # load_pipeline_config tự resolve theo project_root, nhưng thất bại sớm ở đây
        # thì thông báo lỗi rõ ràng hơn traceback từ YAML loader.
        pass

    cfg = load_pipeline_config(args.config)
    publisher = None
    if args.publish:
        sink, publisher = _redis_sink()
    else:
        sink = _print_sink
    stats: _StatsSink | None = None
    if args.stats:
        # --stats bỏ hẳn phần in từng frame: ở vài trăm FPS, chi phí ghi log lớn hơn
        # chi phí suy luận và sẽ trở thành thứ đang đo.
        stats = _StatsSink(sink if args.publish else None)
        sink = stats

    # Watchdog: pipeline can hang silently (GPU 0%, no GStreamer error) when VRAM is
    # nearly exhausted; without this the process would never exit, or exit 0.
    watchdog = FrameWatchdog(args.startup_timeout_s, args.stall_timeout_s)
    inner_sink = sink

    def sink(msg: FrameMessage) -> None:
        watchdog.tick()
        inner_sink(msg)

    geometries = {
        index: CameraGeometry(
            cam_id=source.cam_id, width=cfg.streammux.width, height=cfg.streammux.height
        )
        for index, source in enumerate(cfg.sources)
    }
    # CHÚ Ý: geometries dùng width/height của streammux làm "gốc" khi chưa biết độ
    # phân giải thật của từng camera. streams.yaml nên khai báo width/height riêng cho
    # từng nguồn khi cần scale bbox chính xác — xem CLAUDE.md §5. M1 chấp nhận giới hạn
    # này vì mục tiêu là chạy được pipeline 1 camera, chưa phải đo độ chính xác bbox.

    probe = make_probe(
        geometries,
        cfg.streammux.width,
        cfg.streammux.height,
        sink,
        person_class_id=cfg.person_class_id,
    )
    log.info("probe giữ lớp %d của detector làm person", cfg.person_class_id)
    ingress_probe, ingress = None, None
    if cfg.queues.enabled:
        ingress_probe, ingress = make_ingress_counter(
            {i: src.cam_id for i, src in enumerate(cfg.sources)}
        )
    pipeline = build_pipeline(cfg, probe=probe, ingress_probe=ingress_probe)

    loop = GLib.MainLoop()
    bus = pipeline.get_bus()
    bus.add_signal_watch()
    state = {"gst_error": False, "stalled": False}

    def on_message(_bus, message) -> None:
        t = message.type
        if t == Gst.MessageType.EOS:
            log.info("EOS — kết thúc pipeline")
            loop.quit()
        elif t == Gst.MessageType.ERROR:
            err, debug = message.parse_error()
            log.error("lỗi GStreamer: %s (%s)", err, debug)
            state["gst_error"] = True
            loop.quit()

    bus.connect("message", on_message)

    def on_sigint(*_args) -> None:
        log.info("nhận SIGINT — gửi EOS")
        pipeline.send_event(Gst.Event.new_eos())

    signal.signal(signal.SIGINT, on_sigint)

    def check_watchdog() -> bool:
        reason = watchdog.stalled_reason()
        if reason is None:
            return True
        log.error("watchdog: %s — dừng pipeline", reason)
        state["stalled"] = True
        # A stuck GPU element also blocks set_state(NULL) below (measured on a T4 with
        # 600 MiB free VRAM): hard-exit if the clean shutdown has not finished in time.
        hard_exit = threading.Timer(30.0, _hard_exit_stalled)
        hard_exit.daemon = True
        hard_exit.start()
        loop.quit()
        return False

    GLib.timeout_add_seconds(5, check_watchdog)

    log.info("bắt đầu chạy pipeline (%d nguồn)", len(cfg.sources))
    pipeline.set_state(Gst.State.PLAYING)
    try:
        loop.run()
    finally:
        pipeline.set_state(Gst.State.NULL)
        if stats is not None:
            stats.report(ingress)
        # Đóng SAU khi pipeline dừng: luồng nền còn phải vét nốt hàng đợi, và thống kê
        # khung bị bỏ chỉ đầy đủ ở thời điểm này.
        if publisher is not None:
            publisher.close()

    code = watchdog.exit_code(state["gst_error"], state["stalled"])
    if code:
        log.error("pipeline kết thúc KHÔNG thành công (mã %d, %d frame)", code, watchdog.frames)
    return code


if __name__ == "__main__":
    sys.exit(main())
