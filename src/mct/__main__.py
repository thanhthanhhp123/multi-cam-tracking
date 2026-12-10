"""Engine liên kết đa camera — vòng chạy online.

    # chạy thật: đọc mct:frames từ Redis, ghi mct:global + SQLite
    python -m mct --config configs/mct.yaml

    # chạy không cần Redis: nạp thẳng fixture, vẫn đi qua đúng vòng lặp online
    python -m mct --source tests/fixtures/two_cam_walk.jsonl --db /tmp/mct.db

Sơ đồ (CLAUDE.md §3): `mct:frames` → `TrackletBuilder` → `Associator` → `mct:global` +
SQLite. Không có GPU ở đây và không được có: module này phải chạy được trên máy dev.

**Cửa sổ.** Cứ mỗi `association.window_ms` (mốc thời gian lấy từ `ts_ms` trong message,
KHÔNG phải đồng hồ hệ thống) thì: đóng tracklet hết hạn, lấy danh sách tracklet vừa động,
chạy một vòng gán, phát `GlobalUpdate`, ghi SQLite, rồi đóng GlobalTrack quá TTL.
Dùng `ts_ms` chứ không dùng đồng hồ hệ thống để phát lại một fixture cho ra **đúng** kết
quả như lúc chạy thật — nếu không thì không có cách nào tái lập số liệu của chương 6.

**Đường phát vị trí** (`publish.position_interval_ms`, phiên 32). Chỉ có cửa sổ thì vị trí
của MỌI người trên dashboard làm mới mỗi `window_ms` một lần, kể cả người đã có Global ID
từ lâu: khung tới đầu cửa sổ chờ gần trọn cửa sổ (p95 độ trễ theo khung 1.05 s với cửa sổ
1 s, docs/worklog/2026-10-02-32-*). Nhưng tracklet đã có chủ thì không bao giờ đổi chủ, nên
vị trí mới của nó không cần vòng gán nào: engine phát ngay khi khung tới, tối đa một lần
mỗi `position_interval_ms` (theo `ts_ms`) cho mỗi tracklet. Đường này chỉ ĐỌC gallery —
không gán, không ghi SQLite — nên kết quả liên kết y hệt khi tắt. Tracklet CHƯA có chủ vẫn
chờ cửa sổ như cũ: đó là thời gian tới Global ID, núm vặn của nó là `window_ms`.

**Đo độ trễ.** `--latency-log <file>` (hoặc `MCT_LATENCY_LOG`) ghi ra JSONL một bản ghi
cho mỗi `GlobalUpdate`, kèm toàn bộ mốc t0..t4 của khung mới nhất dẫn tới nó; đọc bằng
`python -m tools.latency_report`. Mặc định TẮT, và khi tắt thì engine không gọi thêm một
lần lấy giờ nào. Phần đo không chạm vào logic gán: mốc thời gian dùng cho thuật toán vẫn
chỉ là `ts_ms` trong message.

**Vì sao có `--source <fixture>`.** Chênh lệch giữa chế độ online và offline chính là cái
giá phải trả của ràng buộc thời gian thực (CLAUDE.md §6), và muốn đo nó thì phải cho cùng
một dữ liệu chạy qua cả hai đường. Đường offline là `eval/eval_wildtrack.py`; đường online
là đúng file này với `--source`. Không cần Redis, không cần GPU, chạy lại được bao nhiêu
lần cũng ra một kết quả.
"""

from __future__ import annotations

import argparse
import contextlib
import signal
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from types import FrameType
from typing import Any

import yaml

# Đổi tên khi nhập: trong file này `now_ms` đã là TÊN THAM SỐ mang mốc thời gian của
# DỮ LIỆU (`ts_ms` trong message), còn đây là đồng hồ tường của máy đang chạy engine.
from common.config import expand_env
from common.latency import (
    T0_CAPTURE,
    T0_FIRST,
    T3_ASSOC,
    T3D_DB,
    T3W_WINDOW,
    T4_OUT,
    LatencyLog,
    LatencyRecord,
    latency_log_path,
    t0_source_from,
)
from common.latency import now_ms as wall_clock_ms
from common.logging import get_logger
from common.schema import FrameMessage, GlobalUpdate, read_jsonl
from mct import baselines
from mct.associator import Assignment, Associator
from mct.homography import HomographyMapper
from mct.realtime import BackgroundPublisher, RealtimeConfig, RealtimeSource
from mct.roi import RoiFilter
from mct.store import Store, StoreConfig
from mct.topology import Topology
from mct.tracklet import Tracklet, TrackletBuilder, TrackletConfig

log = get_logger("mct")


class Engine:
    """Máy trạng thái của vòng online. Không biết gì về Redis — chỉ nhận `FrameMessage`.

    Tách ra khỏi phần I/O để test được toàn bộ logic cửa sổ bằng fixture, không cần
    Redis cũng không cần đồng hồ thật (CLAUDE.md §2 quy tắc 3).
    """

    def __init__(
        self,
        *,
        tracklet_config: TrackletConfig | None = None,
        associator: Associator | None = None,
        store: Store | None = None,
        window_ms: int = 1000,
        position_interval_ms: int | None = None,
        latency: LatencyLog | None = None,
        window_observer: Callable[[int, list[Assignment]], None] | None = None,
        roi_filter: RoiFilter | None = None,
    ) -> None:
        self.builder = TrackletBuilder(tracklet_config)
        # Lọc vùng sàn theo camera (`ground_roi` trong topology, mct/roi.py), TRƯỚC khi dựng
        # tracklet. None = không camera nào khai ROI: message đi qua nguyên vẹn.
        self.roi_filter = roi_filter
        self.n_roi_dropped = 0
        self.associator = associator or Associator()
        self.store = store
        self.window_ms = window_ms
        # None = tắt: vị trí chỉ lên mct:global khi cửa sổ đóng (hành vi trước phiên 32).
        # 0 = phát mọi khung. Xem "Đường phát vị trí" ở docstring module.
        self.position_interval_ms = position_interval_ms
        self._last_position_ms: dict[int, int] = {}
        self.n_position_updates = 0
        self.latency = latency
        # Gọi một lần mỗi vòng gán, kèm mốc thời gian DỮ LIỆU của vòng (`now_ms` = `ts_ms`
        # đã đóng cửa sổ) và kết quả. Chỉ đọc: để công cụ offline đo thời gian tới lúc có
        # Global ID theo thời gian dữ liệu, không cần đồng hồ tường (eval/latency_tradeoff.py).
        self.window_observer = window_observer
        self._window_end_ms: int | None = None
        self._pending_latency: list[LatencyRecord] = []
        self._size_checked: set[str] = set()
        self.size_warnings: list[str] = []
        self.n_messages = 0
        self.n_updates = 0

        if store is not None:
            # DB có sẵn từ lần chạy trước: nhảy qua các ID đã dùng, nếu không tracklet/Global ID
            # mới đè lên dòng cũ (`Store.next_ids`). DB mới tinh thì cả hai là 1 — không đổi gì.
            first_tracklet_id, first_global_id = store.next_ids()
            self.builder.reserve_ids_from(first_tracklet_id)
            self.associator.gallery.reserve_ids_from(first_global_id)

    def feed(self, msg: FrameMessage) -> list[GlobalUpdate]:
        """Nạp một message. Trả về các cập nhật Global ID nếu cửa sổ vừa đóng."""
        self.n_messages += 1
        if self.roi_filter is not None:
            msg, n_dropped = self.roi_filter.filter(msg)
            self.n_roi_dropped += n_dropped

        self._check_frame_size(msg)
        closed = self.builder.update(msg)
        if self._window_end_ms is None:
            self._window_end_ms = int(msg.ts_ms) + self.window_ms

        if int(msg.ts_ms) < self._window_end_ms:
            # Tracklet bị đóng sớm (local_track_id được cấp lại) vẫn phải vào vòng gán
            # ngay, nếu không nó biến mất khỏi `take_updated()` của cửa sổ sau.
            updates = self._run_window(int(msg.ts_ms), extra=closed) if closed else []
        else:
            self._window_end_ms = int(msg.ts_ms) + self.window_ms
            updates = self._run_window(int(msg.ts_ms), extra=closed)

        if self.position_interval_ms is not None:
            updates.extend(self._publish_positions(msg, updates))
        return updates

    def _publish_positions(
        self, msg: FrameMessage, window_updates: list[GlobalUpdate]
    ) -> list[GlobalUpdate]:
        """Đường phát vị trí: tracklet ĐÃ có Global ID của message này, không chờ cửa sổ.

        Chỉ đọc gallery (`find_by_tracklet`), không gán và không ghi SQLite. Tracklet vừa
        được vòng gán của chính lần `feed` này phát rồi thì bỏ qua, và lần phát đó cũng tính
        vào nhịp giới hạn tần số.
        """
        now = int(msg.ts_ms)
        done = {u.tracklet_id for u in window_updates}
        for update in window_updates:
            published = self.builder.by_id(update.tracklet_id)
            if published is not None and not published.closed:
                self._last_position_ms[update.tracklet_id] = now

        out: list[GlobalUpdate] = []
        tracklets = []
        for det in msg.detections:
            tracklet = self.builder.get(msg.cam_id, det.local_track_id)
            if tracklet is None or tracklet.tracklet_id in done:
                continue
            track = self.associator.gallery.find_by_tracklet(tracklet)
            if track is None:
                continue
            last = self._last_position_ms.get(tracklet.tracklet_id)
            if last is not None and now - last < self.position_interval_ms:
                continue
            self._last_position_ms[tracklet.tracklet_id] = now
            done.add(tracklet.tracklet_id)
            tracklets.append(tracklet)
            out.append(
                self._make_update(
                    tracklet, track.global_id, cost=0.0, is_new=False, is_update=True, reason=""
                )
            )

        if self.latency is not None and tracklets:
            # Không có cửa sổ, không có vòng gán, không ghi DB: ba mốc trùng nhau, nên
            # `window_wait`/`associate`/`db_write` của bản ghi `position` đúng bằng 0.
            t3 = wall_clock_ms()
            for tracklet, update in zip(tracklets, out, strict=True):
                self._pending_latency.append(
                    self._latency_record(
                        tracklet,
                        update.global_id,
                        kind="position",
                        t3w=t3,
                        t3=t3,
                        t3d=t3,
                        window_n=0,
                        db_flushed=False,
                        final_flush=False,
                    )
                )
        self.n_position_updates += len(out)
        return out

    def _check_frame_size(self, msg: FrameMessage) -> None:
        """Một lần cho mỗi camera: khung hình có cùng độ phân giải lúc hiệu chỉnh homography không.

        `bbox` nằm trong không gian `frame_width × frame_height` (probe đã scale về đó, xem
        CLAUDE.md §5), nên so đúng cặp số này với `image_size` của file hiệu chỉnh là kiểm tra
        đúng không gian toạ độ. Lệch thì không lỗi, chỉ làm khoảng cách mặt đất sai âm thầm.
        """
        if msg.cam_id in self._size_checked:
            return
        self._size_checked.add(msg.cam_id)
        # Tuỳ chọn như `project_many`: không nằm trong giao thức `GroundMapper`.
        warn = getattr(self.associator.ground_mapper, "warn_frame_sizes", None)
        if warn is not None:
            self.size_warnings.extend(warn([(msg.cam_id, msg.frame_width, msg.frame_height)]))

    def finish(self) -> list[GlobalUpdate]:
        """Hết luồng: đóng mọi tracklet còn mở rồi chạy vòng gán cuối."""
        now_ms = self.builder.latest_ts_ms
        updates = self._run_window(now_ms, extra=self.builder.flush(), force=True)
        finalize = getattr(self.associator, "finalize", None)
        if finalize is not None:  # offline baseline (mct.baselines): decides only now
            results = finalize()
            if self.store is not None:
                self.store.record_many(results, now_ms=now_ms)
            updates.extend(self._to_update(r) for r in results)
            self.n_updates += len(results)
        if self.store is not None:
            self.store.flush()
        return updates

    def _run_window(
        self, now_ms: int, *, extra: list[Any] | None = None, force: bool = False
    ) -> list[GlobalUpdate]:
        pending = list(extra or [])
        pending.extend(self.builder.close_expired(now_ms))
        pending.extend(self.builder.take_updated())
        # Cùng một tracklet có thể vừa bị đóng vừa nằm trong `take_updated` — gán hai lần
        # trong một vòng là vô hại nhưng làm thống kê sai, nên lọc trùng theo id.
        unique: dict[int, Any] = {t.tracklet_id: t for t in pending}
        if not unique and not force:
            return []

        # t3w: cửa sổ bắt đầu chạy. Hiệu `t3w - t3a` là thời gian message nằm chờ cửa
        # sổ đóng — thành phần CỐ Ý của thiết kế (window_ms), không phải chi phí thừa,
        # nhưng phải tách ra thì mới biết đuôi trễ là do nó hay do chỗ khác.
        t3w = wall_clock_ms() if self.latency is not None else 0.0

        results = self.associator.assign(list(unique.values()))
        if self.window_observer is not None and results:
            self.window_observer(now_ms, results)
        # TTL của GlobalTrack nằm trong GalleryConfig (`association.global_track_ttl_ms`),
        # `prune` nhận mốc hiện tại chứ không nhận mốc cắt.
        closed_tracks = self.associator.prune(now_ms)
        # t3 của đề bài: engine đã xử lý xong, CHƯA chạm SQLite.
        t3 = wall_clock_ms() if self.latency is not None else 0.0

        written_before = self.store.n_written if self.store is not None else 0
        if self.store is not None:
            self.store.record_many(results, now_ms=now_ms)
            if closed_tracks:
                self.store.close_tracks([t.global_id for t in closed_tracks])
        t3d = wall_clock_ms() if self.latency is not None else 0.0

        for tracklet in unique.values():
            if tracklet.closed:
                self._last_position_ms.pop(tracklet.tracklet_id, None)

        updates = [self._to_update(r) for r in results]
        self.n_updates += len(updates)
        if self.latency is not None and results:
            db_flushed = self.store is not None and self.store.n_written > written_before
            self._collect_latency(
                results, t3w=t3w, t3=t3, t3d=t3d, db_flushed=db_flushed, final_flush=force
            )
        return updates

    def _collect_latency(
        self,
        results: list[Assignment],
        *,
        t3w: float,
        t3: float,
        t3d: float,
        db_flushed: bool,
        final_flush: bool = False,
    ) -> None:
        """Dựng bản ghi độ trễ cho cửa sổ vừa chạy; `t4` đóng sau, ở `mark_published()`."""
        for assignment in results:
            tracklet = assignment.tracklet
            kind = (
                "first" if not assignment.is_update else ("close" if tracklet.closed else "update")
            )
            self._pending_latency.append(
                self._latency_record(
                    tracklet,
                    assignment.global_id,
                    kind=kind,
                    t3w=t3w,
                    t3=t3,
                    t3d=t3d,
                    window_n=len(results),
                    db_flushed=db_flushed,
                    final_flush=final_flush,
                )
            )

    def _latency_record(
        self,
        tracklet: Tracklet,
        global_id: int,
        *,
        kind: str,
        t3w: float,
        t3: float,
        t3d: float,
        window_n: int,
        db_flushed: bool,
        final_flush: bool,
    ) -> LatencyRecord:
        stamps = dict(tracklet.last_stamps)
        stamps[T3W_WINDOW] = t3w
        stamps[T3_ASSOC] = t3
        stamps[T3D_DB] = t3d
        if kind == "first" and T0_CAPTURE in tracklet.first_stamps:
            stamps[T0_FIRST] = tracklet.first_stamps[T0_CAPTURE]
        return LatencyRecord(
            run_id=self.latency.run_id if self.latency is not None else "",
            cam_id=tracklet.cam_id,
            frame_id=tracklet.end_frame_id,
            tracklet_id=tracklet.tracklet_id,
            global_id=global_id,
            window_n=window_n,
            db_flushed=db_flushed,
            final_flush=final_flush,
            t0_source=t0_source_from(tracklet.last_stamps),
            kind=kind,
            stamps=stamps,
        )

    def mark_published(self) -> int:
        """Đóng mốc `t4` rồi ghi các bản ghi đang chờ. Gọi SAU khi đã đẩy `mct:global`.

        Tách khỏi `_run_window` vì việc đẩy lên `mct:global` nằm ở vòng lặp `main()`:
        Engine cố tình không biết gì về Redis (xem docstring lớp). Không bật đo hoặc
        không có gì chờ thì đây là một phép kiểm tra rỗng.
        """
        if self.latency is None or not self._pending_latency:
            return 0
        out_ms = wall_clock_ms()
        for record in self._pending_latency:
            record.stamps[T4_OUT] = out_ms
        written = self.latency.write_many(self._pending_latency)
        self._pending_latency.clear()
        return written

    def _to_update(self, assignment: Assignment) -> GlobalUpdate:
        return self._make_update(
            assignment.tracklet,
            assignment.global_id,
            cost=assignment.cost if assignment.cost == assignment.cost else 0.0,
            is_new=assignment.is_new,
            is_update=assignment.is_update,
            reason=assignment.reason,
        )

    def _make_update(
        self,
        tracklet: Tracklet,
        global_id: int,
        *,
        cost: float,
        is_new: bool,
        is_update: bool,
        reason: str,
    ) -> GlobalUpdate:
        track = self.associator.gallery.get(global_id)
        return GlobalUpdate(
            global_id=global_id,
            cam_id=tracklet.cam_id,
            local_track_id=tracklet.local_track_id,
            tracklet_id=tracklet.tracklet_id,
            ts_ms=tracklet.end_ms,
            bbox=tracklet.last_bbox,
            ground_point=tracklet.last_ground_point,
            cost=cost,
            is_new=is_new,
            is_update=is_update,
            n_cameras=len(track.cameras) if track is not None else 1,
            reason=reason,
        )


# --------------------------------------------------------------------------- dựng


def load_config(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    # configs/mct.yaml has `db_path: ${MCT_DB_PATH}`; without expansion SQLite was written to a
    # file literally named "${MCT_DB_PATH}" and the dashboard never saw it.
    return expand_env(yaml.safe_load(path.read_text(encoding="utf-8")) or {})


def build_engine(
    config: dict[str, Any],
    *,
    topology_path: Path | None = None,
    homography_dir: Path | None = None,
    db_path: str | None = None,
    latency: LatencyLog | None = None,
) -> Engine:
    topology = Topology.load(topology_path) if topology_path else None
    mapper = None
    # Thư mục rỗng (chưa hiệu chỉnh camera nào) là trạng thái BÌNH THƯỜNG, không phải lỗi:
    # hệ thống vẫn chạy được bằng ngoại hình + ràng buộc thời gian, chỉ mất phần hình học.
    if homography_dir is not None and any(Path(homography_dir).glob("*.yaml")):
        mapper = HomographyMapper.load(homography_dir)
        log.info("Homography: %d camera đã hiệu chỉnh", len(mapper.calibrated))
    else:
        log.info("Không có file hiệu chỉnh trong %s — bỏ qua thành phần hình học", homography_dir)

    if mapper is not None and topology is None:
        # Cạm bẫy im lặng: `affinity._pair_cost` chỉ gọi thành phần hình học khi CÓ
        # topology, vì nó cần biết cặp camera nào chồng lấn. Hiệu chỉnh xong mà quên khai
        # topology thì engine chạy bằng ngoại hình thuần và không báo gì cả.
        log.warning(
            "Có %d camera đã hiệu chỉnh nhưng KHÔNG có topology — thành phần hình học bị bỏ "
            "qua hoàn toàn. Khai `overlaps_with` trong configs/cameras/topology.yaml.",
            len(mapper.calibrated),
        )

    roi_filter = RoiFilter.from_rois(topology.ground_rois if topology else {}, mapper)
    if roi_filter is not None:
        log.info(
            "Lọc vùng sàn: %s",
            ", ".join(f"{c} {r.to_mapping()}" for c, r in sorted(roi_filter.rois.items())),
        )

    if config.get("baseline"):
        # Literature baseline in place of the engine's association (mct.baselines); the
        # tracklets, ROI filter and store are unchanged, so only the association differs.
        associator = baselines.from_mapping(config["baseline"], topology=topology)
        log.info("Baseline liên kết: %s", config["baseline"])
    else:
        associator = Associator.from_mapping(config, topology=topology, ground_mapper=mapper)
    store_config = StoreConfig.from_mapping(config)
    if db_path:
        store_config.db_path = db_path

    association = dict(config.get("association", {}) or {})
    publish = dict(config.get("publish", {}) or {})
    interval = publish.get("position_interval_ms")
    return Engine(
        tracklet_config=TrackletConfig.from_mapping(config),
        associator=associator,
        store=Store(store_config),
        window_ms=int(association.get("window_ms", 1000)),
        position_interval_ms=None if interval is None else int(interval),
        latency=latency,
        roi_filter=roi_filter,
    )


# --------------------------------------------------------------------------- nguồn


def _fixture_source(path: Path) -> Iterator[FrameMessage]:
    yield from read_jsonl(path)


def _entry_key(entry_id: str) -> tuple[int, int]:
    ms, _, seq = entry_id.partition("-")
    return int(ms), int(seq or 0)


def warm_start(engine: Engine, consumer: Any) -> int:
    """Rebuild the in-memory state lost when the engine process died.

    The engine is deterministic given the same message sequence, so replaying every entry the
    consumer group has delivered since this DB's first start — with the ID counters set back
    to where that start began — reproduces the gallery, open tracklets and Global IDs exactly
    as they were at the crash. Nothing is published during the replay; SQLite writes are
    upserts, so they rewrite identical rows and fill in the last batch the crash lost.

    Measured before this existed (session 51): a SIGKILL + restart on real s2_1 lost no frame
    but gave every person in view a new Global ID (3 -> 6 IDs, HOTA 86.1 -> 62-66).

    Returns the number of replayed messages (0 = cold start). Not used with `realtime:`,
    whose frame dropping is not reproducible.
    """
    store = engine.store
    if store is None:
        return 0
    last = consumer.last_delivered_id()
    start = store.get_meta("stream_from")
    if start is None or _entry_key(last) <= _entry_key(start):
        # First start on this DB, or nothing consumed since the recorded start (e.g. a fresh
        # stream): (re)anchor the replay range here.
        first_tracklet_id, first_global_id = store.next_ids()
        store.set_meta("stream_from", last)
        store.set_meta("first_ids", f"{first_tracklet_id},{first_global_id}")
        return 0
    deleted = consumer.max_deleted_id()
    if deleted is not None and _entry_key(deleted) > _entry_key(start):
        log.warning(
            "Warm start bỏ qua: stream đã bị cắt qua mốc %s (MAXLEN), không dựng lại đủ trạng "
            "thái — người đang có mặt sẽ nhận Global ID mới",
            start,
        )
        return 0

    first_tracklet_id, first_global_id = (int(v) for v in store.get_meta("first_ids").split(","))
    engine.builder.restart_ids_at(first_tracklet_id)
    engine.associator.gallery.restart_ids_at(first_global_id)
    latency, engine.latency = engine.latency, None
    n = 0
    for _entry_id, msg in consumer.history(start, last):
        engine.feed(msg)
        n += 1
    engine.latency = latency
    # Everything pending was delivered before the crash, so it is inside the replayed range.
    acked = consumer.ack_all_pending()
    log.info("Warm start: phát lại %d message (%s .. %s), ack %d tin treo", n, start, last, acked)
    return n


def _redis_source(url: str | None, *, block_ms: int, idle_limit: int) -> Iterator[FrameMessage]:
    """Đọc `mct:frames` qua consumer group, ack sau khi engine đã nuốt xong message.

    Ack SAU chứ không phải trước: engine chết giữa chừng thì Redis giao lại đúng những
    message chưa xử lý, không mất tracklet nào.
    """
    from common.streams import FrameConsumer

    with FrameConsumer(url) as consumer:
        for entry_id, msg in consumer.read_pending():
            yield msg
            consumer.ack([entry_id])

        idle = 0
        while True:
            batch = consumer.read(block_ms=block_ms)
            if not batch:
                idle += 1
                if 0 < idle_limit <= idle:
                    log.info("Không có message mới sau %d lần chờ, dừng", idle)
                    return
                continue
            idle = 0
            for entry_id, msg in batch:
                yield msg
                consumer.ack([entry_id])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--config", type=Path, default=Path("configs/mct.yaml"))
    p.add_argument(
        "--source",
        default="redis",
        help="'redis' (mặc định) hoặc đường dẫn fixture .jsonl để chạy không cần Redis",
    )
    p.add_argument("--redis-url", default=None)
    p.add_argument("--topology", type=Path, default=Path("configs/cameras/topology.yaml"))
    p.add_argument(
        "--homography-dir",
        type=Path,
        default=Path("configs/cameras/homography"),
        help="thư mục file hiệu chỉnh; không tồn tại thì bỏ qua thành phần hình học",
    )
    p.add_argument("--db", default=None, help="ghi đè store.db_path trong config")
    p.add_argument(
        "--latency-log",
        default=None,
        help=(
            "ghi mốc đo độ trễ t0..t4 ra file JSONL (mặc định lấy MCT_LATENCY_LOG, "
            "không có thì TẮT). Đọc bằng: python -m tools.latency_report"
        ),
    )
    p.add_argument("--publish", action="store_true", help="đẩy GlobalUpdate lên mct:global")
    p.add_argument("--block-ms", type=int, default=1000)
    p.add_argument(
        "--idle-limit",
        type=int,
        default=0,
        help="dừng sau N lần chờ không có message (0 = chạy mãi). Dùng cho chạy theo lô",
    )
    args = p.parse_args(argv)

    config = load_config(args.config if args.config.is_file() else None)

    latency = None
    if (path := latency_log_path(args.latency_log)) is not None:
        latency = LatencyLog(path)
        log.info("Đo độ trễ: ghi vào %s (run_id=%s)", path, latency.run_id)

    engine = build_engine(
        config,
        topology_path=args.topology if args.topology.is_file() else None,
        homography_dir=args.homography_dir,
        db_path=args.db,
        latency=latency,
    )

    publisher = None
    if args.publish:
        from common.streams import GlobalPublisher

        publisher = GlobalPublisher(args.redis_url)

    realtime = RealtimeConfig.from_mapping(config)
    if realtime.enabled and publisher is not None:
        publisher = BackgroundPublisher(publisher, realtime.publish_queue_max)

    if args.source == "redis" and realtime.enabled:
        from common.streams import FrameConsumer

        source = RealtimeSource(
            FrameConsumer(args.redis_url),
            realtime,
            block_ms=args.block_ms,
            idle_limit=args.idle_limit,
        )
    elif args.source == "redis":
        from common.streams import FrameConsumer

        with FrameConsumer(args.redis_url) as consumer:
            warm_start(engine, consumer)
        source = _redis_source(args.redis_url, block_ms=args.block_ms, idle_limit=args.idle_limit)
    else:
        source = _fixture_source(Path(args.source))

    stop = {"now": False}

    def _handle(_signum: int, _frame: FrameType | None) -> None:
        log.info("Nhận tín hiệu dừng, đang kết thúc cửa sổ cuối...")
        stop["now"] = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        # Chạy trong thread phụ (test, dashboard nhúng) thì không đăng ký được handler.
        with contextlib.suppress(ValueError):
            signal.signal(sig, _handle)

    try:
        for msg in source:
            updates = engine.feed(msg)
            if updates and publisher is not None:
                publisher.publish_many(updates)
            # t4 đóng SAU khi đã đẩy lên mct:global: đoạn cuối phải tính cả chi phí đưa
            # dữ liệu tới dashboard, không dừng ở lúc ghi xong SQLite.
            engine.mark_published()
            if stop["now"]:
                break
        final = engine.finish()
        if final and publisher is not None:
            publisher.publish_many(final)
        engine.mark_published()
    finally:
        if engine.store is not None:
            summary = engine.store.summary()
            engine.store.close()
            log.info(
                "%d message, %d cập nhật Global ID, %d Global ID (%d xuyên camera), "
                "%d lượt xuất hiện",
                engine.n_messages,
                engine.n_updates,
                summary["n_tracks"],
                summary["n_cross_camera"],
                summary["n_appearances"],
            )
        stats = engine.associator.stats
        log.info(
            "vòng gán: %d cửa sổ, %d khớp, %d cập nhật, %d tạo mới "
            "(%d bị ngưỡng loại, %d hết ứng viên)",
            stats.windows,
            stats.matched,
            stats.updated,
            stats.created,
            stats.rejected_by_threshold,
            stats.no_candidate,
        )
        if engine.roi_filter is not None:
            log.info("lọc vùng sàn: bỏ %d detection ngoài ROI", engine.n_roi_dropped)
        if publisher is not None:
            publisher.close()
        if latency is not None:
            log.info("Đã ghi %d bản ghi độ trễ vào %s", latency.n_written, latency.path)
            latency.close()
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
