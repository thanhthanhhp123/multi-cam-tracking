"""Realtime mode tests with a fake consumer (no Redis, no GPU)."""

from __future__ import annotations

import threading
import time
from pathlib import Path

from common.latency import T2_XADD
from common.schema import FrameMessage
from mct.realtime import BackgroundPublisher, RealtimeConfig, RealtimeSource


def _msg(i: int, xadd_ms: float) -> FrameMessage:
    m = FrameMessage(
        cam_id="cam01", frame_id=i, ts_ms=i, frame_pts_ns=0, frame_width=10, frame_height=10
    )
    m.stamps = {T2_XADD: xadd_ms}
    return m


class FakeConsumer:
    def __init__(self, batches: list[list[tuple[str, FrameMessage]]], now: float) -> None:
        self.batches = list(batches)
        self.now = now
        self.acked: list[str] = []
        self.lock = threading.Lock()

    def read_pending(self):
        return []

    def read(self, *, block_ms: int = 1000):
        return self.batches.pop(0) if self.batches else []

    def server_time_ms(self) -> float:
        return self.now

    def ack(self, ids: list[str]) -> int:
        with self.lock:
            self.acked.extend(ids)
        return len(ids)


def test_config_default_off() -> None:
    assert RealtimeConfig.from_mapping({}).enabled is False


def test_stale_dropped_and_acked() -> None:
    batch = [("1", _msg(1, 0.0)), ("2", _msg(2, 9000.0))]
    c = FakeConsumer([batch], now=10000.0)
    src = RealtimeSource(c, RealtimeConfig(enabled=True, max_lag_ms=2000), idle_limit=1)
    got = [m.frame_id for m in src]
    assert got == [2]
    assert src.n_dropped_stale == 1 and src.max_lag_seen == 10000.0
    assert sorted(c.acked) == ["1", "2"]


def test_queue_cap_drops_oldest_keeps_newest() -> None:
    batch = [(str(i), _msg(i, 100.0)) for i in range(10)]
    c = FakeConsumer([batch], now=100.0)
    cfg = RealtimeConfig(enabled=True, read_queue_max=3)
    src = RealtimeSource(c, cfg, idle_limit=1)
    # Slow consumer: let the reader fill the queue before iterating.
    src._thread.start()
    src._thread.join()
    assert len(src._q) == 3 and src.max_depth == 3
    src._thread = threading.Thread(target=lambda: None)  # already ran, __iter__ restarts it
    got = [m.frame_id for m in src]
    assert got == [7, 8, 9]  # newest kept
    assert src.n_dropped_queue == 7
    assert sorted(c.acked, key=int) == [str(i) for i in range(10)]  # every frame acked


def test_publisher_drops_oldest_and_forwards() -> None:
    sent: list[list[int]] = []
    gate = threading.Event()

    class Inner:
        def publish_many(self, b):
            gate.wait(2)
            sent.append(b)

        def close(self):
            pass

    pub = BackgroundPublisher(Inner(), maxsize=2)
    for i in range(6):
        pub.publish_many([i])
        time.sleep(0.01)
    gate.set()
    pub.close()
    assert pub.n_dropped >= 2
    assert sent[-1] == [5]  # newest always delivered


def test_flag_off_leaves_default_path() -> None:
    src = (Path(__file__).parent.parent / "configs/lab/lab.mct.yaml").read_text(encoding="utf8")
    assert "enabled: false" in src.split("realtime:")[1]
