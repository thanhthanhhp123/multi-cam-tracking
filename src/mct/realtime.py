"""Optional real-time mode for the engine: decoupled reader, drop-oldest, stale-frame drop.

Off by default (`realtime.enabled: false`); with it off `python -m mct` takes exactly the
old code path and the SQLite output is unchanged.

When on, the engine stages stop waiting for one another:

    reader thread: XREADGROUP -> lag check -> bounded drop-oldest deque
    main thread:   deque -> engine.feed (associate + SQLite write, NEVER dropped)
    publisher thread: bounded drop-oldest queue -> `mct:global`

Policies (all counted, all acked so Redis never re-delivers a frame we chose to drop):
  * `n_dropped_stale`: lag = Redis server time - entry-ID time (both on the Redis clock,
    so no inter-machine skew; `ts_ms` is not used) is above `max_lag_ms`.
  * `n_dropped_queue`: the reader deque is full; the OLDEST item is evicted, the newest
    is always kept.
  * `n_dropped_publish`: the publisher queue is full; the oldest update batch is evicted.
    Only the live dashboard stream loses data, history in SQLite is written by the main
    thread before publishing.

Caveats: dropping input frames costs association accuracy (a tracklet may lose frames);
`t4` in `--latency-log` becomes the enqueue time, not the Redis write time.
"""

from __future__ import annotations

import queue
import threading
from collections import deque
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from common.latency import T2_XADD
from common.logging import get_logger
from common.schema import FrameMessage, GlobalUpdate

log = get_logger(__name__)


@dataclass(slots=True)
class RealtimeConfig:
    enabled: bool = False
    max_lag_ms: float = 1500.0
    read_queue_max: int = 256
    publish_queue_max: int = 256

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any]) -> RealtimeConfig:
        raw = dict(config.get("realtime", {}) or {})
        cfg = cls(
            enabled=bool(raw.get("enabled", False)),
            max_lag_ms=float(raw.get("max_lag_ms", 1500.0)),
            read_queue_max=int(raw.get("read_queue_max", 256)),
            publish_queue_max=int(raw.get("publish_queue_max", 256)),
        )
        if cfg.read_queue_max < 1 or cfg.publish_queue_max < 1:
            raise ValueError("realtime.*_queue_max must be >= 1")
        return cfg


class RealtimeSource:
    """Iterator of `FrameMessage` fed by a reader thread. `consumer` is a `FrameConsumer`
    (or any object with read/read_pending/ack/server_time_ms)."""

    def __init__(
        self,
        consumer: Any,
        cfg: RealtimeConfig,
        *,
        block_ms: int = 1000,
        idle_limit: int = 0,
    ) -> None:
        self.consumer = consumer
        self.cfg = cfg
        self.block_ms = block_ms
        self.idle_limit = idle_limit
        self.n_read = 0
        self.n_dropped_queue = 0
        self.n_dropped_stale = 0
        self.max_lag_seen = 0.0
        self.max_depth = 0
        self._q: deque[tuple[str, FrameMessage]] = deque()
        self._cond = threading.Condition()
        self._done = False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="mct-reader", daemon=True)

    # ---- reader thread
    def _accept(self, batch: list[tuple[str, FrameMessage]]) -> None:
        now = self.consumer.server_time_ms()
        evicted: list[str] = []
        with self._cond:
            for entry_id, msg in batch:
                self.n_read += 1
                xadd = msg.stamps.get(T2_XADD) if msg.stamps else None
                lag = now - xadd if xadd is not None else 0.0
                self.max_lag_seen = max(self.max_lag_seen, lag)
                if lag > self.cfg.max_lag_ms:
                    self.n_dropped_stale += 1
                    evicted.append(entry_id)
                    continue
                if len(self._q) >= self.cfg.read_queue_max:
                    evicted.append(self._q.popleft()[0])
                    self.n_dropped_queue += 1
                self._q.append((entry_id, msg))
            self.max_depth = max(self.max_depth, len(self._q))
            self._cond.notify()
        if evicted:
            self.consumer.ack(evicted)

    def _run(self) -> None:
        try:
            pending = self.consumer.read_pending()
            if pending:
                self._accept(pending)
            idle = 0
            while not self._stop.is_set():
                batch = self.consumer.read(block_ms=self.block_ms)
                if not batch:
                    idle += 1
                    if 0 < self.idle_limit <= idle:
                        return
                    continue
                idle = 0
                self._accept(batch)
        except Exception:
            log.exception("reader thread died")
        finally:
            with self._cond:
                self._done = True
                self._cond.notify_all()

    # ---- main thread
    def __iter__(self) -> Iterator[FrameMessage]:
        self._thread.start()
        try:
            while True:
                with self._cond:
                    while not self._q and not self._done:
                        self._cond.wait(timeout=0.2)
                    if not self._q:
                        return
                    entry_id, msg = self._q.popleft()
                yield msg
                self.consumer.ack([entry_id])  # ack after processing, as in the old path
        finally:
            self.close()

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=self.block_ms / 1000 + 2)
        log.info("realtime reader: %s", self.summary())

    def summary(self) -> str:
        return (
            f"read={self.n_read} dropped_queue={self.n_dropped_queue} "
            f"dropped_stale={self.n_dropped_stale} max_lag_ms={self.max_lag_seen:.0f} "
            f"peak_depth={self.max_depth}"
        )


class BackgroundPublisher:
    """Wraps a `GlobalPublisher`; `publish_many` never blocks, oldest batch dropped when full."""

    def __init__(self, inner: Any, maxsize: int) -> None:
        self.inner = inner
        self._q: queue.Queue[list[GlobalUpdate]] = queue.Queue(maxsize=maxsize)
        self.n_dropped = 0
        self.n_failed = 0
        self.max_depth = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="mct-publisher", daemon=True)
        self._thread.start()

    def publish_many(self, updates: list[GlobalUpdate]) -> int:
        self.max_depth = max(self.max_depth, self._q.qsize())
        while True:
            try:
                self._q.put_nowait(updates)
                return len(updates)
            except queue.Full:
                try:
                    self._q.get_nowait()
                    self.n_dropped += 1
                except queue.Empty:
                    pass

    def _run(self) -> None:
        while True:
            try:
                batch = self._q.get(timeout=0.1)
            except queue.Empty:
                if self._stop.is_set():
                    return
                continue
            try:
                self.inner.publish_many(batch)
            except Exception:
                self.n_failed += 1
                log.exception("publish to mct:global failed, batch dropped")

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5.0)
        log.info(
            "realtime publisher: dropped_publish=%d failed=%d peak_depth=%d",
            self.n_dropped,
            self.n_failed,
            self.max_depth,
        )
        self.inner.close()
