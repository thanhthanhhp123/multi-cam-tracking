"""Warm start after an engine crash rebuilds the exact state (no Redis: fake consumer)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from common.schema import read_jsonl
from mct.__main__ import build_engine, load_config, warm_start
from tools.make_synthetic_fixture import main as make_fixture


class FakeConsumer:
    """The slice of FrameConsumer warm_start uses, over an in-memory 'stream'."""

    def __init__(self, messages: list, delivered: int) -> None:
        self.entries = [(f"{i + 1}-0", m) for i, m in enumerate(messages)]
        self.delivered = delivered
        self.acked_pending = 0

    def last_delivered_id(self) -> str:
        return self.entries[self.delivered - 1][0] if self.delivered else "0-0"

    def max_deleted_id(self) -> str | None:
        return "0-0"

    def history(self, after_id: str, until_id: str):
        lo, hi = int(after_id.split("-")[0]), int(until_id.split("-")[0])
        return [(e, m) for e, m in self.entries if lo < int(e.split("-")[0]) <= hi]

    def ack_all_pending(self) -> int:
        self.acked_pending += 1
        return 1


def _engine(db: Path):
    return build_engine(
        load_config(Path("configs/mct.yaml")),
        topology_path=Path("configs/cameras/topology.yaml"),
        db_path=str(db),
    )


def _ids(db: Path) -> list[tuple]:
    with sqlite3.connect(db) as conn:
        return conn.execute(
            "SELECT tracklet_id, global_id, cam_id, local_track_id FROM appearances ORDER BY 1"
        ).fetchall()


def test_crash_then_warm_start_matches_uninterrupted_run(tmp_path: Path) -> None:
    fixture = tmp_path / "f.jsonl"
    assert make_fixture(["--out", str(fixture)]) == 0
    messages = list(read_jsonl(fixture))
    half = len(messages) // 2

    # Reference: one uninterrupted run.
    ref_db = tmp_path / "ref.db"
    ref = _engine(ref_db)
    assert warm_start(ref, FakeConsumer(messages, 0)) == 0  # first start anchors the range
    for m in messages:
        ref.feed(m)
    ref.finish()
    ref.store.close()

    # Crash: first process eats half the stream, then dies without finish()/close().
    db = tmp_path / "crash.db"
    first = _engine(db)
    assert warm_start(first, FakeConsumer(messages, 0)) == 0
    for m in messages[:half]:
        first.feed(m)
    first.store.conn.close()  # pending batch is lost, as with SIGKILL

    # Restart: warm start replays the delivered half, then live reading continues.
    second = _engine(db)
    consumer = FakeConsumer(messages, half)
    assert warm_start(second, consumer) == half
    assert consumer.acked_pending == 1
    for m in messages[half:]:
        second.feed(m)
    second.finish()
    second.store.close()

    assert _ids(db) == _ids(ref_db)
    assert len({gid for _, gid, _, _ in _ids(db)}) >= 2


def test_trimmed_stream_falls_back_to_cold_start(tmp_path: Path) -> None:
    fixture = tmp_path / "f.jsonl"
    assert make_fixture(["--out", str(fixture)]) == 0
    messages = list(read_jsonl(fixture))
    db = tmp_path / "t.db"
    engine = _engine(db)
    warm_start(engine, FakeConsumer(messages, 0))
    engine.store.close()

    trimmed = FakeConsumer(messages, 10)
    trimmed.max_deleted_id = lambda: "5-0"  # entries after the anchor were trimmed
    assert warm_start(_engine(db), trimmed) == 0
