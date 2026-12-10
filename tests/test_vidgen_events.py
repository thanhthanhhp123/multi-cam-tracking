import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vidgen"))
from dump_meta import derive_events


def test_new_handoff_return_lost():
    seen = {7: {"cam01": list(range(0, 100)), "cam03": list(range(300, 400))}}
    kinds = [(f, kind, src) for f, _, kind, _, src in derive_events(seen, 25.0)]
    assert kinds == [
        (0, "new_id", None),
        (100, "lost", None),
        (300, "handoff", "cam01"),
        (400, "lost", None),
    ]


def test_flicker_makes_no_event():
    assert derive_events({1: {"cam01": [5, 6]}}, 25.0) == []
