from ds_pipeline.watchdog import (
    EXIT_GST_ERROR,
    EXIT_NO_FRAMES,
    EXIT_OK,
    EXIT_STALLED,
    FrameWatchdog,
)


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def test_startup_then_stall_then_exit_codes() -> None:
    c = Clock()
    w = FrameWatchdog(startup_s=100, stall_s=10, clock=c)
    c.t = 99
    assert w.stalled_reason() is None
    c.t = 101
    assert "within 100" in w.stalled_reason()
    assert w.exit_code(gst_error=False, stalled=False) == EXIT_NO_FRAMES

    w.tick()
    c.t = 110
    assert w.stalled_reason() is None
    c.t = 112
    assert "no frame for" in w.stalled_reason()
    assert w.exit_code(gst_error=False, stalled=True) == EXIT_STALLED
    assert w.exit_code(gst_error=True, stalled=True) == EXIT_GST_ERROR
    assert w.exit_code(gst_error=False, stalled=False) == EXIT_OK


def test_zero_disables() -> None:
    c = Clock()
    w = FrameWatchdog(startup_s=0, stall_s=0, clock=c)
    c.t = 1e9
    assert w.stalled_reason() is None
    w.tick()
    c.t = 2e9
    assert w.stalled_reason() is None
