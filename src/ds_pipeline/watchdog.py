"""Frame watchdog: turn a silent hang into a non-zero exit code.

Measured on a T4 (session 49): with ~600 MiB free VRAM the pipeline stays PLAYING with
GPU at 0% and no GStreamer error, and `python -m ds_pipeline` used to exit 0 with no
frame ever reaching the probe. Scripts could not tell it had failed.

Pure Python (no gi/pyds) so it is testable on the dev machine.
"""

from __future__ import annotations

import time
from collections.abc import Callable

EXIT_OK = 0
EXIT_GST_ERROR = 1
EXIT_STALLED = 2
EXIT_NO_FRAMES = 3


class FrameWatchdog:
    """Tracks the time of the last probe frame and decides whether the pipeline is stuck.

    startup_s: allowed wait for the FIRST frame (covers a TensorRT engine build, ~5 min
    for batch 7). stall_s: allowed gap between frames afterwards. 0 disables a check.
    """

    def __init__(
        self,
        startup_s: float,
        stall_s: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.startup_s = startup_s
        self.stall_s = stall_s
        self._clock = clock
        self.started = clock()
        self.last_frame: float | None = None
        self.frames = 0

    def tick(self) -> None:
        self.last_frame = self._clock()
        self.frames += 1

    def stalled_reason(self) -> str | None:
        """None while healthy, otherwise a human-readable reason."""
        now = self._clock()
        if self.last_frame is None:
            if self.startup_s > 0 and now - self.started > self.startup_s:
                return f"no frame reached the probe within {self.startup_s:.0f} s of start"
            return None
        if self.stall_s > 0 and now - self.last_frame > self.stall_s:
            return f"no frame for {now - self.last_frame:.0f} s (stall limit {self.stall_s:.0f} s)"
        return None

    def exit_code(self, gst_error: bool, stalled: bool) -> int:
        if gst_error:
            return EXIT_GST_ERROR
        if stalled:
            return EXIT_STALLED
        if self.frames == 0:
            return EXIT_NO_FRAMES
        return EXIT_OK
