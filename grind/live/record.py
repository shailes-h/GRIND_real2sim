"""lerobot-record with STAR leaders that tolerate dropped servo replies.

    .venv-lerobot/bin/python -m grind.live.record <lerobot-record arguments>

The STAR Arm 102 leaders drop a servo's reply in most sync queries (seen on both leaders of the first rig), and
lerobot's reader raises on any missing servo, which ends the recording.  Here a read retries, keeps every servo
that did reply, and fills a missing one with its last good angle; it gives up only after STALE_S without any
complete-or-filled sample.  A camera frame later than 200 ms likewise repeats the last one (see
`patch_cameras`).  The lerobot submodule is left untouched: both are patched at import.
"""
import logging
import math
import sys
import time

from lerobot.teleoperators.bi_stararm_leader import stararm_bus

STALE_S = 1.0          # s without a fresh value of some servo before the recording stops
REPLY_S = 0.005        # s to wait for the replies of one sync query


def patch():
    def read(self):
        if self._bus is None:
            raise RuntimeError(f"STAR leader {self.port} is not connected")
        last = getattr(self, "_last", {})
        fresh = getattr(self, "_fresh", {})
        end = time.monotonic() + STALE_S
        while True:
            try:
                angles = stararm_bus.read_angles(self._bus, attempts=1)
            except RuntimeError:
                angles = {name: self._bus.servos[i].angle_monitor for i, name in zip(stararm_bus.IDS, stararm_bus.NAMES)}
            now = time.monotonic()
            for name, value in angles.items():
                if value is not None and math.isfinite(value):
                    last[name], fresh[name] = value, now
            self._last, self._fresh = last, fresh
            if len(last) == len(stararm_bus.NAMES) and all(now - fresh[n] < STALE_S for n in stararm_bus.NAMES):
                return dict(last)
            if now > end:
                missing = [n for n in stararm_bus.NAMES if now - fresh.get(n, -math.inf) >= STALE_S]
                raise RuntimeError(f"STAR leader {self.port}: no reply from {missing} for {STALE_S} s")

    stararm_bus.StarArmReader.read = read
    # Replies that come at all come within ~2 ms; waiting the stock 60 ms for a dropped one cost ~50 ms a read
    bus = stararm_bus._read_only_bus_class()
    monitor_update = bus.monitor_update
    bus.monitor_update = lambda self, servo_ids, timeout=REPLY_S: monitor_update(self, servo_ids, timeout)


def patch_cameras():
    """A RealSense frame later than lerobot's 200 ms deadline (three cameras with depth share one USB link on the
    first rig) repeats the camera's last frame instead of ending the recording; only STALE_S without any frame
    does.  Every repeat is logged, so the dataset's gaps are known."""
    from lerobot.cameras.realsense.camera_realsense import RealSenseCamera

    for name in ("async_read", "async_read_depth"):
        def tolerant(self, timeout_ms: float = 200, _read=getattr(RealSenseCamera, name), _name=name):
            last = self.__dict__.setdefault("_tolerant", {})
            try:
                frame = _read(self, timeout_ms=timeout_ms)
            except TimeoutError:
                if _name not in last:
                    frame = _read(self, timeout_ms=STALE_S * 1000)        # no frame yet: wait the full grace
                else:
                    frame, at = last[_name]
                    late = time.monotonic() - at
                    if late > STALE_S:
                        raise
                    logging.warning(f"{self} {_name}: no new frame for {late * 1000:.0f} ms, repeating the last")
                    return frame
            last[_name] = (frame, time.monotonic())
            return frame

        setattr(RealSenseCamera, name, tolerant)


def main():
    patch()
    patch_cameras()
    from lerobot.scripts.lerobot_record import main as record
    sys.argv[0] = "lerobot-record"
    record()


if __name__ == "__main__":
    main()
