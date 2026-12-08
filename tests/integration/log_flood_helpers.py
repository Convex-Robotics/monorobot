"""An app whose isolated driver floods logs under the arm's lock while the app times ``emergency_stop()``.

Run by ``test_log_forwarding`` with stderr unread: ``main(<result.json>, <app.log>)``. If the driver's
stderr pipe filled, the logging thread would block holding the lock and the stop would wait.
"""

from __future__ import annotations

import json
import logging
import sys
import threading
import time
from pathlib import Path

from monorobot.hal.adapters.sim_so101.follower import SimSO101FollowerAdapter
from monorobot.hal.registry import RegistrationError, load_adapter, register_adapter

logger = logging.getLogger(__name__)

LINE_BYTES = 200
FLOOD_BYTES = 1_000_000


class ChattySimFollower(SimSO101FollowerAdapter):
    def chatter(self, total_bytes: int) -> bool:
        text = "x" * LINE_BYTES
        arm = self._arm

        def flood() -> None:
            for i in range(total_bytes // LINE_BYTES):
                with arm.lock:
                    logger.info("chatter %d %s", i, text)

        threading.Thread(target=flood, daemon=True, name="chatter").start()
        return True


try:
    register_adapter("chatty_sim_follower", ChattySimFollower, cmd_port=6041, tel_port=6042)
except RegistrationError:
    pass  # imported twice in one interpreter


def main(argv: list[str] | None = None) -> None:
    from monorobot.hal.supervisor import child_log_forwarder

    result_path, log_path = (sys.argv[1:] if argv is None else argv)[:2]
    logging.basicConfig(
        filename=log_path, level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    arm = load_adapter("chatty_sim_follower", isolate=True, robot_id="sim-follower-1", on_exit="hold")
    forwarder = child_log_forwarder()
    assert forwarder is not None, "MONOROBOT_FORWARD_CHILD_LOGS=1 is not set"
    arm.chatter(FLOOD_BYTES)
    deadline = time.monotonic() + 30.0
    while forwarder.dropped == 0 and time.monotonic() < deadline:
        time.sleep(0.05)
    timings = []
    for _ in range(5):
        began = time.monotonic()
        arm.emergency_stop()
        timings.append(time.monotonic() - began)
        time.sleep(0.1)
    Path(result_path).write_text(json.dumps({"estop_s": timings, "dropped": forwarder.dropped}))
    print("DONE", flush=True)
    sys.stdin.readline()
    arm.close()
