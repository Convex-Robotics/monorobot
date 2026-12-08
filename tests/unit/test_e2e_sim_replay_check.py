"""``scripts/e2e_sim.py``'s check "Replay runs with its leader unplugged", against a stand-in serve."""

from __future__ import annotations

from typing import Any

import pytest

from scripts import e2e_sim

pytestmark = pytest.mark.timeout(30)

class _Serve:
    def __init__(self, states: list[dict[str, Any]], log: list[str]) -> None:
        self.states = states
        self.reads = 0
        self.log = log

    def run(self, run_id: str) -> dict[str, Any]:
        state = self.states[min(self.reads, len(self.states) - 1)]
        self.reads += 1
        return {"id": run_id, "peers": {}, "cause": None, **state}

    def log_lines(self, run_id: str) -> list[dict[str, Any]]:
        return [{"text": text} for text in self.log]

    def stop_all(self, robot_id: str | None = None, source: str = "menu") -> tuple[float, dict[str, Any]]:
        return 0.0, {}

def _flow(serve: _Serve, *, peers: dict[str, Any] | None = None) -> e2e_sim.Flow:
    flow = e2e_sim.Flow.__new__(e2e_sim.Flow)  # only what the check uses
    flow.serve = serve
    flow.leader = "sim-leader-1"
    flow.follower = "sim-follower-1"
    flow.simulate = lambda robot_id, event: {"id": robot_id, "connected": event == "plug"}  # type: ignore[method-assign]
    flow.start_run = lambda app, **body: {"id": "r_1", "state": "starting", "peers": peers or {}}  # type: ignore[method-assign]
    return flow

NO_LEADER_LINE = "2026-10-28 06:05:34,609 INFO replay: Leader arm not used."
RAN = {"running_at": 1000, "ended_at": 1040}

def test_a_replay_that_ran_and_ended_between_two_looks_passes() -> None:
    serve = _Serve([{"state": "starting", "running_at": None}, {"state": "exited", **RAN}], [NO_LEADER_LINE])
    said = _flow(serve).replay_no_leader(e2e_sim.Step(10.0))
    assert said.startswith("exited, with no peers")

def test_a_replay_still_running_at_a_look_passes_too() -> None:
    serve = _Serve(
        [{"state": "starting", "running_at": None}, {"state": "running", "running_at": 1000},
         {"state": "exited", **RAN}],
        [NO_LEADER_LINE],
    )
    assert _flow(serve).replay_no_leader(e2e_sim.Step(10.0)).startswith("exited")

@pytest.mark.parametrize(
    ("states", "log", "peers", "says"),
    [
        ([{"state": "exited", "running_at": None}], [NO_LEADER_LINE], None, "never reached running"),
        ([{"state": "failed", **RAN, "cause": {"code": "app_error"}}], [NO_LEADER_LINE], None, "it ended failed"),
        ([{"state": "exited", **RAN}], ["INFO replay: Saved e2e.txt."], None, "never says it has no leader"),
        ([{"state": "exited", **RAN}], [NO_LEADER_LINE], {"leader": "sim-leader-1"}, "took peers"),
    ],
    ids=["never ran", "failed", "no leader line", "took the leader"],
)
def test_the_check_still_fails_a_replay_that_did_not_do_its_part(
    states: list[dict[str, Any]], log: list[str], peers: dict[str, Any] | None, says: str,
) -> None:
    with pytest.raises(e2e_sim.Fail, match=says):
        _flow(_Serve(states, log), peers=peers).replay_no_leader(e2e_sim.Step(10.0))
