"""An app for the run report's tests: the simulated follower with a camera, idle until it is stopped."""

from __future__ import annotations

from monorobot.sdk.app import App

LONGEST_S = 60.0


class ReportSim(App):
    def loop(self) -> None:
        if self.tick >= LONGEST_S * self.rate_hz:
            self.finish()
