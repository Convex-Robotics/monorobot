"""{{MODULE_CLASS}} — streaming reusable computation block.

Runs its own background thread pulling from a source (typically a camera
or microphone device). Consumers read the latest result non-blocking via
``.latest_output()``.
"""

from __future__ import annotations

from monorobot.sdk.module import StreamingModule


class {{MODULE_CLASS}}(StreamingModule):
    def on_setup(self) -> None:
        """Runs once before the background thread starts. Load models here."""
        pass

    def process(self, sample):
        """Called on every sample the source produces. Return whatever
        consumers should see via ``latest_output()``.
        """
        raise NotImplementedError("fill this in")

    def on_teardown(self) -> None:
        """Runs at App shutdown, after the background thread has stopped."""
        pass
