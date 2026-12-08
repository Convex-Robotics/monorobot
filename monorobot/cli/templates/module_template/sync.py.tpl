"""{{MODULE_CLASS}} — synchronous reusable computation block.

Call ``.process(...)`` from your App's ``loop()`` when the work fits in
the frame budget. For jobs that don't (heavy segmentation, VAD, etc.),
scaffold with ``monorobot module create --streaming <name>`` instead.
"""

from __future__ import annotations

from monorobot.sdk.module import Module


class {{MODULE_CLASS}}(Module):
    def setup(self) -> None:
        """Runs once when App.attach_module() is called. Load models, open files, etc."""
        pass

    def process(self, *args, **kwargs):
        """The module's job. Called synchronously by your loop()."""
        raise NotImplementedError("fill this in")

    def teardown(self) -> None:
        """Runs at App shutdown. Close files, release GPU memory, etc."""
        pass
