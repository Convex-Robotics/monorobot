"""``JobCancelled``: long work stops with it when the job running it is cancelled."""

from __future__ import annotations


class JobCancelled(Exception):
    """The job running this work was cancelled; whatever it was doing stops here."""


__all__ = ["JobCancelled"]
