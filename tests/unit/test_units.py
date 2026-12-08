"""``monorobot.units.format_size`` — one decimal rule for every size shown to users."""

from __future__ import annotations

import pytest

from monorobot.units import format_size


@pytest.mark.parametrize(
    ("n", "text"),
    [
        (0, "0 B"),
        (999, "999 B"),
        (4096, "4 KB"),
        (540_217, "540 KB"),
        (20_000_000, "20.0 MB"),
        (906_712_520, "906.7 MB"),
        (3_247_159_078, "3.25 GB"),
        (14_010_000_000, "14.01 GB"),
    ],
)
def test_sizes_match_what_hugging_face_and_github_show(n: int, text: str) -> None:
    assert format_size(n) == text
