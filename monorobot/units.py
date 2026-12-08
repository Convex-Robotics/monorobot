"""Human-readable sizes in decimal units, the way Hugging Face and GitHub show them."""

from __future__ import annotations


def format_size(n: float) -> str:
    """``3247159078`` gives ``"3.25 GB"``, ``20000000`` gives ``"20.0 MB"``, ``4096`` gives ``"4 KB"``."""
    n = float(n)
    if n < 1e3:
        return f"{n:.0f} B"
    if n < 1e6:
        return f"{n / 1e3:.0f} KB"
    if n < 1e9:
        return f"{n / 1e6:.1f} MB"
    return f"{n / 1e9:.2f} GB"


__all__ = ["format_size"]
