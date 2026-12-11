"""Shared statistical helpers."""

from __future__ import annotations

from typing import Any, List, Optional, Sequence


def holm_adjust(p_values: Sequence[Optional[float]]) -> List[Any]:
    """Return Holm-Bonferroni step-down adjusted p-values in original order.

    ``None`` entries are preserved in-place and excluded from the family size.
    """
    if not p_values:
        return []
    valid_indices = [i for i, p in enumerate(p_values) if p is not None]
    adjusted: List[Any] = [None] * len(p_values)
    if not valid_indices:
        return adjusted
    order = sorted(valid_indices, key=lambda idx: float(p_values[idx]))  # type: ignore[arg-type]
    running_max = 0.0
    total = len(order)
    for rank, idx in enumerate(order):
        running_max = max(running_max, min(1.0, (total - rank) * float(p_values[idx])))  # type: ignore[arg-type]
        adjusted[idx] = running_max
    return adjusted
