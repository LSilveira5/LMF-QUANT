"""Date-interval arithmetic for the incremental cache."""

from __future__ import annotations

from datetime import date, timedelta


def merge_ranges(ranges: list[tuple[date, date]]) -> list[tuple[date, date]]:
    """Merge overlapping or adjacent inclusive date ranges."""
    merged: list[tuple[date, date]] = []
    for s, e in sorted(ranges):
        if merged and s <= merged[-1][1] + timedelta(days=1):
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def missing_ranges(start: date, end: date, covered: list[tuple[date, date]]) -> list[tuple[date, date]]:
    """Sub-ranges of [start, end] not covered by any range in ``covered``."""
    gaps: list[tuple[date, date]] = []
    cursor = start
    for s, e in merge_ranges(covered):
        if e < cursor:
            continue
        if s > end:
            break
        if s > cursor:
            gaps.append((cursor, min(end, s - timedelta(days=1))))
        cursor = max(cursor, e + timedelta(days=1))
        if cursor > end:
            break
    if cursor <= end:
        gaps.append((cursor, end))
    return gaps
