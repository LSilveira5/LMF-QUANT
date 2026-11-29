"""Drawdown analysis.

Drawdown at t is V_t / max_{s<=t} V_s - 1 (non-positive). An episode starts at a peak,
reaches its trough and ends at the first observation that recovers the prior peak. An
episode still underwater at the end of the sample has ``recovery = None``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


def drawdown_series(equity: pd.Series) -> pd.Series:
    return equity / equity.cummax() - 1.0


def max_drawdown(equity: pd.Series) -> float:
    if len(equity) < 2:
        return float("nan")
    return float(drawdown_series(equity).min())


@dataclass(frozen=True)
class DrawdownEpisode:
    peak: pd.Timestamp
    trough: pd.Timestamp
    recovery: pd.Timestamp | None
    depth: float
    bars_to_trough: int
    bars_to_recovery: int | None
    duration_days: int  # peak -> recovery (or -> last observation if unrecovered)

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("peak", "trough", "recovery"):
            d[k] = d[k].isoformat() if d[k] is not None else None
        return d


def drawdown_episodes(equity: pd.Series) -> list[DrawdownEpisode]:
    """All drawdown episodes sorted by depth (deepest first)."""
    if len(equity) < 2:
        return []
    dd = drawdown_series(equity).to_numpy()
    idx = equity.index
    episodes: list[DrawdownEpisode] = []
    i, n = 0, len(dd)
    while i < n:
        if dd[i] < 0:
            start = i - 1  # peak is the last bar at drawdown zero
            j = i
            while j < n and dd[j] < 0:
                j += 1
            segment = dd[i:j]
            trough = i + int(np.argmin(segment))
            recovered = j < n
            end = j if recovered else n - 1
            episodes.append(
                DrawdownEpisode(
                    peak=idx[start],
                    trough=idx[trough],
                    recovery=idx[j] if recovered else None,
                    depth=float(segment.min()),
                    bars_to_trough=trough - start,
                    bars_to_recovery=(j - start) if recovered else None,
                    duration_days=int((idx[end] - idx[start]).days),
                )
            )
            i = j
        else:
            i += 1
    episodes.sort(key=lambda e: e.depth)
    return episodes


def drawdown_summary(equity: pd.Series) -> dict:
    episodes = drawdown_episodes(equity)
    if not episodes:
        return {
            "max_drawdown": 0.0 if len(equity) >= 2 else None,
            "average_drawdown": None,
            "max_drawdown_duration_days": None,
            "max_drawdown_peak": None,
            "max_drawdown_trough": None,
            "max_drawdown_recovery": None,
        }
    worst = episodes[0]
    return {
        "max_drawdown": worst.depth,
        "average_drawdown": float(np.mean([e.depth for e in episodes])),
        "max_drawdown_duration_days": max(e.duration_days for e in episodes),
        "max_drawdown_peak": worst.peak.isoformat(),
        "max_drawdown_trough": worst.trough.isoformat(),
        "max_drawdown_recovery": worst.recovery.isoformat() if worst.recovery is not None else None,
    }
