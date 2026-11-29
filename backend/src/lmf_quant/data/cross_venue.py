"""Cross-venue COPIES (audit rt8 H1, 2026-10-16): two listings of one company on different venues whose stored provider
series are IDENTICAL day after day are not two markets - the provider served one venue's history under the other's code.

Yahoo's ``AXISBANK.BO`` is a verbatim copy of ``AXISBANK.NS`` (open, high, low, close AND volume, 685 consecutive sessions
1998-11-27..2001-07-12 and 944 sessions in all against the 6,963 the two share), while the eight other NSE / BSE pairs held
have no identical run longer than a handful of sessions (and never with equal volume). Two exchanges cannot print the same
volume for 685 sessions: the days are one venue's, shown twice, so a backtest holding both would see one price and one
liquidity twice and a BSE-only study would use NSE volume.

``detect_copies`` finds, for a listing, the runs of at least ``MIN_RUN`` consecutive common sessions with identical OHLC and
identical positive volume against each TWIN (same provider, same code before the suffix, another venue). WHICH side inherited
the days cannot be proved from the data (both series carry the same bars); the platform decides by a documented, evidenced
rule per venue pair (``COPY_HEIR``): for NSE / BSE the BSE listing is the heir. Evidence (limited, stated): Yahoo's ``.BO``
coverage is the defective one (15 of 25 large-cap ``.BO`` symbols are one-bar stubs, numeric scrip codes are empty), the copied
bars start exactly at the NSE series' first bar (1998-11-27) and the ``.BO`` series regains its own, lower BSE volume when the
copy ends (2005-06-03: 262,255 against NSE's 1,357,690). It is a decision, not a proof: if the roles were reversed the NSE
listing would be the one shown with BSE volume for 1998-2002. For an unknown pair NOTHING is withheld and the verdict is ``unresolved``
(a strong alert on both listings). The verdict is stored in the heir's metadata (``cross_venue_copy``); ``load_bars`` withholds
exactly those dates (the stored rows are unchanged; a copied day carrying a dividend or split is KEPT and listed) and the quality
report says so (``cross_venue_copy_alert``). A copy PERIOD is the span between anchor runs (>= 20 identical sessions) separated by at most 5
touched days (``copy_dates``): AXISBANK.BO is identical to AXISBANK.NS on 932 of the 936 sessions 1998-11-27..2002-06-26.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime

import numpy as np
import pandas as pd

MIN_RUN = 20
BRIDGE = 5
PRICE_COLS = ("open", "high", "low", "close")
# venue pair -> the venue whose listing INHERITED the copied days (evidence in the module docstring)
COPY_HEIR: dict[frozenset, str] = {frozenset({"XNSE", "XBOM"}): "XBOM"}
_SUFFIX = re.compile(r"^(.+)\.([A-Z]{1,4})$")


def root_symbol(symbol: str | None) -> str | None:
    """The code before the market suffix (``AXISBANK.BO`` -> ``AXISBANK``); None for a symbol without one (indices, ...)."""
    m = _SUFFIX.match((symbol or "").strip().upper())
    return m.group(1) if m else None


def _aligned(a: pd.DataFrame, b: pd.DataFrame):
    """(common sessions, boolean 'identical OHLC and identical positive volume' per common session)."""
    def naive(df):
        idx = pd.DatetimeIndex(df.index)
        out = df.copy()
        out.index = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
        return out

    xa, xb = naive(a), naive(b)
    common = xa.index.intersection(xb.index)
    if not len(common):
        return common, np.zeros(0, dtype=bool)
    ra, rb = xa.loc[common], xb.loc[common]
    same = (ra[list(PRICE_COLS)].to_numpy() == rb[list(PRICE_COLS)].to_numpy()).all(axis=1)
    same &= ra["volume"].to_numpy() == rb["volume"].to_numpy()
    same &= ra["volume"].fillna(0).to_numpy() > 0
    return common, same


def _runs(same: np.ndarray, min_run: int) -> list[tuple[int, int]]:
    """(first, last) positions of the runs of at least ``min_run`` consecutive True values."""
    out, start = [], None
    for i, ok in enumerate(same):
        if ok and start is None:
            start = i
        if start is not None and (not ok or i == len(same) - 1):
            last = i if ok else i - 1
            if last - start + 1 >= min_run:
                out.append((start, last))
            start = None
    return out


def identical_runs(a: pd.DataFrame, b: pd.DataFrame, min_run: int = MIN_RUN) -> list[tuple[str, str, int]]:
    """Runs (first date, last date, sessions) of at least ``min_run`` CONSECUTIVE common sessions where both listings have
    identical open / high / low / close and identical volume > 0. ``a`` and ``b`` are daily bars."""
    if a is None or b is None or a.empty or b.empty:
        return []
    common, same = _aligned(a, b)
    return [(common[i].date().isoformat(), common[j].date().isoformat(), j - i + 1) for i, j in _runs(same, min_run)]


def copy_dates(a: pd.DataFrame, b: pd.DataFrame, min_run: int = MIN_RUN, bridge: int = BRIDGE) -> list[str]:
    """The IDENTICAL sessions of the copy PERIODS: runs of >= ``min_run`` sessions are anchors; two anchors separated by at most
    ``bridge`` non-identical common sessions are one period (a copy with a few touched days), and every identical session
    inside a period - the short runs between the anchors too - is a copied day. Non-identical days stay (they are not copies);
    identical days outside the periods stay (coincidence)."""
    if a is None or b is None or a.empty or b.empty:
        return []
    common, same = _aligned(a, b)
    anchors = _runs(same, min_run)
    periods: list[list[int]] = []
    for i, j in anchors:
        if periods and int((~same[periods[-1][1] + 1:i]).sum()) <= bridge:
            periods[-1][1] = j
        else:
            periods.append([i, j])
    return [common[k].date().isoformat() for i, j in periods for k in range(i, j + 1) if same[k]]


def detect_copies(asset, twin, asset_bars: pd.DataFrame, twin_bars: pd.DataFrame, min_run: int = MIN_RUN) -> dict | None:
    """The verdict about ``asset`` against ``twin`` (a record to store on the HEIR) or None when there is no copy.
    ``decision``: ``heir`` (this listing inherited the days and they are withheld), ``origin`` (the twin did: recorded for
    the alert only) or ``unresolved`` (an unknown venue pair: nothing is withheld)."""
    runs = identical_runs(asset_bars, twin_bars, min_run)
    if not runs:
        return None
    dates = copy_dates(asset_bars, twin_bars, min_run)
    heir_venue = COPY_HEIR.get(frozenset({(asset.exchange or "").upper(), (twin.exchange or "").upper()}))
    if heir_venue is None:
        decision = "unresolved"
    else:
        decision = "heir" if (asset.exchange or "").upper() == heir_venue else "origin"
    return {"twin": twin.symbol, "twin_listing_id": twin.id, "twin_venue": twin.exchange, "decision": decision,
            "min_run": min_run, "bridge": BRIDGE, "runs": [list(r) for r in runs], "sessions": len(dates),
            "dates": dates if decision == "heir" else [],
            "rule": ("COPY_HEIR: the BSE listing is the heir (a decision, not a proof; see data/cross_venue.py)" if heir_venue
                     else "unknown venue pair: nothing withheld"),
            "detected_at": datetime.now(UTC).isoformat(timespec="seconds")}


def withhold_cross_venue_copy(bars: pd.DataFrame, asset) -> tuple[pd.DataFrame, dict | None]:
    """(bars without the copied days, record) for a listing whose metadata holds a ``heir`` verdict; else (bars, None). A
    copied day carrying a dividend or split is KEPT and listed. Nothing is stored differently or filled."""
    verdict = ((getattr(asset, "metadata_", None) or {}).get("cross_venue_copy")) or {}
    if verdict.get("decision") != "heir" or not verdict.get("dates") or bars is None or bars.empty:
        return bars, None
    idx = pd.DatetimeIndex(bars.index)
    days = (idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")).normalize().tz_localize(None)
    off = days.isin(pd.DatetimeIndex(verdict["dates"]))
    if not off.any():
        return bars, None
    events = pd.Series(False, index=bars.index)
    if "dividends" in bars:
        events |= bars["dividends"].fillna(0).ne(0)
    if "split_ratio" in bars:
        events |= bars["split_ratio"].fillna(1).ne(1)
    events = events.to_numpy()
    drop = off & ~events
    dropped = bars.index[drop]
    record = {"twin": verdict["twin"], "withheld": int(drop.sum()),
              "first": dropped[0].date().isoformat() if len(dropped) else None,
              "last": dropped[-1].date().isoformat() if len(dropped) else None,
              "runs": verdict["runs"], "kept_with_events": [d.date().isoformat() for d in bars.index[off & events]]}
    out = bars[~drop]
    out.attrs = dict(bars.attrs)
    return out, record
