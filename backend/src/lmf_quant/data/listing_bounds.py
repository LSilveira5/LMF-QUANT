"""Bars before the OFFICIAL listing date are not part of the tradable series (audit rt7 M6, 2026-10-16).

A provider series is keyed by the CURRENT code: Yahoo's ``3711.TW`` (ASE Technology Holding, listed on TWSE
2018-04-30) carries the stitched history of its predecessor ASE 2311 from 2000 and a ``split_ratio`` 0.5 on the listing
day (the merger ratio). Before the official listing date the asset does not exist on the venue, so those bars are CUT
when bars are loaded - for listings whose ``listed_at`` comes from an OFFICIAL list (``listed_at_source.kind ==
"official_list"``, TWSE ``t187ap03_L``; or ``"evidenced_listing"``: a date with a cited source, ``data.listing_evidence``, audit
rt8 H1) and ONLY for them: a first-bar date (Yahoo ``firstTradeDate``) is not a listing
date. Nothing is deleted from storage; the cut is reported as a quality alert and in ``bars.attrs["before_listing_cut"]``.
Corporate events inside the cut part (dividends, splits) are not applied, and a split factor on the listing day itself
(the conversion ratio) is reset to 1 and reported.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

OFFICIAL_KIND = "official_list"
CUT_KINDS = frozenset({OFFICIAL_KIND, "evidenced_listing"})


def official_listing_date(asset) -> date | None:
    """``asset.listed_at`` when it is an official listing date, else None (first-bar dates never cut anything)."""
    meta = getattr(asset, "metadata_", None) or {}
    src = meta.get("listed_at_source") or {}
    if not isinstance(src, dict) or src.get("kind") not in CUT_KINDS:
        return None
    return getattr(asset, "listed_at", None)


def cut_before_official_listing(bars: pd.DataFrame, asset) -> tuple[pd.DataFrame, dict | None]:
    """(bars from the official listing date on, record) or (bars, None) when nothing is cut."""
    listed = official_listing_date(asset)
    if listed is None or bars is None or bars.empty:
        return bars, None
    idx = pd.DatetimeIndex(bars.index)
    days = (idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")).normalize().tz_localize(None)
    before = np.asarray(days < pd.Timestamp(listed))
    if not before.any():
        return bars, None
    cut = bars[before]
    events: dict = {}
    div = cut["dividends"].fillna(0).ne(0) if "dividends" in cut else pd.Series(False, index=cut.index)
    spl = cut["split_ratio"].fillna(1).ne(1) if "split_ratio" in cut else pd.Series(False, index=cut.index)
    if div.any():
        events["dividends"] = int(div.sum())
    if spl.any():
        events["splits"] = int(spl.sum())
    out = bars[~before].copy()
    out.attrs = dict(bars.attrs)
    record = {"listed_at": listed.isoformat(), "dropped": int(before.sum()),
              "first": cut.index[0].date().isoformat(), "last": cut.index[-1].date().isoformat(),
              "events_dropped": events, "split_reset": None}
    if len(out) and "split_ratio" in out and out["split_ratio"].iloc[0] != 1.0 and out.index[0].date() == listed:
        record["split_reset"] = {"date": listed.isoformat(), "was": float(out["split_ratio"].iloc[0])}
        out.iloc[0, out.columns.get_loc("split_ratio")] = 1.0
    return out, record
