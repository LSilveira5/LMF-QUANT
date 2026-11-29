"""Corporate-action adjustments.

Total-return adjustment (exact reinvestment at the ex-date close)
----------------------------------------------------------------
For each ex-dividend date e with cash dividend D_e and close C_e, every bar strictly before e
is multiplied by (C_e / (C_e + D_e)). Factors compound backwards:

    factor_t = prod_{e > t} C_e / (C_e + D_e)        (factor = 1 on and after the last ex-date)

so the adjusted close-to-close return on an ex-date is exactly (C_e + D_e) / C_{e-1} - 1: the
holding-period return of owning the share through the ex-date and receiving the dividend.

Note: Yahoo/CRSP use the approximation (1 - D_e / C_{e-1}), which yields C_e / (C_{e-1} - D_e);
the two differ by a second-order term. The quality report measures the difference.

The factor is computed from the provider's ``close`` + ``dividends`` rather than trusting a
provider ``adj_close``, because provider adjusted closes are rewritten retroactively whenever
a new dividend occurs; mixing cached rows downloaded on different days would then yield an
inconsistent series.

Split adjustment
----------------
``split_adjust`` divides prices before each split date by the cumulative split ratio (and
multiplies volume). Yahoo prices are already split-adjusted and must NOT be passed through it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from lmf_quant.core.enums import PriceAdjustment
from lmf_quant.data.schema import PRICE_COLUMNS

SCALED_COLUMNS = ["open", "high", "low", "close", "adj_close", "dividends", "bid", "ask"]


def apply_price_scale(bars: pd.DataFrame, scale: float | None) -> pd.DataFrame:
    """Prices as delivered -> prices in the listing's trading currency (``assets.price_scale``,
    e.g. 0.01 for a line quoted in pence). Volume is in units and is not scaled. The applied
    scale is recorded in ``attrs['price_scale']``; a scale of 1 returns the frame unchanged."""
    if scale is None or scale == 1.0:
        return bars
    if not scale > 0:
        raise ValueError(f"invalid price scale {scale}")
    out = bars.copy()
    for c in SCALED_COLUMNS:
        if c in out.columns:
            out[c] = out[c] * scale
    out.attrs["price_scale"] = scale
    return out


@dataclass
class AdjustmentResult:
    bars: pd.DataFrame
    factor: pd.Series
    warnings: list[str] = field(default_factory=list)


def total_return_factor(close: pd.Series, dividends: pd.Series) -> tuple[pd.Series, list[str]]:
    warnings: list[str] = []
    div = dividends.fillna(0.0)
    has_div = div > 0
    ratio = pd.Series(1.0, index=close.index)
    valid = has_div & close.notna() & (close > 0)
    ratio[valid] = close[valid] / (close[valid] + div[valid])
    unusable = has_div & ~valid
    if unusable.any():
        warnings.append(
            f"{int(unusable.sum())} dividend(s) ignored: ex-date close missing or non-positive."
        )
    # factor_t = product of ratios strictly after t
    rev_cumprod = ratio.iloc[::-1].cumprod().iloc[::-1]
    factor = rev_cumprod.shift(-1).fillna(1.0)
    return factor, warnings


# Implausible distributions (2026-10-12, Yahoo 1321.T): a cash dividend above this share of the PREVIOUS close is not a
# value a listing pays in one ex-date without a corporate event; it is usually a provider unit error (1321.T: dividends
# 2013-2025 stated per unit BEFORE Yahoo's 1:100 split of 2026-10-05 while the prices are split-adjusted - 111% to
# 184% of the close). A real capital return / liquidation distribution can also exceed it. Policy (user decision
# 2026-10-12): NOTHING is corrected or excluded here - the value is a GRAVE data error (``quality.grave_data_errors``)
# that stops a NEW run unless the configuration sets ``data_quality_override`` (then it is used as served, with a
# strong warning); reproductions and snapshot replays only warn.
IMPLAUSIBLE_DIVIDEND_SHARE = 0.5


def implausible_dividends(bars: pd.DataFrame) -> pd.Series:
    """Bool mask of bars whose cash dividend exceeds ``IMPLAUSIBLE_DIVIDEND_SHARE`` of the previous bar's close (same
    price basis). The first bar has no previous close in the frame: not judged (False) - never a guess from the
    ex-date's own price."""
    div = bars["dividends"].fillna(0.0)
    prev = bars["close"].shift(1)
    return ((div > 0) & (prev > 0) & (div > IMPLAUSIBLE_DIVIDEND_SHARE * prev)).fillna(False)


def apply_price_adjustment(bars: pd.DataFrame, mode: PriceAdjustment) -> AdjustmentResult:
    """Return bars whose OHLC are expressed in the requested price basis."""
    if mode == PriceAdjustment.SPLIT_ONLY:
        return AdjustmentResult(
            bars=bars.copy(),
            factor=pd.Series(1.0, index=bars.index),
            warnings=["Price basis 'split_only': dividends are NOT included in returns."],
        )
    if mode == PriceAdjustment.CASH_INCOME:
        return AdjustmentResult(
            bars=bars.copy(),
            factor=pd.Series(1.0, index=bars.index),
            warnings=["Price basis 'cash_income': distributions are paid to cash on the ex-date, not reinvested."],
        )
    factor, warnings = total_return_factor(bars["close"], bars["dividends"])
    out = bars.copy()
    for col in PRICE_COLUMNS + [c for c in ("bid", "ask") if c in out.columns]:
        out[col] = out[col] * factor
    if not (bars["dividends"] > 0).any():
        warnings.append(
            "No dividend records in the selected period: total-return and price series coincide."
        )
    return AdjustmentResult(bars=out, factor=factor, warnings=warnings)


def split_adjust(bars: pd.DataFrame) -> pd.DataFrame:
    """Back-adjust truly unadjusted prices for splits (split_ratio on the effective date)."""
    ratio = bars["split_ratio"].fillna(1.0).replace(0.0, 1.0)
    # cumulative ratio of splits strictly after t
    cum = ratio.iloc[::-1].cumprod().iloc[::-1].shift(-1).fillna(1.0)
    out = bars.copy()
    for col in PRICE_COLUMNS + ["adj_close"]:
        out[col] = out[col] / cum
    out["volume"] = out["volume"] * cum
    out["dividends"] = out["dividends"] / cum
    return out


def provider_adjustment_deviation(bars: pd.DataFrame, factor: pd.Series) -> float | None:
    """Max relative deviation between our total-return close and the provider's adj_close,
    after normalizing both to the last bar. None if the provider has no adj_close."""
    prov = bars["adj_close"]
    ours = bars["close"] * factor
    mask = prov.notna() & ours.notna() & (prov > 0)
    if mask.sum() < 2:
        return None
    p, o = prov[mask], ours[mask]
    p, o = p / p.iloc[-1], o / o.iloc[-1]
    return float(np.max(np.abs(o / p - 1.0)))


# --- ex-right events (mainland China; B3.5.4, decision 2026-10-11) -------------------------------------------------
# Raw prices (tencent) + corporate-action events (sina) -> the platform's canonical basis (split-adjusted prices,
# split ratio and cash dividend on the ex-date), computed HERE - never a provider's adjusted price.
#
# Event amounts are per share held on the record date (Sina publishes them per 10 shares; the parser divides):
#   b = bonus shares (送股 + 转增), c = pre-tax cash (派息, 税前), r = rights shares (配股) at price p.
# Ex-right reference price (the exchanges' 除权除息参考价 rule):  ref = (P - c + r p) / (1 + b + r), P = last raw close
# before the ex-date. The platform encodes:
#   * bonus / cash event (r = 0): split_ratio = 1 + b and dividends = c / (1 + b) on the ex-date (cash per NEW share,
#     in the ex-date close's units), so a holder's total return across the ex-date, ((1 + b) P_e + c) / P, is exact;
#   * rights-only event (b = c = 0): split_ratio = P / ref (the bonus element of the rights, the same convention as
#     the ex-right reference price); the subscription cash is not modelled as a flow;
#   * rights together with a bonus or a cash dividend on the same ex-date: NOT applied (combined formula not validated
#     against a reference factor) - reported in ``unsupported``;
#   * SEVERAL events on ONE bar (ex-dates inside a suspension or on non-session days, all applied on the next bar -
#     audit 2026-10-12): applied IN SEQUENCE, each on the previous event's reference price (the exchanges' rule: during
#     a suspension the "previous close" of an ex-date is the last reference price), so the bar's step is the product
#     P / ref_1 x ref_1 / ref_2 ...; the cash of an earlier event is expressed per FINAL share (divided by the later
#     bonus ratios). A rights issue (or an event the parser marked unsupported) sharing a bar with another event is NOT
#     applied - every event of that bar is reported in ``unsupported`` (sequence not validated).
# Validation (2026-10-11): the step P / ref reproduces Sina's
# backward ('hfq') factor at every ex-date of 600000 (26 bonus/cash events, |diff| <= 6.3e-14) and the 600030 rights
# issue of 2022-01-27 (|diff| 8.2e-15); the sequence rule reproduces Sina's two steps of 600519 inside the 2006-04-26 ..
# 2006-05-24 suspension (10 bonus + 3.0 cash per 10 ex 05-19, 5.91 cash per 10 ex 05-24). ``ex_right_factor_check``
# repeats that check on every download, BAR BY BAR (Sina's table dates mapped to the first bar on / after them).

# Factor check tolerances (relative, |ours / Sina - 1| per bar; audit 2026-10-12):
# * agreement ``FACTOR_CHECK_TOL``: Sina's factor is published with 16 significant digits and its event amounts per 10
#   shares with at most 5 decimals (a per-share rounding <= 5e-7 CNY), so on reference prices >= 0.5 CNY an exact
#   reproduction differs by <= 1e-6; observed: <= 6.3e-14 (600000), 8e-9 .. 4e-8 where a cash amount has 5 decimals;
# * materiality ``FACTOR_CHECK_MATERIAL``: 1e-3 = 0.1 percentage point of that day's return. Between the two, Sina's
#   step implies a previous close or a cash amount that differs from Tencent's raw close / Sina's own dividend table
#   (not reproducible from the published data): recorded as MINOR, informational.
FACTOR_CHECK_TOL = 1e-6
FACTOR_CHECK_MATERIAL = 1e-3


@dataclass(frozen=True)
class ExRightEvent:
    ex_date: pd.Timestamp                   # naive date
    bonus: float = 0.0                      # bonus + capitalisation shares per share held
    cash: float = 0.0                       # pre-tax cash per share held (per OLD share)
    rights: float = 0.0                     # rights shares per share held
    rights_price: float = 0.0
    record_date: pd.Timestamp | None = None
    announced: pd.Timestamp | None = None
    kind: str = "dividend"                  # dividend | rights | reference_factor
    factor_step: float = 0.0                # kind reference_factor: the step of the provider's own factor (derived)
    unsupported: str | None = None          # set by the parser (e.g. several rights issues on one day): NOT applied

    def reference_price(self, prev_close: float) -> float:
        if self.kind == "reference_factor":
            return prev_close / self.factor_step
        return (prev_close - self.cash + self.rights * self.rights_price) / (1.0 + self.bonus + self.rights)


def _naive_days(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(index)
    return (idx.tz_convert(None) if idx.tz is not None else idx).normalize()


def ex_right_factor_steps(raw_close: pd.Series, events: list[ExRightEvent],
                          tick: float | None = None) -> list[dict]:
    """For each event inside the bars' span: the bar it applies to (first bar on/after the ex-date), the last raw
    close before it and the factor step. Events on the SAME bar are chained in ex-date order: a later one's step is
    taken on the reference price left by the earlier one (``chained_on``), rounded to ``tick`` when given (the
    exchanges publish the ex-right reference price - the next ex-date's "previous close" during a suspension - in
    price ticks: 0.01 CNY for A shares; Sina's factor for 600519 2006-05-24 implies 45.56, i.e. (91.41 - 0.3) / 2
    = 45.555 rounded), so the bar's step is the product of its events' steps. Events whose prices are missing are
    reported with ``step`` None."""
    days = _naive_days(raw_close.index)
    out = []
    chain: dict[int, float] = {}            # bar position -> reference price after the last event on it
    for ev in sorted(events, key=lambda e: e.ex_date):
        ex = pd.Timestamp(ev.ex_date).normalize()
        pos = int(days.searchsorted(ex, side="left"))
        rec = {"ex_date": ex.date().isoformat(), "event": ev, "bar": None, "prev_close": None, "step": None}
        if pos >= len(days):
            rec["why"] = "ex-date after the last bar"
            out.append(rec)
            continue
        if pos == 0:
            rec["why"] = ("no raw close before the ex-date in the bars (series start, or the download did not reach "
                          "back far enough)")
            out.append(rec)
            continue
        prev = float(raw_close.iloc[pos - 1])
        base = chain.get(pos, prev)
        rec.update(bar=days[pos].date().isoformat(), prev_close=prev)
        if pos in chain:
            rec["chained_on"] = base
        ref = ev.reference_price(base) if base > 0 else float("nan")
        if not (ref > 0):
            rec["why"] = "non-positive reference price"
        else:
            rec["step"] = base / ref
            # half-up to the tick (the exchanges' rounding), the 1e-9 absorbs binary noise (45.555 / 0.01 = 4555.4999..)
            chain[pos] = round(math.floor(ref / tick + 0.5 + 1e-9) * tick, 10) if tick else ref
        out.append(rec)
    return out


def apply_ex_right_events(raw: pd.DataFrame, events: list[ExRightEvent],
                          tick: float | None = None) -> tuple[pd.DataFrame, dict]:
    """Raw daily bars + events -> canonical bars (split-adjusted with ``split_adjust``; split ratio and cash dividend
    on the bar of the ex-date) and a report ``{"applied": [...], "unsupported": [...], "outside": [...]}``. An event
    whose ex-date has no bar (suspension) is applied on the first bar after it, said in the report; several events on
    one bar are applied in sequence (module notes; ``tick``: see ``ex_right_factor_steps``); nothing is filled."""
    out = raw.copy()
    out["split_ratio"] = out["split_ratio"].fillna(1.0)
    out["dividends"] = out["dividends"].fillna(0.0)
    report: dict[str, list] = {"applied": [], "unsupported": [], "outside": []}
    recs = ex_right_factor_steps(raw["close"], events, tick)
    on_bar: dict[str, list[ExRightEvent]] = {}
    for rec in recs:
        if rec["bar"] is not None and rec["event"].kind != "reference_factor":
            on_bar.setdefault(rec["bar"], []).append(rec["event"])
    blocked = {b for b, evs in on_bar.items() if len(evs) > 1 and any(e.rights or e.unsupported for e in evs)}
    for rec in recs:
        ev: ExRightEvent = rec.pop("event")
        info = {"ex_date": rec["ex_date"], "kind": ev.kind, "bonus": ev.bonus, "cash": ev.cash, "rights": ev.rights,
                "rights_price": ev.rights_price}
        if rec["bar"] is None:
            report["outside"].append({**info, "why": rec.get("why")})
            continue
        info["bar"] = rec["bar"]
        if ev.unsupported:
            report["unsupported"].append({**info, "why": ev.unsupported})
            continue
        if ev.rights and (ev.bonus or ev.cash):
            report["unsupported"].append({**info, "why": "rights issue on the same ex-date as a bonus/cash dividend: "
                                                         "combined formula not validated - NOT applied"})
            continue
        if ev.kind != "reference_factor" and rec["bar"] in blocked:
            report["unsupported"].append({**info, "why": "several events on one bar (no session between their "
                                                         "ex-dates) including a rights issue or an unsupported event: "
                                                         "sequence not validated - NOT applied"})
            continue
        if rec["step"] is None:
            report["unsupported"].append({**info, "why": rec.get("why")})
            continue
        ts = out.index[_naive_days(out.index) == pd.Timestamp(rec["bar"])][0]
        as_split = bool(ev.rights) or ev.kind == "reference_factor"
        mult = rec["step"] if as_split else 1.0 + ev.bonus
        # cash already on this bar (an earlier event of the same suspension) is re-expressed per NEW share
        cash = 0.0 if as_split else ev.cash / mult
        out.loc[ts, "dividends"] = out.loc[ts, "dividends"] / mult + cash
        out.loc[ts, "split_ratio"] *= mult
        extra = {}
        if rec["bar"] != rec["ex_date"]:
            extra["note"] = "no bar on the ex-date (suspension): applied on the next bar"
        if "chained_on" in rec:
            extra["chained_on"] = rec["chained_on"]
        report["applied"].append({**info, "prev_close": rec["prev_close"], "step": rec["step"], **extra})
    if (out["split_ratio"] != 1.0).any():
        out = split_adjust(out)
    return out, report


def reference_steps_by_bar(reference: dict[str, float], bars: pd.DatetimeIndex, start: str | None = None,
                           end: str | None = None) -> dict[str, dict]:
    """Sina's backward factor table {date: cumulative factor} as steps PER BAR: each table date's step (factor on it /
    factor on the previous table date) is assigned to the first bar on or after it, and steps sharing a bar are
    multiplied -> {bar: {"step", "dates"}}. Dates not after ``start`` (the first raw bar) or after ``end`` are
    ignored."""
    days = sorted(d for d in reference if d > "1900-01-01")
    bar_days = _naive_days(bars)
    out: dict[str, dict] = {}
    for p, d in zip(days, days[1:], strict=False):
        if (start and d <= start) or (end and d > end):
            continue
        pos = int(bar_days.searchsorted(pd.Timestamp(d), side="left"))
        if pos >= len(bar_days):
            continue
        rec = out.setdefault(bar_days[pos].date().isoformat(), {"step": 1.0, "dates": []})
        rec["step"] *= reference[d] / reference[p]
        rec["dates"].append(d)
    return out


def _prev_table_date(reference: dict[str, float], d: str) -> str:
    days = sorted(x for x in reference if x > "1900-01-01")
    return days[days.index(d) - 1]


def ex_right_factor_check(steps: list[dict], reference: dict[str, float], start: str | None = None,
                          end: str | None = None, tol: float = FACTOR_CHECK_TOL,
                          bars: pd.DatetimeIndex | None = None, material: float = FACTOR_CHECK_MATERIAL) -> dict:
    """Compare our factor steps (``report["applied"]``: ``bar`` / ``step``) with a provider's backward factor table
    {date: cumulative factor} (Sina 'hfq'; a quality check only, never used to adjust) BAR BY BAR: ours = product of
    the steps applied on a bar, the reference's = product of its table steps mapped to that bar
    (``reference_steps_by_bar``; without ``bars`` a table date must equal the bar). Dates not after ``start`` (the
    first raw bar) or after ``end`` are ignored. Tolerances are RELATIVE: ``tol`` (agreement) and ``material``
    (module notes). Returns the comparison, the disagreements (largest first), the reference steps with no event of
    ours (e.g. a share-structure reform absent from the dividend table) with their steps, and our steps the reference
    does not show."""
    if bars is not None:
        ref_bars = reference_steps_by_bar(reference, bars, start, end)
    else:
        days = sorted(d for d in reference if d > "1900-01-01")
        ref_bars = {d: {"step": reference[d] / reference[p], "dates": [d]}
                    for p, d in zip(days, days[1:], strict=False)
                    if (not start or d > start) and (not end or d <= end)}
    has_events = bool(steps)
    ours: dict[str, float] = {}
    ex_dates: dict[str, set[str]] = {}
    for s in steps:
        ours[s["bar"]] = ours.get(s["bar"], 1.0) * s["step"]
        ex_dates.setdefault(s["bar"], set()).add(s.get("ex_date", s["bar"]))
    # L4 (red team 2026-10-12): the reference dates a step one SESSION before (or after) the bar our event falls on
    # (both bars exist): a reference step on a neighbouring bar with no event of ours, reproducing our step within
    # ``material``, is the SAME event - matched to our bar (``shifted_reference_steps``), never derived a second time
    shifted: list[dict] = []
    if bars is not None:
        bar_list = [d.date().isoformat() for d in _naive_days(bars)]
        pos = {d: i for i, d in enumerate(bar_list)}
        for b in sorted(ours):
            if b in ref_bars or b not in pos:
                continue
            for k in (pos[b] - 1, pos[b] + 1):
                if not 0 <= k < len(bar_list):
                    continue
                nb = bar_list[k]
                if nb in ref_bars and nb not in ours and abs(ours[b] / ref_bars[nb]["step"] - 1.0) <= material:
                    ref_bars = {**{x: v for x, v in ref_bars.items() if x != nb}, b: ref_bars[nb]}
                    ex_dates[b] = ex_dates[b] | set(ref_bars[b]["dates"])
                    shifted.append({"bar": b, "reference_bar": nb, "reference_dates": ref_bars[b]["dates"]})
                    break
    # a bar where the reference ALSO has a step dated on a day none of our events falls on (e.g. 600519 2006-05-25:
    # Sina steps on the ex-dates 05-19 and 05-24 plus one on the resumption day, the share-structure reform, absent
    # from the dividend table): when the steps dated on our ex-dates reproduce ours within ``material`` (M2: a MINOR
    # difference of our event must not drop the reform step), the remaining ones are reference steps WITHOUT an event
    # on that bar (listed below, ``partial``; ``first_date`` = the earliest of their table dates, used to order the
    # derived step among the bar's events - L3); otherwise the whole bar is compared
    extra: dict[str, dict] = {}
    for b in list(ours):
        if b not in ref_bars:
            continue
        dates = ref_bars[b]["dates"]
        matched = [d for d in dates if d in ex_dates[b]]
        unmatched = [d for d in dates if d not in ex_dates[b]]
        if not (matched and unmatched) or abs(ours[b] / ref_bars[b]["step"] - 1.0) <= tol:
            continue
        m_step = float(np.prod([reference[d] / reference[_prev_table_date(reference, d)] for d in matched]))
        if abs(ours[b] / m_step - 1.0) <= material:
            extra[b] = {"step": ref_bars[b]["step"] / m_step, "dates": unmatched, "partial": True}
            ref_bars = {**ref_bars, b: {"step": m_step, "dates": matched}}
    rel = {b: abs(ours[b] / ref_bars[b]["step"] - 1.0) for b in ours if b in ref_bars}
    max_abs = max((abs(ours[b] - ref_bars[b]["step"]) for b in rel), default=None)
    max_rel = max(rel.values()) if rel else None
    # nothing compared while we DID apply events (empty / shifted reference): the check proves nothing -> None
    within = (max_rel <= tol) if rel else (None if has_events else True)
    disagreements = [{"bar": b, "ours": ours[b], "reference": ref_bars[b]["step"], "rel_diff": rel[b],
                      "reference_dates": ref_bars[b]["dates"]}
                     for b in sorted(rel, key=lambda x: (-rel[x], x)) if rel[b] > tol]
    missing = {b: v for b, v in ref_bars.items() if b not in ours and abs(v["step"] - 1) > tol}
    missing.update({b: v for b, v in extra.items() if abs(v["step"] - 1) > tol})
    return {"compared": len(rel), "max_abs_diff": max_abs, "max_rel_diff": max_rel,
            "within_tolerance": within, "tolerance": tol, "materiality": material,
            **({"note": "no event of ours could be compared with the reference factor (empty or shifted table): the "
                        "check is INCONCLUSIVE"} if within is None else {}),
            "disagreements": disagreements[:30],
            "material_disagreements": sorted(d["bar"] for d in disagreements if d["rel_diff"] > material),
            "minor_disagreements": sorted(d["bar"] for d in disagreements if d["rel_diff"] <= material),
            "reference_steps_without_event": sorted(missing),
            "reference_steps_without_event_detail": {b: missing[b] for b in sorted(missing)},
            "shifted_reference_steps": shifted,
            "events_without_reference_step": sorted(b for b in ours if b not in ref_bars)}
