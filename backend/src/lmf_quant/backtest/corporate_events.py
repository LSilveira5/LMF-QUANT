"""Corporate events in the ACCOUNTING of a run (rules_v7, engine 0.14.0, B3.6.5) - pure functions over the bars a run
loaded and the corporate-actions ledger it read (``data.corporate_actions``); no I/O. The runner turns their output
into engine inputs (``EngineInputs.income_settlement`` / ``quantity_factor`` / ``cash_in_lieu`` / redemption values).

The bars stay the engine's numerical input: dividends and split ratios are the ones EMBEDDED in the provider's bars.
The ledger contributes only what the bars cannot say, and never something the bars already carry (invariant I1):

* payment TIMING of a cash dividend the bars carry (``payment_schedule``): the bar's amount is split over the ledger
  records of the bars' provider on that ex-date (proportionally to their cash), each paid on its ``payment_date``.
  A record without a payment date (or a provider whose records have none: Yahoo, Tencent / Sina, CSV) leaves the
  whole bar amount as cash on the ex bar - the pre-v7 rule - and is reported (``dividend_payment_date_missing``).
* a cash dividend stated in another currency than the listing's that the bars do NOT carry (``foreign_cash_events``;
  Alpaca's bars drop non-USD dividends): its amount, to be converted by the caller at the ex-close fixing.
* a stock dividend the provider's prices do NOT carry (``stock_dividend_factors``). Rule per provider (I1):

  ==================  ======================================================================================
  provider            stock dividend / bonus in the bars?
  ==================  ======================================================================================
  ``alpaca``          NO - its bars apply forward / reverse splits and cash dividends only (``alpaca.apply_actions``);
                      stock dividends are reported in the ledger -> applied to the QUANTITY when the ledger has the
                      factor (``ratio_new`` / ``ratio_old``), the ex bar has no split step and the price falls by the
                      factor (``PRICE_EVIDENCE_TOL``)
  ``yahoo``           YES - a bonus / stock dividend is a split step of the bars (prices retro-adjusted): never applied
  ``tencent``/``sina`` YES - bonus shares are applied at ingestion (``adjustments.apply_ex_right_events``): never
  ``csv*``            YES - the user's split column: never
  ``b3_cotahist``     raw prices, markers without a factor: never (warning ``br_unadjusted_event_in_window``)
  ==================  ======================================================================================

* the terminal value of a cash merger (``merger_terminal``): the acquiree-side record effective on, or within
  ``MERGER_GAP_DAYS`` after, the last bar of a DELISTED listing (a record on an earlier date belongs to another
  security that used the same ticker - Alpaca reports by symbol: COR 2021-12-28 is CoreSite, not today's COR).

Knowledge (decisions, B3.6.4): ``visible_dividends`` moves a bar dividend to the first bar at / after the
``usable_from`` of its knowledge row when that is after the ex bar (by construction of ``knowledge_v*`` it never
is: the ex bar reveals the event), so a trailing criterion never counts an event before it is usable.
"""

from __future__ import annotations

import json
import math
from datetime import date, timedelta

import numpy as np
import pandas as pd

from lmf_quant.data import corporate_actions as ca

QUANTITY_EVENT_PROVIDERS = frozenset({"alpaca"})   # providers whose prices do NOT carry stock dividends (table above)
QUANTITY_EVENT_TYPES = ("stock_dividend",)
PRICE_EVIDENCE_TOL = 0.25      # |ln(prev close / ex open) - ln(factor)| <= max(TOL x ln(factor), PRICE_EVIDENCE_FLOOR)
PRICE_EVIDENCE_FLOOR = 0.02
MERGER_GAP_DAYS = 10
PAYMENT_DELAY_LIMIT_DAYS = 120   # a payment date this far after the ex-date is used but reported (data check)
CASH_MERGER_KINDS = ("cash_mergers", "stock_and_cash_mergers")
# knowledge bases a decision accepts by default (architect 2026-10-21): the CVM IPE text tier (< 2022-10-07) is opt-in
DEFAULT_KNOWLEDGE_BASES = ("cvm_ipe_decision_filing", "provider_announcement")
KNOWLEDGE_BASES = ("cvm_ipe_decision_filing", "cvm_ipe_text_match", "provider_announcement", "ex_bar_open")
TEXT_TIER = "cvm_ipe_text_match"


def _days(index) -> np.ndarray:
    idx = pd.DatetimeIndex(index)
    return np.array([d.date() for d in (idx.tz_convert(None) if idx.tz is not None else idx)])


def _provider_at(intervals: list[dict], d: date) -> str | None:
    for iv in intervals:
        if "from" in iv and iv["from"] <= d.isoformat() <= iv["to"]:
            return iv.get("provider")
    return None


def _cash_rows(ledger: pd.DataFrame | None, provider: str | None) -> dict[date, list[dict]]:
    """Applicable current cash-dividend records of the bars' provider (``reference_rows``), by ex-date; possible /
    reviewed duplicates are never expected in the bars (H2) and are left out."""
    if provider is None:
        return {}
    out: dict[date, list[dict]] = {}
    for r in ca._applicable_rows(ca.reference_rows(ledger, provider)):
        if r["action_type"] == "cash_dividend" and not ca._possible_duplicate(r):
            out.setdefault(r["ex_date"], []).append(r)
    return out


def payment_schedule(bars: pd.DataFrame, ledger: pd.DataFrame | None, backfill: dict | None = None, *,
                     foreign: list[dict] | None = None, anomalies: list | None = None
                     ) -> tuple[dict[date, list[tuple[float, date]]], list[date]]:
    """(schedule, missing): ``schedule[ex]`` = [(share of the bar's dividend, payment date)] for each bar dividend whose
    ledger records (bars' provider, same ex-date) all have a payment date; ``missing`` = the ex-dates of bar dividends
    paid on the ex bar for lack of one (no record, a record without payment date, or zero cash in the records).
    ``foreign``: the foreign-currency records ADDED to ``bars`` (``foreign_cash_events``, only on dates whose bar had no
    dividend): those dates are scheduled by their own payment dates. ``anomalies`` (out): a payment date before the
    ex-date (paid on the ex bar) or more than ``PAYMENT_DELAY_LIMIT_DAYS`` after it (used) - {ex_date, payment_date,
    kind}."""
    if bars is None or bars.empty or "dividends" not in bars:
        return {}, []
    added: dict[date, list[dict]] = {}
    for x in foreign or []:
        added.setdefault(x["ex_date"], []).append(x)
    intervals = ca.event_source_intervals(bars, backfill)
    rows_by: dict[str | None, dict[date, list[dict]]] = {}
    sched: dict[date, list[tuple[float, date]]] = {}
    missing: list[date] = []
    div = bars["dividends"].fillna(0.0).to_numpy(dtype="float64")
    for d, v in zip(_days(bars.index), div, strict=True):
        if v == 0.0:
            continue
        if d in added:
            recs = [{"payment_date": x.get("payment_date"), "cash_amount": x["amount"]} for x in added[d]]
        else:
            prov = _provider_at(intervals, d)
            if prov not in rows_by:
                rows_by[prov] = _cash_rows(ledger, prov)
            recs = rows_by[prov].get(d) or []
        cash = [float(r["cash_amount"] or 0.0) for r in recs]
        if not recs or any(r.get("payment_date") is None for r in recs) or sum(cash) <= 0:
            missing.append(d)
            continue
        if anomalies is not None:
            for r in recs:
                gap = (r["payment_date"] - d).days
                if gap < 0 or gap > PAYMENT_DELAY_LIMIT_DAYS:
                    anomalies.append({"ex_date": d.isoformat(), "payment_date": r["payment_date"].isoformat(),
                                      "kind": "before_ex" if gap < 0 else f"more_than_{PAYMENT_DELAY_LIMIT_DAYS}_days"})
        total = sum(cash)
        parts: dict[date, float] = {}
        for r, c in zip(recs, cash, strict=True):
            parts[r["payment_date"]] = parts.get(r["payment_date"], 0.0) + c / total
        sched[d] = sorted(((s, p) for p, s in parts.items()), key=lambda x: x[1])
    return sched, missing


def settlement_plan(index: pd.DatetimeIndex, columns: list[tuple[int, dict[date, list[tuple[float, date]]]]]
                    ) -> dict[tuple[int, int], list[tuple[float, int]]]:
    """Engine form of the schedules: (ex bar, column) -> [(share, pay bar)]; pay bar = first bar of the run dated on /
    after the payment date (len(index) = after the end: pending), never before the ex bar."""
    days = _days(index)
    pos_of = {d: i for i, d in enumerate(days)}
    out: dict[tuple[int, int], list[tuple[float, int]]] = {}
    for j, sched in columns:
        for ex, parts in sched.items():
            i = pos_of.get(ex)
            if i is None:
                continue
            plan = []
            for share, pay in parts:
                pb = int(np.searchsorted(days, pay, side="left")) if pay > ex else i
                plan.append((float(share), max(pb, i)))
            out[(i, j)] = plan
    return out


def foreign_cash_events(bars: pd.DataFrame, ledger: pd.DataFrame | None, listing_currency: str | None,
                        backfill: dict | None = None) -> tuple[list[dict], list[dict]]:
    """(add, ambiguous): ledger cash dividends of the bars' provider stated in another currency than the listing's
    (validation flag ``currency_differs_from_listing``) on an ex-date with a bar. ``add`` ONLY when the bar carries no
    dividend and the provider has no listing-currency record on that date (audit M2: a foreign record next to a local
    one may be the SAME distribution stated twice - never summed) - {ex_date, amount on the bars' basis, currency,
    event_key, payment_date}; otherwise ``ambiguous`` (left as stored, reported)."""
    if bars is None or bars.empty or ledger is None or ledger.empty:
        return [], []
    days = _days(bars.index)
    pos = {d: i for i, d in enumerate(days)}
    div = bars["dividends"].fillna(0.0).to_numpy(dtype="float64")
    split = bars["split_ratio"].fillna(1.0).replace(0.0, 1.0).to_numpy(dtype="float64")
    after = np.append(np.cumprod(split[::-1])[::-1][1:], 1.0)          # splits strictly after each bar
    rows = ca._rows(ca.current(ledger))
    intervals = ca.event_source_intervals(bars, backfill)
    add, ambiguous = [], []
    for r in rows:
        if (r["action_type"] != "cash_dividend" or r["status"] == "cancelled" or r.get("unsupported_reason")
                or not ca._foreign(r) or ca._possible_duplicate(r) or r.get("cash_amount") is None):
            continue
        d = r["ex_date"]
        if d not in pos or r["provider"] != _provider_at(intervals, d):
            continue
        i = pos[d]
        later = ca.later_split_product(rows, days[-1], r["provider"])
        home = _cash_rows(ledger, r["provider"]).get(d, [])
        on_basis = float(r["cash_amount"]) / (after[i] * later)
        rec = {"ex_date": d, "amount": on_basis, "currency": r["cash_currency"], "event_key": r["event_key"],
               "payment_date": r.get("payment_date")}
        if div[i] == 0.0 and not home:
            add.append(rec)
        else:
            ambiguous.append({**rec, "bar_dividend": float(div[i]), "listing_currency_records": len(home)})
    return add, ambiguous


def stock_dividend_factors(bars: pd.DataFrame, ledger: pd.DataFrame | None, provider: str | None,
                           backfill: dict | None = None) -> tuple[dict[date, float], list[dict]]:
    """(factors, skipped): ex-date -> quantity factor of the stock dividends to apply (rule table of the module notes),
    and the records NOT applied with the reason. The provider of each date is the one whose bars cover it (the
    backfill source before the boundary, ``event_source_intervals``). Every applied factor passes
    ``check_not_in_bars``."""
    if bars is None or bars.empty or ledger is None or ledger.empty:
        return {}, []
    rows = [r for r in ca._rows(ca.current(ledger)) if r["action_type"] in QUANTITY_EVENT_TYPES
            and r["status"] != "cancelled" and not ca._possible_duplicate(r)]
    if not rows:
        return {}, []
    days = _days(bars.index)
    pos = {d: i for i, d in enumerate(days)}
    split = bars["split_ratio"].fillna(1.0).replace(0.0, 1.0).to_numpy(dtype="float64")
    close = bars["close"].to_numpy(dtype="float64")
    opn = bars["open"].to_numpy(dtype="float64") if "open" in bars else close
    factors: dict[date, float] = {}
    skipped: list[dict] = []
    intervals = ca.event_source_intervals(bars, backfill)
    for r in rows:
        d, why = r["ex_date"], None
        base = {"ex_date": d, "provider": r["provider"], "event_key": r["event_key"]}
        at = _provider_at(intervals, d) if d in pos else provider
        if at is not None and at != provider and r["provider"] == provider:
            why = f"the bars on {d} are {at}'s (history backfill), not {provider}'s"
        elif r["provider"] != provider or provider not in QUANTITY_EVENT_PROVIDERS:
            why = (f"the {provider} prices carry stock dividends / bonus shares (I1)" if r["provider"] == provider
                   else f"record of {r['provider']}, the bars are {provider}'s")
        elif not (r.get("ratio_new") and r.get("ratio_old")):
            why = "factor (ratio_new / ratio_old) not in the ledger: DATA NOT AVAILABLE"
        elif d not in pos or pos[d] == 0:
            why = "no bar on the ex-date (or no previous close)"
        else:
            i = pos[d]
            f = float(r["ratio_new"]) / float(r["ratio_old"])
            ref = opn[i] if np.isfinite(opn[i]) and opn[i] > 0 else close[i]
            if split[i] != 1.0:
                why = f"the ex bar already carries a split step {split[i]:g} (I1: never applied twice)"
            elif not (f > 0 and math.isfinite(f)) or f == 1.0:
                why = f"factor {f} not usable"
            elif not (close[i - 1] > 0 and ref > 0):
                why = "no price to verify the factor"
            else:
                implied = math.log(close[i - 1] / ref)
                tol = max(PRICE_EVIDENCE_TOL * abs(math.log(f)), PRICE_EVIDENCE_FLOOR)
                if abs(implied - math.log(f)) > tol:
                    why = (f"price not consistent with the factor {f:g}: previous close / ex open = "
                           f"{math.exp(implied):.4f} (the prices may already carry it, or the record is wrong)")
                else:
                    factors[d] = factors.get(d, 1.0) * f
        if why:
            skipped.append({**base, "reason": why})
    check_not_in_bars(provider, bars, factors)
    return factors, skipped


def check_not_in_bars(provider: str | None, bars: pd.DataFrame, factors: dict[date, float]) -> None:
    """I1 guard of every quantity event the run applies: the bars' provider is one whose prices do NOT carry stock
    events, and the ex bar has no split step. Raises (a second application would double the event)."""
    if not factors:
        return
    if provider not in QUANTITY_EVENT_PROVIDERS:
        raise ValueError(f"I1: a quantity event would be applied over {provider} bars, whose prices already carry "
                         "stock dividends / bonus shares (double application)")
    days = _days(bars.index)
    split = dict(zip(days, bars["split_ratio"].fillna(1.0).replace(0.0, 1.0).to_numpy(dtype="float64"), strict=True))
    bad = [d for d in factors if split.get(d, 1.0) != 1.0]
    if bad:
        raise ValueError(f"I1: quantity event on {bad[0]} over a bar that already carries a split step "
                         f"{split[bad[0]]:g} (double application)")


def merger_terminal(ledger: pd.DataFrame | None, last_day: date) -> tuple[dict | None, str | None]:
    """(terms, why_not): the cash merger that ends a delisted listing whose last bar is ``last_day`` - an acquiree-side
    record (cash or stock-and-cash) with cash per share, effective in [last_day, last_day + MERGER_GAP_DAYS]. Two or
    more such records = ambiguous (None and the reason)."""
    if ledger is None or ledger.empty:
        return None, None
    hits = []
    for r in ca._rows(ca.current(ledger)):
        if r["action_type"] != "merger" or r["status"] != "implemented" or r.get("subtype") != "acquiree":
            continue
        kind = (r.get("payload") or {}).get("kind")
        if kind not in CASH_MERGER_KINDS or r.get("cash_amount") is None:
            continue
        when = r.get("effective_date") or r["ex_date"]
        if last_day <= when <= last_day + timedelta(days=MERGER_GAP_DAYS):
            hits.append(r)
    if not hits:
        return None, None
    if len(hits) > 1:
        return None, f"{len(hits)} acquiree cash-merger records near the last bar: ambiguous, not used"
    r = hits[0]
    p = r.get("payload") or {}
    stock = p.get("kind") == "stock_and_cash_mergers"
    ratio = (float(r["ratio_new"]) / float(r["ratio_old"])) if stock and r.get("ratio_new") and r.get("ratio_old") \
        else None
    return {"kind": p.get("kind"), "cash": float(r["cash_amount"]), "currency": r.get("cash_currency"),
            "ratio": ratio, "acquirer_symbol": (p.get("acquirer_symbol") or None) if stock else None,
            "effective": (r.get("effective_date") or r["ex_date"]).isoformat(), "event_key": r["event_key"],
            "payment_date": r.get("payment_date")}, None


def _revision(row: dict) -> int | None:
    d = row.get("detail")
    if isinstance(d, str):
        try:
            d = json.loads(d)
        except ValueError:
            return None
    v = d.get("rule_revision") if isinstance(d, dict) else None
    return int(v) if v is not None else None


def visible_dividends(bars: pd.DataFrame, knowledge: pd.DataFrame | None, provider: str | None, *,
                      accept: tuple[str, ...], rule_version: str | None,
                      rule_revision: int | None = None) -> tuple[pd.Series, dict]:
    """The bars' dividend column with each amount moved to the first bar dated on / after the latest ``usable_from``
    of its knowledge rows (current rows of the bars' provider - Sina's for Tencent bars - with that ex-date and the
    run's rule version and, when given, its exact ``detail.rule_revision``; a row of a basis not in ``accept`` counts from
    its ex bar, as ``event_knowledge.visible`` does)
    when that is AFTER its ex bar; a dividend without a usable row counts from its ex bar (the pre-v7 rule).
    Returns (series, stats) - stats: rows used per basis, moved amounts, text-tier events accepted / refused."""
    div = bars["dividends"].fillna(0.0) if bars is not None and "dividends" in bars else pd.Series(dtype="float64")
    stats = {"events": 0, "with_knowledge": 0, "by_basis": {}, "moved": [], "text_tier_accepted": 0,
             "text_tier_refused": 0, "other_rule_version": 0}
    if bars is None or bars.empty or not (div != 0).any():
        return div, stats
    days = _days(bars.index)
    cur = None
    if knowledge is not None and len(knowledge):
        cur = knowledge[knowledge["superseded_at"].isna()]
        src = "sina" if provider == "tencent" else provider
        cur = cur[cur["provider"] == src]
    by_ex: dict[str, pd.DataFrame] = {}
    if cur is not None and len(cur):
        for ex, g in cur.groupby("ex_date"):
            by_ex[str(ex)[:10]] = g
    vals = div.to_numpy(dtype="float64").copy()
    out = np.zeros_like(vals)
    for i, (d, v) in enumerate(zip(days, vals, strict=True)):
        if v == 0.0:
            continue
        stats["events"] += 1
        g = by_ex.get(d.isoformat())
        target = i
        if g is not None and len(g):
            stats["with_knowledge"] += 1
            latest = d
            for row in g.to_dict("records"):
                basis = row["knowledge_basis"]
                if (rule_version is not None and row.get("rule_version") != rule_version) or (
                        rule_revision is not None and _revision(row) != rule_revision):
                    stats["other_rule_version"] += 1
                    continue                                      # another rule / revision: the ex bar (fallback)
                stats["by_basis"][basis] = stats["by_basis"].get(basis, 0) + 1
                if basis == TEXT_TIER:
                    stats["text_tier_accepted" if basis in accept else "text_tier_refused"] += 1
                if basis not in accept:
                    continue                                      # refused basis: the ex bar (never earlier)
                uf = date.fromisoformat(str(row["usable_from"])[:10]) if row.get("usable_from") else d
                latest = max(latest, uf)
            if latest > d:
                target = int(np.searchsorted(days, latest, side="left"))
                stats["moved"].append({"ex_date": d.isoformat(), "usable_from": latest.isoformat()})
        if target < len(out):
            out[target] += v
    return pd.Series(out, index=div.index, name="dividends"), stats
