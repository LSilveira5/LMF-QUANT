"""Data tier of a result: ``standard`` or ``exploratory`` (policy of 2026-10-09).

Yahoo Finance is the main price source for instruments outside the licensed base (B3 COTAHIST, Binance public
data, ...). Its terms stay restrictive; the LMF accepted the risk for internal, academic, non-commercial use
(``data/licensing.py``, status ``accepted_risk_internal``). Every result whose PRICE BARS come from such a provider
is tagged EXPLORATORY with the reasons below - nothing is blocked, the tier says how far the numbers can be trusted.
Bars counted: every asset's primary source and complements of missing sessions, every ASSET benchmark (main and
extra) and every ASSET used as a risk factor (``risk.factors``); rate/index SERIES (risk-free, series benchmarks,
series factors) are not price bars and are not counted. The ``license`` / ``yahoo_*`` warnings are built from the
SAME records (``exploratory_sources``), so tier and warnings always agree.

Where the tier exists (contract version 1, below):

* backtest: ``data_snapshot["data_tier"]`` (recorded by the run), ``BacktestDetail.data_tier`` and
  ``BacktestSummary.data_tier_level`` in the API (derived at read time for older snapshots, ``derived: true``),
  ``data_tier.json`` in the CSV/zip export and the ``data_tier`` sheet + summary rows of the XLSX export;
* walk-forward: ``result["data_tier"]`` (``merge_data_tiers`` of the out-of-sample and static runs);
* sensitivity: ``result["data_tier"]`` (merge of every valid cell); the data-source warnings of the cells
  (``DATA_WARNING_CODES``; cells run with ``persist=False``) are merged, deduplicated, into ``result["warnings"]``;
* Monte Carlo: ``result["data_tier"]``, the tier of the resampled backtest;
* ``GET /research`` summaries: ``data_tier_level`` (None for studies stored before the field);
* factor study: ``result["data_tier"]`` (the candidates' bars; a non-static eligibility universe adds the
  dynamic-universe reason);
* paper trading: an additive ``data_tier`` event appended by ``advance`` when the tier changes; the account endpoints
  expose the latest one as ``data_tier`` (derived from the account's current listings, ``derived: true``, for an
  account not advanced since).

Contract (version 1)::

    {"version": 1,
     "tier": "exploratory" | "standard",
     "providers": [...],                 # every provider of price bars used (assets, complements, asset references)
     "exploratory_providers": [...],     # the subset whose licence status makes the result exploratory
     "exploratory_symbols": [...],       # assets with exploratory bars; references as "benchmark:CODE"/"factor:CODE"
     "reasons": [{"code": ..., "provider": ..., "message": ...}],   # empty when standard
     "crosschecked": {symbol: [secondary providers compared]},      # exploratory assets with a stored cross-check
     "unreviewed_providers": [{"provider": ..., "status": ...}],    # additive: providers whose terms were NOT
                                                                    # reviewed (not_reviewed / per_series / absent from
                                                                    # the licence table): "standard" != "licensed"
     "policy": {"decision": "2026-10-09", "license_status": {...}},
     "derived": false}                   # true: computed when READ from an older snapshot (not recorded by the run)

Stable reason codes: ``license_accepted_risk`` (or ``license_not_licensed``), ``survivorship_unverified``,
``identity_not_point_in_time``, ``provider_adjustment_retroactive``, ``dynamic_universe_exploratory_source``,
``provider_unknown`` (an asset reference whose provider was not recorded and could not be resolved - conservatively
exploratory, ``provider: null``).
China portals (decision 2026-10-11): ``tencent`` bars carry ``sina`` corporate actions (``EVENT_SOURCES``: both are
exploratory providers of the result); ``survivorship_sse_official_list`` only for XSHG listings of a run whose universe
is the complete official membership set ``SSE_OFFICIAL`` (``sse_reference``), ``survivorship_unverified`` otherwise.

FX legs (decision 2026-10-15): a conversion leg whose series comes from an EXPLORATORY provider (``coinbase_public``:
the USDT/USD and USDC/USD routes of ``data.fx``) makes the run exploratory too - it enters every converted price. Its
label is ``fx:BASE/QUOTE``; only exploratory leg providers are counted (PTAX/FRED/Binance legs leave the tier and its
``providers`` list exactly as before). ``fx_conversions`` = ``data_snapshot["currency"]["conversions"]``. A run may pass
it to ``data_tier`` / ``exploratory_warnings``; a tier recorded without it is completed when READ
(``data_tier_of_backtest``, ``fx_legs_added_at_read: true``) - only runs with such a leg change, i.e. none before
2026-10-15.

The tier never changes a number: it is computed from what the run already recorded (``snapshot_assets``).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from lmf_quant.data.attribute_pit import PIT_WARNING_CODES
from lmf_quant.data.calendars import EUROPE_CALENDARS, EUROPE_UNMAPPED_EXCHANGES
from lmf_quant.data.licensing import EXPLORATORY_STATUSES, POLICY_DATE, PROVIDER_LICENSES

DATA_TIER_VERSION = 1

# statuses whose terms were not reviewed: a "standard" result over them is not a "licensed" result
UNREVIEWED_STATUSES = frozenset({"not_reviewed", "per_series"})
NOT_IN_LICENCE_TABLE = "not_in_licence_table"

# warning codes built by ``exploratory_warnings`` (replaced as a block when the run adds its references)
EXPLORATORY_WARNING_CODES = frozenset({"license", "yahoo_survivorship_unverified", "yahoo_identity_not_pit",
                                       "yahoo_retroactive_adjustment", "universe_dynamic_yahoo", "provider_unknown",
                                       "yahoo_kr_caveats",                       # B3.5.5 Korea
                                       "yahoo_tw_caveats",                       # B3.5.6 Taiwan
                                       "yahoo_in_caveats",                       # B3.5.7 India
                                       "yahoo_eu_caveats",                       # B3.5.2 Europe (2026-10-17)
                                       "tw_return_outside_price_limit",          # B3.5.6 audit rt7 H2
                                       # China portals (decision 2026-10-11)
                                       "cn_portal_survivorship_unverified", "cn_portal_survivorship_official_list",
                                       "cn_portal_identity_not_pit", "cn_portal_own_adjustment",
                                       "universe_dynamic_cn_portal"})
# data-source warnings a study made of runs keeps (sensitivity cells): source, licence, venue and calendar caveats
DATA_WARNING_CODES = EXPLORATORY_WARNING_CODES | PIT_WARNING_CODES | frozenset({    # PIT: B4 F0.3 (rules_v10), never dropped
    "market_rules_not_modelled", "fx_onshore_proxy_for_offshore_rmb", "calendar_library_bound", "complemented",
    "event_knowledge_text_tier",                  # B4 F0.2: opt-in CVM IPE text tier must survive in the study results
    "series_discontinuity",                       # audit rt8 H1(c)
    "close_only_history", "close_only_volume_unknown",   # B3.5.2 / audit rt9 M3, M4 (rules_v6, European calendars)
    "calendar_low_confidence",                    # B3.5.7 (D-IN3): a period before 2014-10-03 on the XBOM calendar
    # history backfill (rules_v2, 2026-10-16; rt6 M5: every backfill code survives in studies)
    "source_backfill", "source_backfill_refused", "source_backfill_stale", "source_backfill_unavailable",
    "source_backfill_survivorship", "backfill_volume_unavailable", "source_backfill_boundary_open",
    "source_discrepancy", "raw_prices", "fund_quota", "bar_instants_fallback", "calendar_unavailable",
    # China portals (H2, audit 2026-10-11)
    "cn_unadjusted_corporate_actions", "cn_adjustment_from_reference_factor", "cn_factor_check_failed",
    "cn_factor_check_inconclusive", "cn_weekend_bars_dropped", "cn_return_outside_price_limit",
    "cn_factor_check_minor",
    # data-quality policy 2026-10-12: grave data errors used as served (override / reproduction / replay)
    "data_quality_grave",
    # B3.6.3 corporate-actions ledger (warnings only; data/corporate_actions.py RUN_WARNING_CODES)
    "unsupported_corporate_action", "corporate_action_reconciliation", "corporate_action_on_complemented_session",
    "possible_duplicate_corporate_action", "duplicate_corporate_action_in_bars", "br_unadjusted_event_in_window",
    "event_currency_converted",
    # B3.6.6 phase 1 (warnings only; data/br_event_reconciliation.py)
    "br_event_unconfirmed", "br_marker_without_yahoo_event",
    # rules_v8 (engine 0.15.0): the reconciled Brazilian event values applied to raw COTAHIST bars (backtest/br_events.py)
    "br_event_values_applied", "br_event_not_confirmed", "br_dividend_or_jcp_assumed_jcp", "br_event_not_applied",
    "br_event_values_daily_only",
    # B4.2b (SY2): a declared history splice is said on every run, cells of a study included. (``synthetic_benchmark`` is
    # NOT kept by cells, like ``synthetic_fixed_income``: an older study with a synthetic benchmark replays identically.)
    "history_splice"})

# Caveats specific to each exploratory provider: (reason code, message). Verified for Yahoo in
# ``data/providers/yahoo.py`` (``auto_adjust=False``: ``Close`` split-adjusted retroactively, not dividend-adjusted).
PROVIDER_CAVEATS: dict[str, list[tuple[str, str]]] = {
    "yahoo": [
        ("survivorship_unverified",
         "Yahoo Finance generally does not serve delisted instruments: the candidate set cannot be checked for "
         "survivorship (delistings during the period are invisible)."),
        ("identity_not_point_in_time",
         "Yahoo identifies an instrument only by its CURRENT ticker (no historical ISIN / MIC): a ticker re-used by "
         "another instrument, or renamed, can splice two instruments into one series, or return only the code's "
         "CURRENT holder with the earlier holders absent (e.g. reused Hong Kong codes: 0013.HK starts 2021-06-30)."),
        ("provider_adjustment_retroactive",
         "Yahoo's Close is split-adjusted retroactively as of the download date (not dividend-adjusted). The "
         "platform computes its own total-return factor from that close + dividends (not Yahoo's Adj Close), but the "
         "split basis is Yahoo's: a split after the bars were stored rescales them on the next download, so only a "
         "dataset snapshot reproduces a run bit for bit."),
    ],
    # China (decision 2026-10-11). Survivorship is venue-dependent (``CN_SURVIVORSHIP``); these are the others.
    "tencent": [
        ("identity_not_point_in_time",
         "Tencent and Sina key a mainland instrument by its CURRENT 6-digit code within one exchange: no ISIN, no "
         "dated name or code history (ST / *ST status is not point-in-time); a reused code would splice two "
         "instruments."),
        ("provider_adjustment_retroactive",
         "Prices are RAW Tencent bars adjusted BY THE PLATFORM from Sina corporate-action events (bonus and "
         "capitalisation shares as splits, pre-tax cash dividends, rights issues by the validated ex-right formula; "
         "each download re-checked against Sina's own factor). The split basis is as of the download (a later bonus "
         "rescales history on the next download: only a dataset snapshot reproduces a run bit for bit). Events Sina's "
         "dividend table does not list (e.g. the 2006-07 share-structure reform) and unsupported ones (rights on the "
         "same day as a dividend; B-share cash amounts) are NOT adjusted - listed in the ingestion lineage."),
    ],
}

# B3.5.5 Korea: Yahoo-specific caveats for KRX listings (yfinance probes 2026-10-14/15, gate section 2.3)
KR_VENUES = frozenset({"XKRX", "XKOS", "XKON"})
YAHOO_KR_CAVEAT = (
    "Korean prices from Yahoo (exploratory): no delisted names (e.g. 091990.KQ, merged 2023, is empty), so KRX "
    "survivorship is invisible; history from 2000-01-04 at most (preferred shares from 2005-09-29); zero-volume filler "
    "bars on XKRX holidays (2000-2015) are withheld by the platform and reported as a quality alert; a KOSDAQ -> KOSPI "
    "transfer appears as one series under the CURRENT suffix (068270.KS from 2005, KOSDAQ until 2018); wrong-suffix "
    "phantom listings are refused at registration; whether volume after 2025-03-04 includes Nextrade (NXT) is NOT "
    "VERIFIED, so volume filters across that date may change meaning.")

# B3.5.6 Taiwan: Yahoo-specific caveats for TWSE / TPEx listings (yfinance probes 2026-10-16, gate section 2.4)
TW_VENUES = frozenset({"XTAI", "ROCO"})
YAHOO_TW_CAVEAT = (
    "Taiwanese prices from Yahoo (exploratory): no delisted names (2475.TW, delisted 2019, is empty; 2867.TW returns one "
    "stale bar), so TWSE / TPEx survivorship is invisible; history from 2000-01-04 at most (many names later, 8299.TWO "
    "from 2007-12-31); Close is split-adjusted retroactively WITHOUT a split event in the data (0050 1:4 in 2025: Yahoo "
    "45.33 vs official raw 181.30 on 2025-06-04): a later split rescales the history on the next download but raises no "
    "split event, so the split-driven refresh does not fire: stored and new bars would mix two bases, which is why "
    "the platform re-checks the last 5 stored closes on every incremental download and re-downloads the whole history "
    "on a ratio beyond 0.5% (a split between two downloads is caught at the next one; a run on a stale local copy "
    "before that is not), and the official raw archive (twse_openapi, forward only) cannot be "
    "compared without a base conversion; zero-volume filler bars on library NON-sessions (holidays, typhoon days) "
    "and flat zero-volume SUSPENSION bars on real sessions (0050.TW 2025-06-11..17, 3711.TW 2018-04-20..27) are "
    "withheld by the platform and reported as quality alerts (never filled; returns across a suspension are measured "
    "between the bars on either side); a series that splices an earlier history under the current code is cut at "
    "the OFFICIAL listing date (3711.TW: ASE 2311 before 2018-04-30; the merger ratio is not applied); Yahoo's "
    "VOLUME is lower than the official TWSE TradeVolume (2026-10-15, 14 names: prices identical, Yahoo volume 78%-99.6% "
    "of the official one, cause NOT VERIFIED), so volume-based filters and liquidity limits are understated against "
    "the exchange; sessions can "
    "lack a bar (typhoon closures the calendar library "
    "misses, e.g. 2024-10-31 and 2026-07-10, or Yahoo gaps such as 2025-08-01); a swapped suffix (.TW / .TWO) is an "
    "empty series, never a fallback.")

# B3.5.7 India: Yahoo-specific caveats for NSE / BSE listings (yfinance probes 2026-10-16, gate section 2.3)
IN_VENUES = frozenset({"XNSE", "XBOM"})
YAHOO_IN_CAVEAT = (
    "Indian prices from Yahoo (exploratory; no official NSE / BSE source is authorized: NSE automation is blocked by its "
    "terms and Akamai, BSE terms NOT VERIFIED): no delisted or merged names (HDFC.NS, MINDTREE.NS, DHFL.NS are empty; a "
    "renamed ticker such as ZOMATO.NS is empty, its history follows the new one, ETERNAL.NS from 2021-07-23), so NSE / BSE "
    "survivorship is invisible; BSE (.BO) history is a one-bar STUB for most equities (RELIANCE.BO, HDFCBANK.BO, INFY.BO, "
    "LT.BO) and such a registration is refused - the NSE and BSE listings of one company are separate listings, never "
    "linked without an official ISIN (none is available) and never a fallback for each other; ghost listings (JETAIRWAYS.NS: "
    "flat close and zero volume for 250 sessions) have their suspension fillers withheld by the platform; bonus issues appear "
    "as SPLITS (RELIANCE.NS 2017-09-07 and 2024-10-28, factor 2.0 = 1:1 bonus) and Close is adjusted retroactively; Yahoo "
    "carries filler bars on closed days (2026-01-15), withheld by the platform on the XBOM calendar; Muhurat (Diwali) and "
    "special Saturday / Sunday sessions are real sessions of the platform calendar only under rules_v5 (overlay table "
    "evidenced_v2; under rules_v4 and older they are non-sessions and their bars are withheld) but Yahoo has a bar for some "
    "and not for others (a missing bar on one is a provider gap, not a closure); the series can splice ANOTHER instrument's "
    "history under the code (ULTRACEMCO: the demerger parent up to 2004-08-23; TCS: bars before the 2004 IPO; HCLTECH.BO "
    "before the 2000 debut) - listing dates with evidence cut it, others raise series_discontinuity; a .BO series can be a "
    "verbatim copy of the .NS one (AXISBANK.BO 1998-2002: the copied days are withheld on the BSE listing); the first bar "
    "can be an anchor on a holiday (1996-01-01); instrument types are not reliable (NIFTYBEES.NS is typed EQUITY; "
    "EMBASSY.NS, a REIT, is typed MUTUALFUND and stored as asset class other).")

# B3.5.2 Europe: Yahoo-specific caveats for the sixteen European venues (yfinance probes 2026-10-17, gate section 15)
EU_VENUES = EUROPE_CALENDARS                         # the ONE European table (calendars.EUROPE_YAHOO; audit rt9 L12)
# venues the caveat covers: the sixteen + the Yahoo exchange names of European index families / locations that are NOT venues
# (^FTSE FGI, ^STOXX50E ZRH): a listing stored under them is a European Yahoo listing too (audit rt9 L7)
EU_CAVEAT_VENUES = EU_VENUES | EUROPE_UNMAPPED_EXCHANGES
_EU_CAVEAT_BASE = (
    "European prices from Yahoo (exploratory; no licensed source passed the B3.5.2 gate, it stays BLOCKED; the LMF chose Yahoo "
    "explicitly on 2026-10-17): no delisted names (survivorship is invisible; CRH.IR answers 404, ROG.SW answers 404 after a ticker "
    "change) and no ISIN - the "
    "listings of one company on several venues (SHEL.L / SHELL.AS, ULVR.L / UNA.AS, SAP.DE / SAP.F) are separate listings, never "
    "linked; London lines are quoted in PENCE (GBp): the platform scales prices and dividends by 0.01 to GBP when bars are "
    "loaded (volume is never scaled) and records it, but Yahoo's currency label is NOT verified (some London lines are "
    "labelled GBP or USD; every download is compared with the registered unit and a mismatch stops the ingestion); Close is "
    "split-adjusted retroactively as of the download and not dividend-adjusted (only a dataset "
    "snapshot reproduces a run bit for bit); Yahoo's own adjusted close can disagree strongly with the platform's total-return "
    "series for London lines (SHEL.L 2015-2026: +76% against +219%; Yahoo may apply the dividend, quoted in pence, as if it were "
    "pounds, i.e. divided by 100 - NOT VERIFIED); corporate actions can be incomplete (rights issues, spin-offs, "
    "special dividends; implausible dividends such as UCG.MI 2000-2001 and ABI.BR 2008-11-25 are stopped by the grave-data "
    "gate; NOT VERIFIED against an official action file); histories before about 2001 of several lines are CLOSE-ONLY (open = "
    "high = low = close, volume 0 meaning NOT AVAILABLE, the close moving); {handling} "
    "the library calendars disagree with Yahoo on some days (candidates in CALENDAR_DEFECT_WATCH, nothing patched) and are "
    "low-confidence before 2006-01-01 for XSWX, XAMS, XMIL, XMAD, XCSE, XLIS and XPAR; the exchange segment (Euronext Growth, "
    "AIM, First North) is not visible; a series can carry another series under the code (ULVR.L up to 1997-08-26 "
    "alternates between two price levels: the grave-data gate spliced_series stops a new run across it, series_discontinuity "
    "warns).")
_EU_HANDLING_V6 = (
    "under rules_v6 (overlay table evidenced_v3) the close-only stretches get open / high / low = NaN and an unknown volume "
    "(a next_open run across them is stopped, high / low strategies see NaN, ADV / Amihud are NaN), their unchanged closes are kept, "
    "zero-volume filler bars on library non-sessions (Christmas, New Year, Easter) are withheld (bars WITH volume on non-sessions "
    "inside the calendar's low-confidence span are kept and reported) and flat zero-volume bars repeating the previous close "
    "outside a close-only stretch are withheld, all reported as quality alerts, never filled;")
_EU_HANDLING_OLD = (
    "under {rules} NOTHING of this is handled (rules_v6 does it for new runs): filler bars on library non-sessions and "
    "repeated-price flat bars stay in the series, and close-only stretches keep copies of the close as open / high / low with a "
    "volume of 0 (read as 'nothing traded'); the numbers of such a run are those of the engine that recorded it;")
YAHOO_EU_CAVEAT = _EU_CAVEAT_BASE.format(handling=_EU_HANDLING_V6)         # the caveat of a rules_v6 run


def eu_caveat(execution_rules: str | None = None) -> str:
    """The European Yahoo caveat for a run under ``execution_rules`` (audit rt9 L12: the text says what THAT rule does; None =
    the current rules_v6)."""
    if execution_rules in (None, "rules_v6"):
        return YAHOO_EU_CAVEAT
    return _EU_CAVEAT_BASE.format(handling=_EU_HANDLING_OLD.format(rules=execution_rules))


# Licence clause quoted in the tier reason and the ``license`` warning of a provider (the text of the policy decision)
LICENCE_CLAUSES: dict[str, str] = {
    "coinbase_public": "Coinbase Developer Platform Terms (2026-06-23): 'strictly prohibited from recording data or "
                       "content accessed via the CDP Tools through the use of any automated programs, software, or any "
                       "other method of screen scraping'; no storage other than for the allowed purposes, no sharing "
                       "without Coinbase's prior written authorization.",
}

# Providers whose data enters the bars of another provider (the corporate actions applied to tencent bars come from
# sina): counted as exploratory providers of the result together with the bar provider.
EVENT_SOURCES: dict[str, tuple[str, ...]] = {"tencent": ("sina",)}
_EVENT_PROVIDERS = frozenset(e for v in EVENT_SOURCES.values() for e in v)

# Survivorship of tencent-priced listings (H1, audit 2026-10-11): it is VERIFIED only when the run's universe is the
# COMPLETE official membership set ``SSE_OFFICIAL`` (built by ``services.universes.register_sse_listings`` from both
# official SSE lists; a code subset is written to another set) and the listing is on XSHG. Everything else - a
# hand-picked XSHG list, a dynamic universe over registered listings, XSHE (no official SZSE list) - is unverified.
SSE_OFFICIAL_SET = "SSE_OFFICIAL"
CN_SURVIVORSHIP: dict[str, tuple[str, str]] = {
    "official": ("survivorship_sse_official_list",
                 "XSHG listings selected through the complete official membership set SSE_OFFICIAL (the SSE's own "
                 "listed and delisted company lists, sse_reference, with listing and delisting dates): survivorship is "
                 "VERIFIED for the candidate set. A price history may still end before the official delisting date "
                 "(suspension)."),
    "": ("survivorship_unverified",
         "Tencent-priced listings outside the complete official set SSE_OFFICIAL (a hand-picked or registered XSHG "
         "list, or XSHE - no official SZSE list could be read): survivorship is NOT verified, although Tencent serves "
         "some delisted names."),
}


def membership_set_of(universe) -> str | None:
    """The membership set of a universe config (object or dict) when its type is ``membership``, else None."""
    if universe is None:
        return None
    get = universe.get if isinstance(universe, dict) else (lambda k: getattr(universe, k, None))
    return get("membership_set") if get("type") == "membership" else None


def _cn_official(venue: str | None, membership_set: str | None) -> bool:
    return (venue or "").upper() == "XSHG" and (membership_set or "").upper() == SSE_OFFICIAL_SET


def _cn_survivorship(venue: str | None, membership_set: str | None = None) -> tuple[str, str]:
    return CN_SURVIVORSHIP["official" if _cn_official(venue, membership_set) else ""]


def _status(provider: str | None) -> str | None:
    info = PROVIDER_LICENSES.get(provider or "")
    return info["status"] if info else None


def is_exploratory_provider(provider: str | None) -> bool:
    return _status(provider) in EXPLORATORY_STATUSES


def bar_providers(asset_record: dict) -> list[str]:
    """Providers whose bars an asset of the run used: its primary source, any complement of missing sessions and any
    history backfill actually spliced (rules_v2) - and (rules_v8) the provider whose reconciled event VALUES (dividends,
    splits) were applied to its raw bars (``event_values``: Yahoo values on raw COTAHIST bars enter every number, like the
    Sina events of Tencent bars)."""
    out = ([asset_record.get("provider")] + [c.get("provider") for c in asset_record.get("complemented") or []]
           + [b.get("provider") for b in asset_record.get("backfill") or [] if b.get("spliced")]
           + [(asset_record.get("event_values") or {}).get("provider")]
           # B4.2b: the proxy of a declared history splice whose bars the run used
           + [(asset_record.get("history_splice") or {}).get("proxy_provider")
              if (asset_record.get("history_splice") or {}).get("proxy_bars_used") else None])
    return sorted({p for p in out if p})


def exploratory_symbols(snapshot_assets: list[dict]) -> dict[str, list[str]]:
    """symbol -> exploratory providers of its bars (only symbols that have one)."""
    out = {}
    for rec in snapshot_assets:
        ex = [p for p in bar_providers(rec) if is_exploratory_provider(p)]
        if ex:
            out[rec["symbol"]] = ex
    return out


def reference_records(benchmarks: list | None = None, factors: list | None = None) -> list[dict]:
    """The ASSET references of a run as ``{"label", "provider"}``: benchmark / extra-benchmark records
    (``data_snapshot["benchmark"]`` / ``["extra_benchmarks"]``) labelled ``benchmark:CODE`` and risk-factor records
    (``data_snapshot["risk_factors"]``) labelled ``factor:CODE``. Series references are not price bars (skipped);
    ``provider`` None = not recorded (``provider_unknown``)."""
    out = []
    for role, recs in (("benchmark", benchmarks), ("factor", factors)):
        for r in recs or []:
            if isinstance(r, dict) and r.get("type") == "asset":
                out.append({"label": f"{role}:{r.get('symbol')}", "provider": r.get("provider"), "venue": r.get("venue")})
                for b in r.get("backfill") or []:          # rules_v2: the history backfill of the reference
                    if isinstance(b, dict) and b.get("spliced"):
                        out.append({"label": f"{role}:{r.get('symbol')}", "provider": b.get("provider")})
    return out


def fx_references(fx_conversions: dict | None) -> list[dict]:
    """FX legs of a run's conversions (``data_snapshot["currency"]["conversions"]``: symbol -> FX lineage) whose
    provider is EXPLORATORY, as reference records ``{"label": "fx:BASE/QUOTE", "provider": ...}`` (deduplicated)."""
    out, seen = [], set()
    for lin in (fx_conversions or {}).values():
        if not isinstance(lin, dict):
            continue
        for leg in lin.get("legs") or []:
            p = (leg or {}).get("provider")
            key = (lin.get("pair"), p)
            if p and is_exploratory_provider(p) and key not in seen:
                seen.add(key)
                out.append({"label": f"fx:{lin.get('pair')}", "provider": p})
    return out


def exploratory_sources(snapshot_assets: list[dict], references: list[dict] | None = None
                        ) -> tuple[set[str], dict[str, list[str]], list[str]]:
    """ONE source of truth for the tier and the warnings: (providers of every bar used, exploratory provider ->
    labels using its bars (asset symbols, ``benchmark:CODE``, ``factor:CODE``), labels whose provider is unknown)."""
    providers: set[str] = set()
    by_provider: dict[str, list[str]] = {}
    unknown: list[str] = []
    for rec in snapshot_assets:
        ps = bar_providers(rec)
        ps = sorted(set(ps) | {e for p in ps for e in EVENT_SOURCES.get(p, ())})
        providers.update(ps)
        for p in ps:
            if is_exploratory_provider(p):
                by_provider.setdefault(p, []).append(rec["symbol"])
    for ref in references or []:
        p = ref.get("provider")
        if not p:
            unknown.append(ref["label"])
            continue
        for q in (p, *EVENT_SOURCES.get(p, ())):
            providers.add(q)
            if is_exploratory_provider(q):
                by_provider.setdefault(q, []).append(ref["label"])
    return providers, {p: sorted(set(v)) for p, v in by_provider.items()}, sorted(set(unknown))


def _decision_date(provider: str) -> str:
    return (PROVIDER_LICENSES.get(provider) or {}).get("decided", POLICY_DATE)


def _license_reason(provider: str) -> dict:
    status = _status(provider)
    if status == "accepted_risk_internal":
        clause = f" {LICENCE_CLAUSES[provider]}" if provider in LICENCE_CLAUSES else ""
        return {"code": "license_accepted_risk", "provider": provider,
                "message": f"{provider}: terms remain restrictive; the LMF accepted the risk for internal, academic, "
                           f"non-commercial use (decision {_decision_date(provider)}). Exploratory data: raw data is "
                           f"not redistributed, only derived results.{clause}"}
    return {"code": "license_not_licensed", "provider": provider,
            "message": f"{provider}: the terms do not allow this use (status {status})."}


def _unknown_message(labels: list[str]) -> str:
    return (f"{', '.join(labels)}: the provider of these bars was not recorded and could not be resolved - treated "
            "as EXPLORATORY (conservative: a licensed result is never assumed).")


def unreviewed_providers(providers) -> list[dict]:
    """Providers whose terms were not reviewed (``UNREVIEWED_STATUSES``) or are absent from the licence table."""
    out = []
    for p in sorted(providers):
        st = _status(p)
        if st is None or st in UNREVIEWED_STATUSES:
            out.append({"provider": p, "status": st or NOT_IN_LICENCE_TABLE})
    return out


def data_tier(snapshot_assets: list[dict], benchmarks: list[dict] | None = None, dynamic_universe: bool = False,
              derived: bool = False, factors: list[dict] | None = None, membership_set: str | None = None,
              fx_conversions: dict | None = None, labels: bool = False) -> dict:
    """The tier of one run from its recorded assets (``data_snapshot["assets"]``), asset benchmarks (benchmark /
    extra-benchmark records of type ``asset`` carrying ``provider``) and asset risk factors (same record shape).
    ``membership_set``: the universe's membership set (``universe.membership_set``), for CN survivorship.
    ``fx_conversions``: the run's FX lineage (module notes: only exploratory legs are counted)."""
    providers, by_provider, unknown = exploratory_sources(
        snapshot_assets, reference_records(benchmarks, factors) + fx_references(fx_conversions))
    crosschecked = {}
    for rec in snapshot_assets:
        if any(is_exploratory_provider(p) for p in bar_providers(rec)):
            checks = [c.get("provider") for c in rec.get("crosscheck") or [] if c.get("overlap")]
            if checks:
                crosschecked[rec["symbol"]] = sorted(set(checks))
    ex_providers = sorted(by_provider)
    venue_of = {rec["symbol"]: (rec.get("listing") or {}).get("venue") for rec in snapshot_assets}
    reasons = []
    for p in ex_providers:
        reasons.append(_license_reason(p))
        if p == "tencent":                      # survivorship: verified only for XSHG through SSE_OFFICIAL
            seen = set()
            for label in by_provider[p]:
                code, text = _cn_survivorship(venue_of.get(label), membership_set)
                if code not in seen:
                    seen.add(code)
                    reasons.append({"code": code, "provider": p, "message": text})
        reasons.extend({"code": code, "provider": p, "message": text} for code, text in PROVIDER_CAVEATS.get(p, []))
        if dynamic_universe:
            reasons.append({"code": "dynamic_universe_exploratory_source", "provider": p,
                            "message": f"A non-static universe selects among candidates priced by {p}: "
                                       "survivorship and point-in-time identity of the candidate set are unverified."})
    if unknown:
        reasons.append({"code": "provider_unknown", "provider": None, "message": _unknown_message(unknown)})
    ex_symbols = {label for labels in by_provider.values() for label in labels} | set(unknown)
    # B4.2b, additive (absent when empty): synthetic instruments (contractual accruals, not traded securities) among the
    # assets / asset benchmarks, and the assets whose history before a declared cut is a proxy's. The tier is unchanged.
    # Only the tier a backtest RECORDS asks for them (``labels``, audit HIGH-1): every other consumer (a factor study's
    # result, a paper account's tier event, a tier derived from an older snapshot) gets exactly the record of before.
    synthetic = sorted({rec["symbol"] for rec in snapshot_assets if rec.get("synthetic")}
                       | {f"benchmark:{b.get('symbol')}" for b in benchmarks or [] if isinstance(b, dict) and b.get("synthetic")}
                       ) if labels else []
    spliced = sorted(rec["symbol"] for rec in snapshot_assets if rec.get("history_splice")) if labels else []
    return {"version": DATA_TIER_VERSION, "tier": "exploratory" if ex_providers or unknown else "standard",
            "providers": sorted(providers), "exploratory_providers": ex_providers,
            "exploratory_symbols": sorted(ex_symbols), "reasons": reasons, "crosschecked": crosschecked,
            "unreviewed_providers": unreviewed_providers(providers),
            "policy": {"decision": POLICY_DATE,
                       "license_status": {p: _status(p) for p in ex_providers}},
            "derived": derived,
            **({"synthetic_symbols": synthetic} if synthetic else {}),
            **({"spliced_symbols": spliced} if spliced else {})}


ReferenceResolver = Callable[[str], "dict | None"]


def data_tier_of_backtest(config: dict | None, snapshot: dict | None,
                          resolve: ReferenceResolver | None = None) -> dict | None:
    """The recorded tier, or one derived from an older snapshot (``derived: true``); None without a snapshot.

    Older snapshots did not record the ``provider`` of an ASSET benchmark (before 2026-10-09) nor the risk factors
    (before ``data_snapshot["risk_factors"]``). ``resolve(code) -> {"type": "asset" | "series", "provider": ...} |
    None`` fills them in (``reference_resolver``: the run's dataset snapshot, else the database); a reference still
    unknown counts as exploratory (``provider_unknown``) - a false "standard" is the worst outcome. Without
    ``resolve``, factors absent from the snapshot are not classified (a code may be a series)."""
    snapshot = snapshot or {}
    conversions = (snapshot.get("currency") or {}).get("conversions")
    if snapshot.get("data_tier"):
        tier = snapshot["data_tier"]
        if "unreviewed_providers" not in tier:      # recorded before the field existed: additive, from its providers
            tier = {**tier, "unreviewed_providers": unreviewed_providers(tier.get("providers") or [])}
        return _with_fx_legs(tier, conversions)
    if "assets" not in snapshot:
        return None
    universe = (config or {}).get("universe") or None
    benches = []
    for b in [snapshot.get("benchmark")] + list((snapshot.get("extra_benchmarks") or {}).values()):
        if isinstance(b, dict) and b.get("type") == "asset" and not b.get("provider") and resolve is not None:
            ref = resolve(str(b.get("symbol") or "")) or {}
            b = {**b, "provider": ref.get("provider") if ref.get("type") == "asset" else None}
        benches.append(b)
    factors = list((snapshot.get("risk_factors") or {}).values())
    if "risk_factors" not in snapshot and resolve is not None:
        for code in (((config or {}).get("risk") or {}).get("factors") or []):
            ref = resolve(str(code).upper())
            if ref is None:
                factors.append({"type": "asset", "symbol": str(code).upper(), "provider": None})
            elif ref.get("type") == "asset":
                factors.append({"type": "asset", "symbol": str(code).upper(), "provider": ref.get("provider")})
    return data_tier(snapshot["assets"], benches, bool(universe) and universe.get("type", "dynamic") != "static",
                     derived=True, factors=factors,
                     membership_set=(universe or {}).get("membership_set") if (universe or {}).get("type") ==
                     "membership" else None, fx_conversions=conversions)


def _with_fx_legs(tier: dict, fx_conversions: dict | None) -> dict:
    """A RECORDED tier completed with exploratory FX legs it did not count (recorded without ``fx_conversions``);
    unchanged when there is none (every run before 2026-10-15)."""
    refs = [r for r in fx_references(fx_conversions)
            if r["label"] not in set(tier.get("exploratory_symbols") or [])]
    if not refs:
        return tier
    ex = sorted(set(tier.get("exploratory_providers") or []) | {r["provider"] for r in refs})
    have = {(r.get("code"), r.get("provider")) for r in tier.get("reasons") or []}
    reasons = list(tier.get("reasons") or [])
    for p in sorted({r["provider"] for r in refs}):
        if ("license_accepted_risk", p) not in have and ("license_not_licensed", p) not in have:
            reasons.append(_license_reason(p))
    policy = dict(tier.get("policy") or {})
    policy["license_status"] = {**(policy.get("license_status") or {}), **{p: _status(p) for p in ex}}
    return {**tier, "tier": "exploratory", "providers": sorted(set(tier.get("providers") or []) | set(ex)),
            "exploratory_providers": ex,
            "exploratory_symbols": sorted(set(tier.get("exploratory_symbols") or []) | {r["label"] for r in refs}),
            "reasons": reasons, "policy": policy, "fx_legs_added_at_read": True}


def reference_resolver(session, backtest_id=None, period: tuple | None = None) -> ReferenceResolver:
    """``resolve(code)`` for ``data_tier_of_backtest``: (1) the dataset snapshot of an experiment that ran this
    backtest (``series:CODE`` / ``asset:CODE[@...]`` refs: the provider AS RECORDED); (2) else the database today
    (a registered data series, else the listing ``resolve_symbol`` gives for ``period``); None when neither knows it
    or the symbol is ambiguous. Lazy (nothing is read until a code is asked) and memoized."""
    cache: dict[str, dict | None] = {}
    state: dict = {}

    def _refs() -> dict:
        if "refs" not in state:
            refs: dict = {}
            if backtest_id is not None:
                from sqlalchemy import select

                from lmf_quant.database.models import DatasetSnapshot, Experiment

                snap_ids = session.scalars(select(Experiment.dataset_snapshot_id).where(
                    Experiment.backtest_id == backtest_id, Experiment.dataset_snapshot_id.is_not(None))).all()
                for sid in snap_ids:
                    snap = session.get(DatasetSnapshot, sid)
                    for item in ((snap.manifest or {}).get("items") or []) if snap is not None else []:
                        if item.get("type") == "ref":
                            refs.setdefault(item["key"], item.get("value"))
            state["refs"] = refs
        return state["refs"]

    def _from_snapshot(code: str) -> dict | None:
        refs = _refs()
        series = refs.get(f"series:{code}")
        if isinstance(series, dict):
            return {"type": "series", "provider": series.get("provider_code")}
        for key, value in sorted(refs.items()):
            if (key == f"asset:{code}" or key.startswith(f"asset:{code}@")) and isinstance(value, dict):
                asset = value.get("asset")
                if isinstance(asset, dict) and asset.get("provider_code"):
                    return {"type": "asset", "provider": asset["provider_code"]}
        return None

    def _from_database(code: str) -> dict | None:
        from lmf_quant.core.errors import LMFError
        from lmf_quant.database import repositories as repo

        row = repo.get_data_series(session, code)
        if row is not None:
            return {"type": "series", "provider": row.provider_code}
        try:
            a = repo.get_asset_by_symbol(session, code, period=period) if period else \
                repo.get_asset_by_symbol(session, code)
        except LMFError:          # ambiguous / not resolvable: unknown, never a guess
            return None
        if a is None:
            return None
        return {"type": "asset", "provider": a.provider.code if a.provider is not None else None}

    def resolve(code: str) -> dict | None:
        code = code.strip().upper()
        if code not in cache:
            cache[code] = _from_snapshot(code) or _from_database(code)
        return cache[code]

    return resolve


def merge_data_tiers(tiers: list[dict | None]) -> dict | None:
    """One tier for a study made of several runs (walk-forward folds, sensitivity cells): exploratory if any run
    was."""
    tiers = [t for t in tiers if t]
    if not tiers:
        return None
    reasons, seen = [], set()
    for t in tiers:
        for r in t["reasons"]:
            key = (r["code"], r.get("provider"))
            if key not in seen:
                seen.add(key)
                reasons.append(r)
    ex = sorted({p for t in tiers for p in t["exploratory_providers"]})
    crosschecked: dict[str, set] = {}
    for t in tiers:
        for s, ps in (t.get("crosschecked") or {}).items():
            crosschecked.setdefault(s, set()).update(ps)
    providers = sorted({p for t in tiers for p in t["providers"]})
    unknown = any(r["code"] == "provider_unknown" for r in reasons)
    return {"version": DATA_TIER_VERSION, "tier": "exploratory" if ex or unknown else "standard",
            "providers": providers, "exploratory_providers": ex,
            "exploratory_symbols": sorted({s for t in tiers for s in t["exploratory_symbols"]}), "reasons": reasons,
            "crosschecked": {s: sorted(ps) for s, ps in crosschecked.items()},
            "unreviewed_providers": unreviewed_providers(providers),
            "policy": {"decision": POLICY_DATE, "license_status": {p: _status(p) for p in ex}},
            "derived": any(t.get("derived") for t in tiers)}


def data_tier_of_providers(providers, derived: bool = True) -> dict:
    """B4 F0.2: a tier for a study that has no bars of its own (the fundamentals study reads regulator filings): the same
    contract as ``data_tier``, built from the provider codes alone (no assets, no benchmarks). Exploratory when one of
    them has an exploratory licence status; ``unreviewed_providers`` lists the ones whose terms were not reviewed."""
    codes = sorted({str(p) for p in providers if p})
    ex = [p for p in codes if is_exploratory_provider(p)]
    return {"version": DATA_TIER_VERSION, "tier": "exploratory" if ex else "standard", "providers": codes,
            "exploratory_providers": ex, "exploratory_symbols": [], "reasons": [_license_reason(p) for p in ex],
            "crosschecked": {}, "unreviewed_providers": unreviewed_providers(codes),
            "policy": {"decision": POLICY_DATE, "license_status": {p: _status(p) for p in ex}}, "derived": derived}


def merge_warnings(*groups: list[dict] | None, codes: frozenset[str] | None = None) -> list[dict]:
    """Warnings of several runs, deduplicated by (level, code, message) in first-seen order; only ``codes`` when
    given."""
    out, seen = [], set()
    for group in groups:
        for w in group or []:
            if codes is not None and w.get("code") not in codes:
                continue
            key = (w.get("level"), w.get("code"), w.get("message"))
            if "rows" in w:         # B4.0.2: the same text over other rows is another warning
                key += (repr(w["rows"]),)
            if key not in seen:
                seen.add(key)
                out.append(w)
    return out


def exploratory_warnings(snapshot_assets: list[dict], dynamic_universe: bool,
                         candidate_providers: dict[str, str | None] | None = None,
                         references: list[dict] | None = None, membership_set: str | None = None,
                         fx_conversions: dict | None = None, execution_rules: str | None = None) -> list[dict]:
    """Warnings of a run with exploratory bars (stable codes; one aggregated line per code, labels listed), from
    the same records as ``data_tier`` (``exploratory_sources``: assets, complements and asset references):

    * ``license`` (warning): licence status of the provider (text reflects the 2026-10-09 policy);
    * ``yahoo_survivorship_unverified`` (warning), ``yahoo_identity_not_pit`` (warning),
      ``yahoo_retroactive_adjustment`` (info): the Yahoo caveats;
    * ``universe_dynamic_yahoo`` (warning, strong): a non-static universe has Yahoo-priced candidates - always,
      independently of the ``universe_survivorship`` rule (>= 3 years, no delisted candidate);
    * ``provider_unknown`` (warning): an asset reference whose provider is unknown (tier reason of the same code).

    ``candidate_providers``: symbol -> provider of every universe candidate (with or without bars in the period).
    ``references``: ``reference_records`` of the run's asset benchmarks / factors (``benchmark:CODE``,
    ``factor:CODE``). ``execution_rules``: the run's rules version (the European caveat says what that rule does)."""
    _, by_provider, unknown = exploratory_sources(snapshot_assets,
                                                  list(references or []) + fx_references(fx_conversions))
    out = []

    def head(syms: list[str]) -> str:
        syms = sorted(syms)
        return ", ".join(syms[:20]) + (f" (+{len(syms) - 20} more)" if len(syms) > 20 else "")

    for p, syms in sorted(by_provider.items()):
        if _status(p) == "accepted_risk_internal":
            what = "corporate actions applied to the prices" if p in _EVENT_PROVIDERS else "prices"
            text = (f"{head(syms)}: {what} from {p}, whose terms remain restrictive. The project accepted the risk for "
                    f"internal, academic, non-commercial use (decision {_decision_date(p)}): EXPLORATORY-tier data; "
                    "raw data is not redistributed, only derived results - see data/licensing.py."
                    + (f" {LICENCE_CLAUSES[p]}" if p in LICENCE_CLAUSES else ""))
        else:
            text = (f"{head(syms)}: prices from a provider NOT licensed for institutional use ({p}) - see "
                    "data/licensing.py.")
        out.append({"level": "warning", "code": "license", "message": text})
    yahoo = sorted(by_provider.get("yahoo", []))
    if yahoo:
        out.append({"level": "warning", "code": "yahoo_survivorship_unverified",
                    "message": f"{head(yahoo)}: {PROVIDER_CAVEATS['yahoo'][0][1]} Results may carry survivorship "
                               "bias."})
        out.append({"level": "warning", "code": "yahoo_identity_not_pit",
                    "message": f"{head(yahoo)}: {PROVIDER_CAVEATS['yahoo'][1][1]}"})
        out.append({"level": "info", "code": "yahoo_retroactive_adjustment",
                    "message": f"{head(yahoo)}: {PROVIDER_CAVEATS['yahoo'][2][1]}"})
    venue_of = {r["symbol"]: (r.get("listing") or {}).get("venue") for r in snapshot_assets}
    kr = [x for x in yahoo if (venue_of.get(x) or "").upper() in KR_VENUES]
    if kr:
        out.append({"level": "warning", "code": "yahoo_kr_caveats", "message": f"{head(kr)}: {YAHOO_KR_CAVEAT}"})
    tw = [x for x in yahoo if (venue_of.get(x) or "").upper() in TW_VENUES]
    if tw:
        out.append({"level": "warning", "code": "yahoo_tw_caveats", "message": f"{head(tw)}: {YAHOO_TW_CAVEAT}"})
    ind = [x for x in yahoo if (venue_of.get(x) or "").upper() in IN_VENUES]
    if ind:
        out.append({"level": "warning", "code": "yahoo_in_caveats", "message": f"{head(ind)}: {YAHOO_IN_CAVEAT}"})
    venue_of.update({r["label"]: r.get("venue") for r in references or [] if r.get("label")})    # benchmarks / factors (rt9 L7)
    eur = [x for x in yahoo if (venue_of.get(x) or "").upper() in EU_CAVEAT_VENUES]
    if eur:
        out.append({"level": "warning", "code": "yahoo_eu_caveats", "message": f"{head(eur)}: {eu_caveat(execution_rules)}"})
    cn = sorted(by_provider.get("tencent", []))
    if cn:
        official = [x for x in cn if _cn_official(venue_of.get(x), membership_set)]
        other = [x for x in cn if x not in official]
        if other:
            out.append({"level": "warning", "code": "cn_portal_survivorship_unverified",
                        "message": f"{head(other)}: {CN_SURVIVORSHIP[''][1]} Results may carry survivorship bias."})
        if official:
            out.append({"level": "info", "code": "cn_portal_survivorship_official_list",
                        "message": f"{head(official)}: {CN_SURVIVORSHIP['official'][1]}"})
        out.append({"level": "warning", "code": "cn_portal_identity_not_pit",
                    "message": f"{head(cn)}: {PROVIDER_CAVEATS['tencent'][0][1]}"})
        out.append({"level": "info", "code": "cn_portal_own_adjustment",
                    "message": f"{head(cn)}: {PROVIDER_CAVEATS['tencent'][1][1]}"})
    if unknown:
        out.append({"level": "warning", "code": "provider_unknown", "message": _unknown_message(unknown)})
    if dynamic_universe:
        cn_cands = sorted({r["symbol"] for r in snapshot_assets if "tencent" in bar_providers(r)}
                          | {x for x, p in (candidate_providers or {}).items() if p == "tencent"})
        cn_unverified = [x for x in cn_cands if not _cn_official(venue_of.get(x), membership_set)]
        if cn_unverified:
            out.append({"level": "warning", "code": "universe_dynamic_cn_portal",
                        "message": f"STRONG WARNING - a non-static universe selects among {len(cn_unverified)} "
                                   "candidate(s) priced by Tencent that are not selected through the complete "
                                   f"official set SSE_OFFICIAL ({head(cn_unverified)}): no official listed/delisted "
                                   "list backs the candidate set (XSHE has none; an XSHG set must be SSE_OFFICIAL), so it is not "
                                   "shown to be survivorship-free. Treat the result as EXPLORATORY."})
        assets_yahoo = {r["symbol"] for r in snapshot_assets if "yahoo" in bar_providers(r)}   # candidates only
        cands = sorted(assets_yahoo | {s for s, p in (candidate_providers or {}).items() if p == "yahoo"})
        if cands:
            out.append({"level": "warning", "code": "universe_dynamic_yahoo",
                        "message": f"STRONG WARNING - a non-static universe selects among {len(cands)} candidate(s) "
                                   f"priced by Yahoo Finance ({head(cands)}): Yahoo does not serve most delisted "
                                   "instruments and identifies them only by their current ticker, so the candidate "
                                   "set is neither survivorship-free nor point-in-time. Treat the result as "
                                   "EXPLORATORY; prefer candidates from a licensed source with delisted coverage "
                                   "(e.g. B3 COTAHIST)."})
    return out


# --- venue realism (B3.5.4, decision 2026-10-09) ------------------------------------------------------------------
# Venues whose market rules the engine does NOT model (gate section 5.5): a run holding a listing there gets the stable
# warning ``market_rules_not_modelled``. The rules themselves belong to the portfolio domain (not implemented).
_KR_RULES = ("Korea (NOT VERIFIED against KRX rules): daily price limit +-30% from 2015-06-15 (+-15% before), "
             "volatility interruptions / sidecar / circuit breakers, T+2 settlement, short-selling bans (full ban "
             "2023-11-06..2025-03-30) and no naked short selling, retail short-selling restrictions")
# B3.5.6 Taiwan (gate section 5.1): the daily +-10% limit and T+2 are general knowledge, NOT VERIFIED against a TWSE /
# TPEx rulebook (the per-stock limit prices exist in the OpenAPI TWT84U, not fetched); the odd-lot session, the closing
# call auction and short-selling restrictions are named in the Swagger, mechanics NOT VERIFIED
_TW_RULES = ("Taiwan (NOT VERIFIED against TWSE / TPEx rules): daily price limit +-10%, T+2 settlement, odd-lot "
             "session and closing call auction, short-selling restrictions and trading halts")
# B3.5.7 India (gate section 5.1): every item is general knowledge or a secondary report, NOT VERIFIED against an NSE / BSE
# rulebook (the official pages answered 403 and were not circumvented)
_IN_RULES = ("India (NOT VERIFIED against NSE / BSE rules): per-stock price bands and circuit limits (2%, 5%, 10%, 20%), "
             "market-wide circuit breakers, T+1 settlement (T+0 optional), trade-for-trade series (EQ / BE / BZ), SME segments, "
             "lot and tick rules and short-selling restrictions")
# B3.5.2 Europe (2026-10-17): every item is general knowledge, NOT VERIFIED against an exchange rulebook or a tax authority (no
# source was read; no rate is stated). Transaction taxes are only NAMED where they are known to exist in the country.
_EU_BASE = ("opening / closing auctions and volatility interruptions, tick and lot sizes, short-selling restrictions, trading "
            "halts and settlement conventions")


def _eu_rules(country: str, tax: str = "") -> str:
    return f"{country} (NOT VERIFIED against exchange rulebooks): {tax + ', ' if tax else ''}{_EU_BASE}"


_EU_RULES: dict[str, str] = {
    "XLON": _eu_rules("United Kingdom", "stamp duty on purchases of UK shares (rate and scope NOT VERIFIED, not charged by the "
                                        "simulation), pence quotation"),
    "XPAR": _eu_rules("France", "the French financial transaction tax on shares of large French issuers (rate and scope NOT "
                                "VERIFIED, not charged by the simulation)"),
    "XMIL": _eu_rules("Italy", "the Italian financial transaction tax (rate and scope NOT VERIFIED, not charged by the "
                               "simulation)"),
    "XMAD": _eu_rules("Spain", "a Spanish financial transaction tax (existence, rate and scope NOT VERIFIED, not charged by "
                               "the simulation)"),
    "XAMS": _eu_rules("Netherlands"), "XBRU": _eu_rules("Belgium"), "XLIS": _eu_rules("Portugal"),
    "XDUB": _eu_rules("Ireland", "possible stamp duty on Irish shares (NOT VERIFIED, not charged by the simulation)"),
    "XETR": _eu_rules("Germany (Xetra)"), "XFRA": _eu_rules("Germany (Boerse Frankfurt)"),
    "XSWX": _eu_rules("Switzerland", "possible Swiss securities transfer stamp tax (NOT VERIFIED, not charged by the simulation)"),
    "XSTO": _eu_rules("Sweden"), "XHEL": _eu_rules("Finland"), "XCSE": _eu_rules("Denmark"), "XOSL": _eu_rules("Norway"),
    "XWBO": _eu_rules("Austria"),
}
UNMODELLED_MARKET_RULES: dict[str, str] = {
    **_EU_RULES,
    "XNSE": _IN_RULES,
    "XBOM": _IN_RULES,
    "XTAI": _TW_RULES,
    "ROCO": _TW_RULES,
    "XSHG": "mainland China: daily price limits (main board +-10%, risk-warning stocks, STAR +-20%, IPO days "
            "unlimited), T+1 (shares bought on day T sell from T+1), 100-share board lots, short-selling restrictions",
    "XSHE": "mainland China: daily price limits (main board +-10%, risk-warning stocks, ChiNext +-20%, IPO days "
            "unlimited), T+1 (shares bought on day T sell from T+1), 100-share board lots, short-selling restrictions",
    "XHKG": "Hong Kong: per-stock board lots, short-selling restrictions",
    # B3.5.5 Korea (gate section 5.1): every item is general knowledge, NOT VERIFIED against a KRX rulebook
    "XKRX": _KR_RULES,
    "XKOS": _KR_RULES,
    "XKON": _KR_RULES,
}
# HK RMB counters (XHKG listings quoted in CNY) trade OFFSHORE renminbi (CNH, not an ISO code); the only registered
# renminbi rate is the ONSHORE fixing (FRED H.10 DEXCHUS).
OFFSHORE_RMB_VENUES = frozenset({"XHKG"})


def venue_realism_warnings(snapshot_assets: list[dict], base_currency: str | None) -> list[dict]:
    """Stable warnings of a run from its recorded assets (``listing.venue``, ``currency``); never changes a number.

    * ``market_rules_not_modelled`` (warning): listings on XSHG / XSHE / XHKG - price limits, mainland T+1, board
      lots and short-selling restrictions are NOT modelled, so fills at a limit-locked price, same-day round trips on
      the mainland and odd-lot trades are possible in the simulation and not in the market;
    * ``fx_onshore_proxy_for_offshore_rmb`` (warning): an XHKG listing in CNY (an RMB counter: offshore renminbi)
      converted to another currency with the onshore CNY fixing - the offshore/onshore basis is not modelled; with a
      CNY BASE the same code says the offshore price is taken 1:1 as onshore CNY (no conversion at all)."""
    by_venue: dict[str, list[str]] = {}
    offshore: list[str] = []
    offshore_in_cny: list[str] = []
    base = (base_currency or "").upper()
    for rec in snapshot_assets:
        venue = ((rec.get("listing") or {}).get("venue") or "").upper()
        if venue in UNMODELLED_MARKET_RULES:
            by_venue.setdefault(venue, []).append(rec["symbol"])
        if venue in OFFSHORE_RMB_VENUES and (rec.get("currency") or "").upper() == "CNY":
            (offshore if base != "CNY" else offshore_in_cny).append(rec["symbol"])
    out = []
    if by_venue:
        parts = "; ".join(f"{v} ({', '.join(sorted(syms))}): {UNMODELLED_MARKET_RULES[v]}"
                          for v, syms in sorted(by_venue.items()))
        out.append({"level": "warning", "code": "market_rules_not_modelled",
                    "message": f"Market rules NOT modelled by the engine - {parts}. Fills at a limit-locked price, "
                               "same-day round trips on the mainland and odd-lot trades can occur in the simulation "
                               "but not in the market."})
    if offshore:
        out.append({"level": "warning", "code": "fx_onshore_proxy_for_offshore_rmb",
                    "message": f"{', '.join(sorted(offshore))}: Hong Kong RMB counter(s) trade offshore renminbi "
                               "(CNH); converted with the ONSHORE CNY fixing (FRED H.10 DEXCHUS) - no offshore rate "
                               "is registered, and the offshore/onshore basis is not modelled."})
    if offshore_in_cny:
        out.append({"level": "warning", "code": "fx_onshore_proxy_for_offshore_rmb",
                    "message": f"{', '.join(sorted(offshore_in_cny))}: Hong Kong RMB counter(s) trade offshore "
                               "renminbi (CNH, not an ISO code) and are held in a CNY base WITHOUT conversion: the "
                               "offshore price is taken 1:1 as onshore CNY - the offshore/onshore basis is not "
                               "modelled."})
    return out


def special_session_execution_warnings(orders, calendar_of: dict, closures) -> list[dict]:
    """``special_session_execution`` (warning, audit rt8 L3): orders whose execution bar is an EVIDENCED special session of the
    run's overlay table (Muhurat: one hour, often at an unusual time of day; a budget Sunday; a DR-test Saturday). The engine
    fills at the bar's open with its normal liquidity assumptions, which do not hold for a one-hour session. ``calendar_of``:
    symbol -> calendar code; ``closures``: the run's overlay (``execution_rules.closure_calendars``). Never changes a number."""
    from lmf_quant.data.calendars import evidenced_special_sessions

    if orders is None or len(orders) == 0 or not closures:
        return []
    hits: dict[str, list[str]] = {}
    for sym, ts in zip(orders["symbol"], orders["exec_ts"], strict=True):
        cal = calendar_of.get(sym)
        t = pd.Timestamp(ts)
        day = (t.tz_convert("UTC").tz_localize(None) if t.tzinfo is not None else t).normalize().date()
        sessions = evidenced_special_sessions(cal, closures)
        if day in sessions:
            ss = sessions[day]
            hits.setdefault(sym, []).append(f"{day.isoformat()} {ss.open_local}-{ss.close_local} local")
    if not hits:
        return []
    parts = "; ".join(f"{s} [{', '.join(sorted(set(d)))}]" for s, d in sorted(hits.items()))
    return [{"level": "warning", "code": "special_session_execution",
             "message": f"{parts}: order(s) executed on a SPECIAL session (Muhurat: about one hour, sometimes in the evening or "
                        "midday; budget Sunday; disaster-recovery test Saturday). The engine fills at the bar's open with "
                        "its normal liquidity and cost assumptions, which are not representative of a one-hour session "
                        "(thin volume, wider spreads, price bands). Numbers are NOT changed."}]


def calendar_confidence_warnings(listings: list[tuple[str, str | None]], start) -> list[dict]:
    """``calendar_low_confidence`` (warning): the run's period starts before the day from which a listing's calendar is
    trusted (``CALENDAR_LOW_CONFIDENCE``: XBOM, 2014-10-03 - the library's earlier Indian holidays are a broker blog's
    list, 1998 visibly incomplete). It is NOT a floor: nothing is removed and nothing is DATA NOT AVAILABLE; missing-session
    counts, session schedules and annualization before that day are unverified. ``listings``: (symbol, calendar code)."""
    from lmf_quant.data.calendars import CALENDAR_LOW_CONFIDENCE

    start_ts = pd.Timestamp(start)
    by_cal: dict[str, list[str]] = {}
    for symbol, code in listings:
        low = CALENDAR_LOW_CONFIDENCE.get(code or "")
        if low is not None and start_ts < low[0]:
            by_cal.setdefault(code, []).append(symbol)
    return [{"level": "warning", "code": "calendar_low_confidence",
             "message": f"{', '.join(sorted(set(syms)))}: the period starts {pd.Timestamp(start).date()}, before "
                        f"{CALENDAR_LOW_CONFIDENCE[code][0].date()}, the day from which the trading calendar {code} is "
                        f"trusted - {CALENDAR_LOW_CONFIDENCE[code][1]}. No session is removed or invented."}
            for code, syms in sorted(by_cal.items())]


def calendar_bound_warnings(listings: list[tuple[str, str | None]], end) -> list[dict]:
    """``calendar_library_bound`` (warning): the run's period ends after the last session the platform knows for a
    listing's calendar (``calendar_span``: the library's ``bound_max`` for a PRECOMPUTED calendar such as XSHG, see
    ``CALENDAR_BOUND_WATCH``). Nothing is extrapolated: after that day the calendar knows no session, so expected
    sessions stop there (missing-session counts do not cover the tail) and the bars' availability instants fall back
    to the conservative bound (``bar_instants_fallback``). ``listings``: (symbol, calendar code)."""
    from lmf_quant.data.calendars import CALENDAR_BOUND_WATCH, calendar_span

    end_ts = pd.Timestamp(end)
    by_cal: dict[str, list[str]] = {}
    for symbol, code in listings:
        if not code:
            continue
        try:
            span = calendar_span(code)
        except Exception:  # noqa: BLE001 - an unsupported calendar has its own warning (calendar_unavailable)
            continue
        if span is not None and end_ts > span[1].tz_localize(None):
            by_cal.setdefault(code, []).append(symbol)
    out = []
    for code, syms in sorted(by_cal.items()):
        last = calendar_span(code)[1].date()
        watch = CALENDAR_BOUND_WATCH.get(code)
        out.append({"level": "warning", "code": "calendar_library_bound",
                    "message": f"{', '.join(sorted(set(syms)))}: the period ends after {last}, the last session the "
                               f"trading calendar {code} knows (library bound){f' - {watch[1]}' if watch else ''}. "
                               "No session is extrapolated: expected sessions stop at that day (missing sessions after "
                               "it are not counted) and later bars get the conservative availability bound "
                               "(bar_instants_fallback). Upgrade exchange-calendars once it records the closures."})
    return out


# --- China portals: per-run adjustment / quality warnings (H2, audit 2026-10-11) -----------------------------------
CN_RUN_WARNING_CODES = frozenset({"cn_unadjusted_corporate_actions", "cn_adjustment_from_reference_factor",
                                  "cn_factor_check_failed", "cn_factor_check_inconclusive", "cn_weekend_bars_dropped",
                                  "cn_factor_check_minor",
                                  "cn_return_outside_price_limit"})
# Daily price limits used as a SANITY bound on adjusted returns (gate B3.5.4 section 5.5). Before 1996-12-16 no check
# (limits introduced then - general knowledge, NOT VERIFIED against the exchange notice). ST/*ST stocks (+-5% until
# 2026-07-06) are not identifiable point-in-time: the board limit is used as an UPPER bound (never a false alarm from
# it). IPO days: the first 5 sessions after ``listed_at`` are skipped (unlimited / +44% regimes). A return across a
# gap of more than 10 calendar days (resumption after a suspension; rules NOT VERIFIED) is skipped.
LIMITS_FROM = pd.Timestamp("1996-12-16")


def _board_limit(code: str, day: pd.Timestamp) -> float | None:
    if day < LIMITS_FROM:
        return None
    if code.startswith(("688", "689")):
        return 0.20 if day >= pd.Timestamp("2019-07-22") else None
    if code.startswith(("300", "301")):
        return 0.20 if day >= pd.Timestamp("2020-08-24") else 0.10
    return 0.10


def _tw_limit(code: str, day: pd.Timestamp) -> float | None:
    """Taiwan daily price limit used as an UPPER bound on adjusted returns: +-10% (general knowledge, NOT VERIFIED
    against a TWSE / TPEx rulebook). The limit was lower before 2015-06-01 (7%, NOT VERIFIED), so 10% never raises a
    false alarm from the rule itself; the 5 sessions after the listing (IPO days) are skipped by the caller."""
    return 0.10


def price_limit_breaches(code: str, bars: pd.DataFrame | None, listed_at=None, start=None, end=None,
                         limit=None) -> list[str]:
    """Dates whose ADJUSTED close-to-close return (against the ex-right reference: previous adjusted close minus the
    day's cash dividend per share) exceeds the board's daily limit - a sign of a missed or wrong adjustment, or of a
    bad bar. Never changes a number."""
    if bars is None or len(bars) < 2:
        return []
    idx = pd.DatetimeIndex(bars.index)
    days = (idx.tz_convert(None) if idx.tz is not None else idx).normalize()
    close = bars["close"].to_numpy(dtype="float64")
    div = bars["dividends"].fillna(0.0).to_numpy(dtype="float64")
    skip_until = None
    if listed_at is not None:
        after = days[days >= pd.Timestamp(listed_at)]
        skip_until = after[min(4, len(after) - 1)] if len(after) else None
    lo = pd.Timestamp(start) if start is not None else None
    hi = pd.Timestamp(end) if end is not None else None
    out = []
    for i in range(1, len(days)):
        d = days[i]
        if (lo is not None and d < lo) or (hi is not None and d > hi):
            continue
        if skip_until is not None and d <= skip_until:
            continue
        if (d - days[i - 1]).days > 10:
            continue
        lim = (limit or _board_limit)(code, d)
        ref = close[i - 1] - div[i]
        if lim is None or not (ref > 0) or not np.isfinite(close[i]):
            continue
        r = close[i] / ref - 1.0
        if abs(r) > lim + 0.002 + 0.011 / ref:
            out.append(d.date().isoformat())
    return out


_CN_RUN_TEXT = {
    "cn_unadjusted_corporate_actions": ("warning", "corporate actions NOT applied to the prices (unsupported or not "
                                        "verified: rights on a dividend day, several rights on one day, B-share cash "
                                        "amounts) - returns across these ex-dates are wrong"),
    "cn_adjustment_from_reference_factor": ("warning", "adjusted FROM SINA'S OWN FACTOR (a factor step with no "
                                            "event in Sina's dividend table, e.g. the share-structure reform): a "
                                            "derived adjustment, not an event of ours"),
    "cn_factor_check_failed": ("warning", "own adjustment DIFFERS from Sina's factor by more than 0.1% of the day's "
                               "return on the dates listed (kept, own formula: Sina's dividend table and its factor "
                               "disagree, e.g. a special dividend missing from the table) - check the ingestion "
                               "lineage"),
    "cn_factor_check_minor": ("info", "own adjustment differs from Sina's factor by less than 0.1% of the day's return "
                              "(above the 1e-6 agreement tolerance: Sina's step implies another previous close or cash "
                              "amount; kept, own formula)"),
    "cn_factor_check_inconclusive": ("info", "own adjustment could not be compared with Sina's factor (no comparable "
                                     "step)"),
    "cn_weekend_bars_dropped": ("info", "Saturday/Sunday bars served by Tencent were dropped (not sessions of the "
                                "exchange calendar; Saturday trading before 1995-05-01 NOT VERIFIED - no primary "
                                "calendar source)"),
    "cn_return_outside_price_limit": ("warning", "adjusted daily return beyond the board's price limit (+-10% main "
                                      "board, +-20% STAR / ChiNext since 2020-08-24; checked from 1996-12-16, IPO days "
                                      "and returns across suspensions skipped; ST not identifiable) - a missed "
                                      "adjustment or a bad bar; data NOT changed"),
}


# audit rt8 H1(c): an UNEXPLAINED discontinuity - a one-day fall of 50% or more, or a rise of 100% or more, with no split or
# dividend event around it (+-2 sessions) - in a provider series is the signature of a series that splices ANOTHER instrument's
# history under the current code (ULTRACEMCO -75.6% on 2004-08-24: the demerger parent's price up to that day; HCLTECH.BO
# +453% on 2000-01-11: eight bars at ~18 rupees before the debut). The volume ratio against the previous 20 sessions is
# reported, not required (HCLTECH.BO's pre-debut volume was itself huge). A STRONG warning, never a block and never a change
# of the data: where the listing date is evidenced (data.listing_evidence) the bars before it are already cut.
DISC_DROP, DISC_JUMP = -0.5, 1.0
DISC_MAX_LISTED = 5


def series_discontinuities(bars: pd.DataFrame | None) -> list[dict]:
    """Unexplained one-day jumps of a daily series: [{date, ret, volume_ratio, index}] (``index`` = position in the series)."""
    if bars is None or len(bars) < 3 or "close" not in bars:
        return []
    close = bars["close"].astype("float64")
    ret = close.pct_change()
    ev = pd.Series(False, index=bars.index)
    if "split_ratio" in bars:
        ev |= bars["split_ratio"].fillna(1).ne(1)
    if "dividends" in bars:
        ev |= bars["dividends"].fillna(0).ne(0)
    near = ev.rolling(5, center=True, min_periods=1).max().astype(bool)
    hits = ret[((ret <= DISC_DROP) | (ret >= DISC_JUMP)) & ~near]
    vol = bars["volume"].astype("float64") if "volume" in bars else None
    out = []
    for ts, r in hits.items():
        i = bars.index.get_loc(ts)
        ratio = None
        if vol is not None and i >= 5:
            prev = vol.iloc[max(0, i - 20):i]
            med = float(prev.median()) if len(prev) else 0.0
            ratio = round(float(vol.iloc[i]) / med, 1) if med > 0 and vol.iloc[i] == vol.iloc[i] else None
        out.append({"date": pd.Timestamp(ts).date().isoformat(), "ret": float(r), "volume_ratio": ratio, "index": int(i)})
    return out


def series_discontinuity_warnings(assets, frames: dict) -> list[dict]:
    """``series_discontinuity`` (warning, strong): listings whose run bars have an unexplained one-day fall of 50% or more or
    rise of 100% or more (no split / dividend within 2 sessions): the series may splice another instrument's history under
    this code. Never changes the data."""
    parts = []
    for a in assets:
        hits = series_discontinuities(frames.get(a.symbol))
        if hits:
            shown = ", ".join(f"{h['date']} {h['ret']:+.1%}" + (f" (volume x{h['volume_ratio']:g})" if h["volume_ratio"] else "")
                              + (" at the START of the series" if h["index"] < 60 else "") for h in hits[:DISC_MAX_LISTED])
            parts.append(f"{a.symbol} [{shown}{' ...' if len(hits) > DISC_MAX_LISTED else ''}]")
    if not parts:
        return []
    return [{"level": "warning", "code": "series_discontinuity",
             "message": f"STRONG: {'; '.join(parts)}: a one-day fall of 50% or more / rise of 100% or more with no split or "
                        "dividend around it. The provider series may splice ANOTHER instrument's history under this code (a "
                        "demerger parent, a predecessor, a different share class), so returns, volatility and drawdowns "
                        "across the jump are not those of this listing. Check the listing date (an evidenced or official "
                        "listing date cuts the history before it) and the source; data NOT changed."}]


def tw_run_warnings(assets, frames: dict, start, end) -> list[dict]:
    """``tw_return_outside_price_limit`` (warning): STOCK / ETF listings of XTAI / ROCO whose daily return (against the
    ex-dividend reference) exceeds +-10% inside the run period - a split Yahoo re-based without an event, a capital
    reduction, a stale or wrong bar. Indexes are not limited. NOT VERIFIED rule (``_tw_limit``); data NOT changed."""
    out = []
    for a in assets:
        if (getattr(a, "exchange", "") or "").upper() not in ("XTAI", "ROCO"):
            continue
        if (getattr(a, "asset_class", "") or "").lower() not in ("equity", "etf"):
            continue
        hits = price_limit_breaches(a.symbol, frames.get(a.symbol), getattr(a, "listed_at", None), start, end,
                                    limit=_tw_limit)
        if hits:
            more = " ..." if len(hits) > 20 else ""
            out.append(f"{a.symbol} [{', '.join(hits[:20])}{more}]")
    if not out:
        return []
    return [{"level": "warning", "code": "tw_return_outside_price_limit",
             "message": f"{'; '.join(out)}: adjusted daily return beyond +-10% (the Taiwanese daily limit; NOT VERIFIED, "
                        "lower before 2015-06-01; checked from the 6th session after the listing, returns across a "
                        "gap of more than 10 days skipped) - a split re-based without an event, a capital reduction, "
                        "or a bad bar; data NOT changed."}]


def cn_run_warnings(assets, frames: dict, start, end) -> list[dict]:
    """Per-run warnings of tencent-priced listings (codes ``CN_RUN_WARNING_CODES``), from the listing's
    ``metadata_["cn_adjustment"]`` (written at ingestion; also in a dataset snapshot, which records listing metadata)
    and the run's provider bars (``frames``). Dates are listed per symbol, inside the run period."""
    s0, s1 = pd.Timestamp(start).date().isoformat(), pd.Timestamp(end).date().isoformat()
    groups: dict[str, list[str]] = {c: [] for c in CN_RUN_WARNING_CODES}

    def dates_in(items) -> list[str]:
        return sorted({d for d in items if s0 <= d <= s1})

    for a in assets:
        if getattr(getattr(a, "provider", None), "code", None) != "tencent":
            continue
        sym = a.symbol
        hist = (getattr(a, "metadata_", None) or {}).get("cn_adjustment") or []
        unsupported = dates_in(u["ex_date"] for h in hist for u in h.get("unsupported") or [])
        derived = dates_in(d for h in hist for d in h.get("derived_from_reference_factor") or [])
        weekend = dates_in(d for h in hist for d in h.get("weekend_dropped") or [])
        # L7 (red team 2026-10-12): only the MOST RECENT check of a download covering the whole stored history (a full
        # refresh: the earliest download start) - the adjustment the stored bars carry; older records describe a
        # superseded adjustment and a later incremental download checks only its own short span
        with_check = [h for h in hist if h.get("factor_check")]
        earliest = min((str((h.get("downloaded") or ["9999"])[0]) for h in with_check), default=None)
        full = [h for h in with_check if str((h.get("downloaded") or ["9999"])[0]) == earliest]
        checks = [h["factor_check"] for h in (full or with_check)[-1:]]
        if unsupported:
            groups["cn_unadjusted_corporate_actions"].append(f"{sym} [{', '.join(unsupported[:20])}]")
        if derived:
            groups["cn_adjustment_from_reference_factor"].append(f"{sym} [{', '.join(derived[:20])}]")
        if weekend:
            groups["cn_weekend_bars_dropped"].append(f"{sym} [{', '.join(weekend[:20])}]")
        material = dates_in(d for c in checks for d in c.get("material_disagreements") or [])
        legacy = [c for c in checks if "material_disagreements" not in c and c.get("within_tolerance") is False]
        if material:
            groups["cn_factor_check_failed"].append(f"{sym} [{', '.join(material[:20])}]")
        elif legacy:        # recorded before the 2026-10-12 bar-by-bar check: absolute tolerance, no dates
            worst = max((c.get("max_abs_diff") or 0.0) for c in legacy)
            groups["cn_factor_check_failed"].append(f"{sym} (max |diff| {worst:.3g})")
        elif dates_in(d for c in checks for d in c.get("minor_disagreements") or []):
            minor = dates_in(d for c in checks for d in c.get("minor_disagreements") or [])
            groups["cn_factor_check_minor"].append(f"{sym} [{', '.join(minor[:20])}]")
        elif any(c.get("within_tolerance") is None for c in checks):
            groups["cn_factor_check_inconclusive"].append(sym)
        code = str(getattr(a, "provider_symbol", "") or "")[-6:]
        breaches = price_limit_breaches(code, frames.get(sym), getattr(a, "listed_at", None), start, end)
        if breaches:
            more = " ..." if len(breaches) > 20 else ""
            groups["cn_return_outside_price_limit"].append(f"{sym} [{', '.join(breaches[:20])}{more}]")
    return [{"level": _CN_RUN_TEXT[c][0], "code": c, "message": f"{'; '.join(v)}: {_CN_RUN_TEXT[c][1]}."}
            for c, v in sorted(groups.items()) if v]
