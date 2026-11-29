"""History backfill of a listing (rules_v2 ``source_backfill_v1``; decision 2026-10-16; audits rt5 and rt6).

A source with role ``backfill`` of the SAME listing (``asset_sources.role``, e.g. Yahoo for an Alpaca iex listing) may
supply the daily bars BEFORE the primary provider's coverage start. The decision is taken ONCE PER LISTING, by a
preparation step (``prepare_backfill``; CLI ``python -m lmf_quant.data.backfill prepare|pending|fix-metadata``), never
by a backtest:

* the verdict (``SPLICE`` / ``REFUSED`` / ``UNAVAILABLE`` / ``STALE`` / ``NOT_APPLICABLE``) with its reason, statistics,
  preparation date, algorithm version, thresholds and the SHA-256 of the STORED bars it checked is written in
  ``asset_sources.metadata["backfill"]["verdict"]`` of the backfill source;
* backtests (``MarketDataService.apply_backfill``) only READ the verdict (once per listing per run) and the stored bars:
  no download, no decision, so the past of a listing is the same for every start / end, walk-forward fold, paper step,
  benchmark or risk-factor use; a listing without a SPLICE verdict is simply not backfilled - stated, never an error.

The verdict uses bars AFTER the boundary (the overlap window): that is DATA CLEANING at the listing level (are the two
series the same instrument on the same basis?), recorded with its date and identical for every run - never a signal.

Checks of a SPLICE verdict (any failure -> REFUSED with ``reason_code``):
* the primary has a coverage limit (``DataUnavailableError.coverage_start``) and the listing already traded at it:
  primary first bar within ``LATE_LISTING_SESSIONS`` sessions of the coverage start - a listing that starts later is a
  real later listing / spin-off / merger and is NEVER backfilled (``late_listing``, normal late entry);
* overlap on the FIXED window [boundary, the primary's ``OVERLAP_BARS``-th bar] (independent of any run): at least
  ``MIN_OVERLAP`` common bars, ``compare`` verdict "consistent" and the boundary bar within ``DISCREPANCY_TOL``
  (``overlap`` / ``boundary``); a PARTIAL answer of the source (not reaching the window, or starting later than an
  earlier SPLICE) is UNAVAILABLE, retryable - never a verdict on the data;
* continuity at the boundary (``continuity``): the spliced return (last backfill close -> first primary close) equals
  the backfill source's own return of that day within ``BOUNDARY_RETURN_TOL``, and that own return is not a jump
  (beyond max(``BOUNDARY_JUMP_FLOOR``, ``BOUNDARY_JUMP_SIGMA`` robust sigmas) without a split); the boundary OPEN
  difference is recorded (``boundary_return.open_diff``) and warned in next_open runs;
* start of the series in another trading regime (``trim_start``): thin leading bars and a volume step within the first
  ``STEP_SEGMENT`` bars of a series that starts after ``FLOOR`` (when-issued / OTC before the regular-way listing:
  CARR, OTIS, DOW, FOXA, VICI, VST) are CUT - the regular-way series after them is the listing's; fewer than
  ``MIN_BACKFILL_BARS`` left -> ``too_short``;
* identity heuristics on the backfill series BEFORE the boundary (``identity``; NOT verified by an independent
  source): no split with a non-simple ratio (``simple_ratio``: 1:N / N:1 with N <= 100 or p:q with p, q <= 50 - DELL's
  1806:1000 exchange is not), at most ``MAX_ZERO_VOLUME_FRAC`` zero-volume bars and ``MAX_REPEATED_CLOSE_FRAC``
  repeated closes (and no ``STEP_WINDOW``-bar window above 25%), no gap longer than ``MAX_GAP_SESSIONS`` sessions, no
  one-day move beyond x3 / /3 without a split. A ticker reused by another instrument that passes all of them is NOT
  detected.

Volume before the boundary is NOT spliced (NaN = DATA NOT AVAILABLE): the backfill source's volume is another basis
(Yahoo consolidated vs IEX-only) and is kept only in ``source_bars`` (readable through the alias); criteria that need
volume (ADV, Amihud illiquidity) are NaN on windows that reach before the boundary.

A rebase of the primary or a re-download of the source after the preparation changes a SHA-256: the run treats the
verdict as STALE (no backfill, warning); a full refresh marks it STALE in the database only if the checked bars changed;
``prepare_backfill`` ingests the primary FIRST and downloads the source again when the primary's split events or overlap
window changed since the previous verdict (so a REFUSED caused by a stale basis is not permanent).
"""

from __future__ import annotations

import hashlib
import math
from datetime import UTC, date, datetime, timedelta
from fractions import Fraction

import numpy as np
import pandas as pd

from lmf_quant.core.enums import Frequency
from lmf_quant.core.errors import DataUnavailableError, LMFError, ProviderError, ValidationError
from lmf_quant.data.sources import DISCREPANCY_TOL, compare, to_primary_basis

RULE = "source_backfill_v1"
ALGORITHM = "backfill_prepare_v2"   # rt6: start trimming, partial answers, refresh after the primary, 1:N ratios
ROLE = "backfill"
FLOOR = date(2016, 1, 1)            # first date requested from the backfill source (the goal of option d: 2016)
OVERLAP_BARS = 60
MIN_OVERLAP = 50
LATE_LISTING_SESSIONS = 5
BOUNDARY_RETURN_TOL = 0.005
BOUNDARY_JUMP_FLOOR = 0.10  # source |log return| on the boundary day beyond max(10%, 6 sigma) refuses
BOUNDARY_JUMP_SIGMA = 6.0
SIMPLE_SPLIT_MAX = 50       # p:q with p, q <= 50 ...
SIMPLE_SPLIT_INT_MAX = 100  # ... or 1:N / N:1 with N <= 100
MAX_ZERO_VOLUME_FRAC = 0.05
MAX_REPEATED_CLOSE_FRAC = 0.05
MAX_WINDOW_SPARSE_FRAC = 0.25
MAX_GAP_SESSIONS = 5
EXTREME_MOVE = math.log(3.0)
STEP_WINDOW = 20
STEP_MIN = 5
STEP_RATIO = 5.0            # thin start: the bar before t and the median before t below 1/5 of the median after t
STEP_SEGMENT = 60           # ... within the first 60 bars of a series that starts after FLOOR
MIN_BACKFILL_BARS = 20
THRESHOLDS = dict(
    OVERLAP_BARS=OVERLAP_BARS, MIN_OVERLAP=MIN_OVERLAP, LATE_LISTING_SESSIONS=LATE_LISTING_SESSIONS,
    BOUNDARY_RETURN_TOL=BOUNDARY_RETURN_TOL, BOUNDARY_JUMP_FLOOR=BOUNDARY_JUMP_FLOOR,
    BOUNDARY_JUMP_SIGMA=BOUNDARY_JUMP_SIGMA, SIMPLE_SPLIT_MAX=SIMPLE_SPLIT_MAX,
    SIMPLE_SPLIT_INT_MAX=SIMPLE_SPLIT_INT_MAX, MAX_ZERO_VOLUME_FRAC=MAX_ZERO_VOLUME_FRAC,
    MAX_REPEATED_CLOSE_FRAC=MAX_REPEATED_CLOSE_FRAC, MAX_WINDOW_SPARSE_FRAC=MAX_WINDOW_SPARSE_FRAC,
    MAX_GAP_SESSIONS=MAX_GAP_SESSIONS, EXTREME_MOVE="x3",
    STEP_WINDOW=STEP_WINDOW, STEP_RATIO=STEP_RATIO, STEP_SEGMENT=STEP_SEGMENT, MIN_BACKFILL_BARS=MIN_BACKFILL_BARS,
    DISCREPANCY_TOL=DISCREPANCY_TOL, FLOOR=FLOOR.isoformat())
SPLICE, REFUSED, UNAVAILABLE, STALE, NOT_APPLICABLE = "SPLICE", "REFUSED", "UNAVAILABLE", "STALE", "NOT_APPLICABLE"
SHA_COLUMNS = ["open", "high", "low", "close", "dividends", "split_ratio"]
SURVIVORSHIP_NOTE = ("history before the boundary exists only for listings alive at the primary's coverage start and "
                     "still listed at the primary today (no delisted names); refusals concentrate in ETFs and "
                     "illiquid names")
IDENTITY_NOTE = ("same listing; provider symbol from the listing's ticker; checked once per listing by the preparation "
                 "(data.backfill: overlap window, boundary continuity, start-regime trim, identity heuristics) - NOT "
                 "verified by an independent source")


def frame_sha(df: pd.DataFrame, cols: list[str] = SHA_COLUMNS) -> str:
    """SHA-256 of a STORED frame (dates + the price / event columns, 10 significant digits). The preparation and the
    run hash the same stored frame (rt6 L2), never a converted copy."""
    if df.empty:
        return hashlib.sha256(b"").hexdigest()
    body = df.reindex(columns=cols).to_csv(float_format="%.10g", date_format="%Y-%m-%d")
    return hashlib.sha256(body.encode()).hexdigest()


def splits_sha(splits: pd.Series) -> str:
    """SHA-256 of the primary's split events (a re-based primary changes it)."""
    body = ";".join(f"{pd.Timestamp(d).date()}:{float(r):.10g}" for d, r in splits.sort_index().items())
    return hashlib.sha256(body.encode()).hexdigest()


def simple_ratio(r: float) -> bool:
    """A real split ratio: 1:N or N:1 with N <= 100 (1:100 reverse, 20:1...) or p:q with p, q <= 50 (3:2, 5:4...);
    1.806 (DELL's 1806:1000 exchange) is not."""
    if not (r > 0 and math.isfinite(r)):
        return False
    for x in (r, 1.0 / r):
        n = round(x)
        if 1 <= n <= SIMPLE_SPLIT_INT_MAX and abs(x - n) <= 1e-6 * x:
            return True
    f = Fraction(r).limit_denominator(SIMPLE_SPLIT_MAX)
    return f.numerator <= SIMPLE_SPLIT_MAX and abs(float(f) - r) <= 1e-6 * r


def trim_start(pre: pd.DataFrame, floor: date) -> tuple[pd.DataFrame, dict | None]:
    """Drop the beginning of a backfill series traded in another regime (when-issued / OTC before the regular-way
    listing). Only for a series that STARTS after ``floor`` (a new listing / regime at the source): the cut is at the
    LAST bar t within the first ``STEP_SEGMENT`` bars such that both the bar before t and the median of the (up to
    ``STEP_WINDOW``) bars before t traded less than 1/``STEP_RATIO`` of the median of the ``STEP_WINDOW`` bars from t.
    Returns (kept bars, record of the cut or None). A volume shock later in the series (COVID 2020-03, a news day), a
    lone thin bar among normal ones, or a series that already traded at ``floor`` are never cut. Cutting (not
    refusing): the regular-way series after the step IS the listing's history; the earlier segment is sparse."""
    n = len(pre)
    if not n or pre.index[0] <= pd.Timestamp(floor, tz="UTC") + pd.Timedelta(days=7):
        return pre, None
    vol = pre["volume"].fillna(0.0).to_numpy()
    step = None
    for t in range(1, min(STEP_SEGMENT, n - STEP_MIN) + 1):
        nxt = float(np.median(vol[t:t + STEP_WINDOW]))
        prev = float(np.median(vol[max(0, t - STEP_WINDOW):t]))
        if nxt > 0 and vol[t - 1] * STEP_RATIO < nxt and prev * STEP_RATIO < nxt:
            step = t
    if step is None:
        return pre, None
    while step < min(STEP_SEGMENT, n - STEP_MIN):    # the first kept bar must itself not be thin
        nxt = float(np.median(vol[step + 1:step + 1 + STEP_WINDOW]))
        if nxt > 0 and vol[step] * STEP_RATIO < nxt:
            step += 1
        else:
            break
    return pre.iloc[step:], {
        "original_from": pre.index[0].date().isoformat(), "from": pre.index[step].date().isoformat(),
        "bars_dropped": step,
        "reason": f"thin trading before {pre.index[step].date()} (volume below 1/{STEP_RATIO:g} of the median of the "
                  f"{STEP_WINDOW} bars after it) at the start of the series: when-issued / OTC trading before the "
                  "regular-way listing"}


def identity_findings(pre: pd.DataFrame, sessions: pd.DatetimeIndex) -> list[str]:
    """Signs that the backfill series before the boundary is not (only) this listing: non-simple split ratios, stale /
    zero-volume quotes (over the series and in any ``STEP_WINDOW``-bar window), long gaps, extreme one-day moves
    without a split. Empty = none found (NOT a proof)."""
    out = []
    splits = pre["split_ratio"][(pre["split_ratio"] != 1.0) & pre["split_ratio"].notna()]
    odd = [f"{d.date()} ratio {r:g}" for d, r in splits.items() if not simple_ratio(float(r))]
    if odd:
        out.append(f"split with a non-simple ratio ({', '.join(odd[:3])}): an exchange of instruments, not a split")
    n = len(pre)
    zero_s = (pre["volume"].fillna(0.0) <= 0).astype(float)
    rep_s = (pre["close"].diff() == 0).astype(float)
    zero = float(zero_s.mean()) if n else 0.0
    rep = float(rep_s.iloc[1:].mean()) if n > 1 else 0.0
    if zero > MAX_ZERO_VOLUME_FRAC:
        out.append(f"{zero:.1%} of the bars have zero volume (> {MAX_ZERO_VOLUME_FRAC:.0%}): stale or OTC quotes")
    if rep > MAX_REPEATED_CLOSE_FRAC:
        out.append(f"{rep:.1%} of the closes repeat the previous one (> {MAX_REPEATED_CLOSE_FRAC:.0%}): stale quotes")
    if n >= STEP_WINDOW and not out:
        worst = max(float(zero_s.rolling(STEP_WINDOW).mean().max()), float(rep_s.rolling(STEP_WINDOW).mean().max()))
        if worst > MAX_WINDOW_SPARSE_FRAC:
            out.append(f"a {STEP_WINDOW}-bar window with {worst:.0%} zero-volume or repeated closes: sparse trading "
                       "inside the series")
    if n and len(sessions):
        s = sessions[(sessions >= pre.index[0]) & (sessions <= pre.index[-1])]
        run = longest = 0
        for ok in s.isin(pre.index):
            run = 0 if ok else run + 1
            longest = max(longest, run)
        if longest > MAX_GAP_SESSIONS:
            out.append(f"a gap of {longest} sessions without bars (> {MAX_GAP_SESSIONS})")
    lr = np.log(pre["close"].where(pre["close"] > 0)).diff()
    lr = lr[(pre["split_ratio"] == 1.0)]
    big = lr[lr.abs() > EXTREME_MOVE]
    if len(big):
        out.append(f"one-day move beyond x3 without a split on {big.index[0].date()} (possible instrument change)")
    return out


def coverage_start(provider, today: date) -> date | None:
    """The primary provider's coverage start for daily bars (``DataUnavailableError.coverage_start`` for a request
    from ``FLOOR``); None when it serves ``FLOOR`` (no coverage limit to backfill)."""
    try:
        provider.check_availability(Frequency.D1, FLOOR, today - timedelta(days=1), today=today)
    except DataUnavailableError as exc:
        return getattr(exc, "coverage_start", None)
    return None


def evaluate(primary: pd.DataFrame, backfill_bars: pd.DataFrame, cov_start: date, sessions: pd.DatetimeIndex,
             floor: date = FLOOR, previous_from: str | None = None) -> dict:
    """Pure verdict from the primary's bars from its coverage start and the backfill bars (on the primary's basis).
    ``previous_from``: the ``from`` of an earlier SPLICE (a later start now is a partial answer, retryable)."""
    v: dict = {"coverage_start": cov_start.isoformat(), "floor": floor.isoformat()}
    if primary.empty:
        return {**v, "status": UNAVAILABLE, "reason": "the primary has no stored bars from its coverage start"}
    boundary = primary.index[0]
    v["boundary"] = boundary.date().isoformat()
    lag = int(((sessions >= pd.Timestamp(cov_start, tz="UTC")) & (sessions < boundary)).sum())
    if lag > LATE_LISTING_SESSIONS:
        return {**v, "status": REFUSED, "reason_code": "late_listing",
                "reason": f"the listing starts at the primary on {boundary.date()}, {lag} sessions after its coverage "
                          f"start {cov_start}: a real later listing / spin-off / merger - never backfilled"}
    if len(primary) < OVERLAP_BARS:
        return {**v, "status": UNAVAILABLE, "reason": f"only {len(primary)} primary bars after the boundary (the "
                                                      f"overlap window needs {OVERLAP_BARS}); prepare again later"}
    window = primary.iloc[:OVERLAP_BARS]
    v["window"] = [boundary.date().isoformat(), window.index[-1].date().isoformat()]
    v["primary_sha256"] = frame_sha(window)
    if backfill_bars.empty:
        return {**v, "status": UNAVAILABLE, "reason": "the backfill source returned no bars (retryable)"}
    sec_w = backfill_bars[(backfill_bars.index >= boundary) & (backfill_bars.index <= window.index[-1])]
    if backfill_bars.index[-1] < window.index[-1] or len(sec_w) < MIN_OVERLAP:
        # rt6 L9: a partial answer is never a verdict on the data - retry
        return {**v, "status": UNAVAILABLE,
                "reason": f"partial answer of the backfill source: {len(sec_w)} bar(s) in the overlap window, last "
                          f"{backfill_bars.index[-1].date()} (retryable)"}
    chk = compare(window, sec_w)
    v["check"] = {k: chk[k] for k in ("overlap", "median_abs_diff", "max_abs_diff", "discrepancies", "verdict",
                                      "tolerance")} | {"worst": chk["worst"][:5]}
    pre = backfill_bars[(backfill_bars.index >= pd.Timestamp(floor, tz="UTC")) & (backfill_bars.index < boundary)]
    if pre.empty:
        return {**v, "status": REFUSED, "reason_code": "no_history", "reason": "no backfill bar before the boundary"}
    if previous_from and pre.index[0].date() > date.fromisoformat(previous_from):
        return {**v, "status": UNAVAILABLE, "reason": f"partial answer: the backfill source now starts on "
                                                      f"{pre.index[0].date()}, after {previous_from} (retryable)"}
    if chk["overlap"] < MIN_OVERLAP:
        return {**v, "status": REFUSED, "reason_code": "overlap",
                "reason": f"only {chk['overlap']} common bars in the overlap window (need {MIN_OVERLAP})"}
    if chk["verdict"] != "consistent":
        return {**v, "status": REFUSED, "reason_code": "overlap",
                "reason": f"the sources disagree in the overlap window (median |diff| {chk['median_abs_diff']:.4%}, "
                          f"{chk['discrepancies']} bar(s) above {chk['tolerance']:.1%})"}
    if boundary not in sec_w.index:
        return {**v, "status": REFUSED, "reason_code": "boundary", "reason": "the backfill source has no bar on the "
                                                                              "boundary session"}
    y_b, p_b, y_last = (float(sec_w.loc[boundary, "close"]), float(primary.loc[boundary, "close"]),
                        float(pre["close"].iloc[-1]))
    if abs(y_b / p_b - 1.0) > DISCREPANCY_TOL:
        return {**v, "status": REFUSED, "reason_code": "boundary",
                "reason": f"the boundary close differs by {y_b / p_b - 1.0:+.2%} between the sources"}
    r_src, r_spl = y_b / y_last - 1.0, p_b / y_last - 1.0
    y_o, p_o = float(sec_w.loc[boundary, "open"]), float(primary.loc[boundary, "open"])
    v["boundary_return"] = {"backfill_source": r_src, "spliced": r_spl, "diff": r_spl - r_src,
                            "previous_bar": pre.index[-1].date().isoformat(),
                            "open_diff": (p_o / y_o - 1.0) if y_o > 0 and p_o == p_o else None}
    if abs(r_spl - r_src) > BOUNDARY_RETURN_TOL:
        return {**v, "status": REFUSED, "reason_code": "continuity",
                "reason": f"the spliced boundary return {r_spl:+.2%} differs from the backfill source's own "
                          f"{r_src:+.2%} by more than {BOUNDARY_RETURN_TOL:.1%}"}
    lr = np.log(pre["close"].where(pre["close"] > 0)).diff().dropna()
    mad = float(np.median(np.abs(lr - np.median(lr)))) if len(lr) else 0.0
    jump_tol = max(BOUNDARY_JUMP_FLOOR, BOUNDARY_JUMP_SIGMA * 1.4826 * mad)
    v["boundary_return"]["jump_tolerance"] = jump_tol
    if abs(math.log1p(r_src)) > jump_tol and float(sec_w.loc[boundary, "split_ratio"]) == 1.0:
        return {**v, "status": REFUSED, "reason_code": "continuity",
                "reason": f"the backfill source itself jumps {r_src:+.2%} on the boundary session (tolerance "
                          f"{jump_tol:.1%} of log return): its series before the boundary is not continuous with the "
                          "one after it"}
    gap = int(((sessions > pre.index[-1]) & (sessions < boundary)).sum())
    if gap:
        return {**v, "status": REFUSED, "reason_code": "boundary_gap",
                "reason": f"{gap} session(s) without bars just before the boundary"}
    pre, trimmed = trim_start(pre, floor)
    if trimmed:
        v["trimmed_start"] = trimmed
    if len(pre) < MIN_BACKFILL_BARS:
        return {**v, "status": REFUSED, "reason_code": "too_short",
                "reason": f"only {len(pre)} backfill bar(s) left before the boundary (need {MIN_BACKFILL_BARS})"}
    found = identity_findings(pre, sessions)
    v["identity_checks"] = found or ["none of the heuristics found a problem (identity NOT verified by an "
                                     "independent source)"]
    if found:
        return {**v, "status": REFUSED, "reason_code": "identity", "reason": "; ".join(found)}
    return {**v, "status": SPLICE, "from": pre.index[0].date().isoformat(), "to": pre.index[-1].date().isoformat(),
            "bars": len(pre)}


def prepare_backfill(svc, asset, floor: date = FLOOR, refresh: bool = False) -> dict:
    """Prepare (or re-prepare) the backfill verdict of ``asset``. Order (rt6 M2): ingest the PRIMARY first, then
    decide whether the stored backfill bars must be downloaded again - when ``refresh``, when the previous verdict is
    STALE, or when the primary's split events / overlap window changed since the previous verdict (a REFUSED caused by
    a stale basis is therefore never permanent) - then download, evaluate and write the verdict (with the thresholds
    and the algorithm version) in the source's metadata. Network failures, empty and partial answers give UNAVAILABLE
    (retryable: nothing is recorded as covered). Returns the verdict."""
    from lmf_quant.data.calendars import calendar_span, session_schedule
    from lmf_quant.database import repositories as repo

    sources = repo.asset_sources(svc.session, asset)
    src = next((r for r in sources if r.role == ROLE), None)
    if src is None:
        raise ValidationError(f"{asset.symbol} has no backfill source.")
    prim = next((r for r in sources if r.role == "primary"), None)
    old = ((src.metadata_ or {}).get("backfill") or {}).get("verdict") or {}
    now = datetime.now(UTC).isoformat(timespec="seconds")
    base = {"rule": RULE, "algorithm": ALGORITHM, "thresholds": THRESHOLDS, "prepared_at": now,
            "provider": src.provider.code, "provider_symbol": src.provider_symbol}

    def done(v: dict) -> dict:
        v = {**base, **v}
        meta = dict(src.metadata_ or {})
        bf = dict(meta.get("backfill") or {})
        hist = [h for h in bf.get("history", []) if isinstance(h, dict)][-4:]
        if bf.get("verdict"):
            hist.append({k: bf["verdict"].get(k) for k in ("status", "reason", "prepared_at", "algorithm")})
        bf.update(verdict=v, history=hist, identity=IDENTITY_NOTE)
        meta["backfill"] = bf
        src.metadata_ = meta
        svc.session.flush()
        return v

    try:
        provider = svc.registry.get(asset.provider.code)
        cs = coverage_start(provider, svc.today)
        if cs is None:
            return done({"status": NOT_APPLICABLE, "reason": f"the primary serves daily bars from {floor}: nothing "
                                                             "to backfill"})
        svc.ensure_bars(asset, Frequency.D1, cs, svc.today)
    except (ProviderError, LMFError) as exc:
        return done({"status": UNAVAILABLE, "reason": f"primary: {type(exc).__name__}: {str(exc)[:200]}"})
    primary = svc.backfill_primary(asset, cs, svc.today)
    cal = svc.listing_calendar(asset)[0] or "XNYS"
    # B3.7 C9: the verdict reads sessions only BEFORE the primary's boundary (late-listing lag, gaps of the backfill
    # series); after the calendar's span (XSHG / XBOM: 2026-12-31, the library bound) no session is known, so the schedule
    # stops there instead of failing for a today past it - and a boundary past it is DATA NOT AVAILABLE (below)
    span = calendar_span(cal)
    hi = pd.Timestamp(svc.today) if span is None else min(pd.Timestamp(svc.today), span[1].tz_localize(None))
    sessions = session_schedule(cal, pd.Timestamp(floor), hi).index
    if sessions.tz is None:
        sessions = sessions.tz_localize("UTC")
    if span is not None and not primary.empty and primary.index[0] > span[1]:
        return done({"status": UNAVAILABLE, "coverage_start": cs.isoformat(), "floor": floor.isoformat(),
                     "reason": f"DATA NOT AVAILABLE: the primary's first bar {primary.index[0].date()} is after the last "
                               f"session the trading calendar {cal} knows ({span[1].date()}): the sessions before it "
                               "cannot be counted (prepare again after the calendar library records them)"})
    psplits = splits_sha(svc._split_events(asset, Frequency.D1.value))
    base["primary_splits_sha256"] = psplits
    if primary.empty or len(primary) < OVERLAP_BARS:
        return done(evaluate(primary, primary.iloc[0:0], cs, sessions, floor))
    window_end = primary.index[OVERLAP_BARS - 1].date()
    rebased = bool(old) and (old.get("primary_splits_sha256") not in (None, psplits)
                             or old.get("primary_sha256") not in (None, frame_sha(primary.iloc[:OVERLAP_BARS])))
    replace = bool(refresh or old.get("status") == STALE or rebased)
    if replace:
        base["refreshed"] = ("explicit" if refresh else "stale verdict" if old.get("status") == STALE
                             else "the primary was re-based since the previous verdict")
    try:
        # B4.1.0b (review H3): the stored source bars are deleted INSIDE the ingestion (``replace``: in its write, under the
        # listing's lock - also when the download fails, as before), never in this session before it (a second session would
        # wait on these uncommitted deletes, or plan on the coverage they remove)
        svc.ensure_bars(asset, Frequency.D1, floor, window_end, source=src, replace=replace)
    except (ProviderError, LMFError) as exc:
        return done({"status": UNAVAILABLE, "reason": f"backfill source: {type(exc).__name__}: {str(exc)[:200]}"})
    sec = svc.backfill_frame(asset, {"provider_id": src.provider_id}, floor, window_end)
    if sec.empty:
        # rt5 M2: an empty answer is not recorded as coverage - the next preparation downloads again
        repo.delete_source_bars(svc.session, asset.id, src.provider_id, Frequency.D1.value, src.provider.code)
        return done({"status": UNAVAILABLE, "reason": "the backfill source returned no bars (retryable)"})
    conv, how = to_primary_basis(sec, src.price_basis, prim.price_basis if prim else "provider",
                                 svc._split_events(asset, Frequency.D1.value))
    if conv is None:
        return done({"status": REFUSED, "reason_code": "basis", "reason": how})
    v = evaluate(primary, conv, cs, sessions, floor,
                 previous_from=old.get("from") if old.get("status") in (SPLICE, STALE) else None)
    if v["status"] == UNAVAILABLE:     # partial answer: not recorded as coverage either
        repo.delete_source_bars(svc.session, asset.id, src.provider_id, Frequency.D1.value, src.provider.code)
    if v["status"] == SPLICE:          # rt6 L2: hash the STORED frame the run will read, not the converted copy
        v["source_sha256"] = frame_sha(svc.backfill_frame(asset, {"provider_id": src.provider_id},
                                                          date.fromisoformat(v["from"]), window_end))
    return done({**v, "transformation": how})


def mark_stale(svc, asset, reason: str) -> bool:
    """rt5 M1 / rt6 L3, L6: after a full refresh of the primary or of the backfill source, a SPLICE verdict is marked
    STALE only if the stored bars it checked actually changed (their SHA-256). The run in progress is not affected:
    it read the verdict once and compares the SHA-256 itself."""
    from lmf_quant.database import repositories as repo

    for r in repo.asset_sources(svc.session, asset):
        v = ((r.metadata_ or {}).get("backfill") or {}).get("verdict")
        if r.role != ROLE or not v or v.get("status") != SPLICE:
            continue
        w0, w1 = (date.fromisoformat(x) for x in v["window"])
        src_now = svc.backfill_frame(asset, {"provider_id": r.provider_id}, date.fromisoformat(v["from"]), w1)
        if (frame_sha(src_now) == v.get("source_sha256")
                and frame_sha(svc.backfill_primary(asset, w0, w1)) == v.get("primary_sha256")):
            return False
        meta = dict(r.metadata_)
        meta["backfill"] = {**meta["backfill"], "verdict": {**v, "status": STALE, "reason": reason}}
        r.metadata_ = meta
        return True
    return False


def splice(primary: pd.DataFrame, pre: pd.DataFrame) -> pd.DataFrame:
    """``pre`` (backfill bars strictly before the boundary, primary basis) followed by ``primary``; nothing is
    interleaved. Volume before the boundary is NaN (DATA NOT AVAILABLE: another basis), ``adj_close`` / bid / ask
    empty; dividends and split events are the backfill source's (same listing, same basis)."""
    cols = list(primary.columns) if len(primary.columns) else list(pre.columns)
    fill = pre.reindex(columns=cols).copy()
    fill["dividends"] = fill["dividends"].fillna(0.0)
    fill["split_ratio"] = fill["split_ratio"].fillna(1.0)
    for c in ("volume", "adj_close", "bid", "ask"):
        if c in fill.columns:
            fill[c] = np.nan
    if primary.empty:
        return fill
    if len(fill) and fill.index[-1] >= primary.index[0]:
        raise ValueError("backfill bars must end before the primary's first bar")
    return pd.concat([fill, primary])


def pending(session, statuses: tuple[str, ...] = (UNAVAILABLE, STALE)) -> list[int]:
    """Listing ids whose backfill source has no verdict yet, one in ``statuses`` (retryable) or one prepared by
    another algorithm version: what a resumable preparation run still has to do."""
    from sqlalchemy import select

    from lmf_quant.database.models import AssetSource

    out = []
    for r in session.scalars(select(AssetSource).where(AssetSource.role == ROLE).order_by(AssetSource.asset_id)):
        v = ((r.metadata_ or {}).get("backfill") or {}).get("verdict")
        if not v or v.get("status") in statuses or v.get("algorithm") != ALGORITHM:
            out.append(r.asset_id)
    return out


def fix_metadata(session) -> int:
    """Idempotent: the ``identity`` note of every backfill source states what is (and is not) verified (rt6 L8)."""
    from sqlalchemy import select

    from lmf_quant.database.models import AssetSource

    n = 0
    for r in session.scalars(select(AssetSource).where(AssetSource.role == ROLE)):
        bf = dict((r.metadata_ or {}).get("backfill") or {})
        if bf.get("identity") != IDENTITY_NOTE:
            bf["identity"] = IDENTITY_NOTE
            r.metadata_ = {**(r.metadata_ or {}), "backfill": bf}
            n += 1
    session.flush()
    return n


def main(argv: list[str] | None = None) -> int:
    """CLI: ``prepare [SYMBOL...]`` (pending listings, or the named ones; one transaction per listing, sequential,
    resumable), ``pending`` (list), ``fix-metadata``. Prints one JSON line per listing."""
    import argparse
    import json

    from sqlalchemy import select

    from lmf_quant.data.registry import default_registry
    from lmf_quant.data.service import MarketDataService
    from lmf_quant.database.models import Asset
    from lmf_quant.database.session import _session_factory

    ap = argparse.ArgumentParser(prog="python -m lmf_quant.data.backfill")
    ap.add_argument("command", choices=["prepare", "pending", "fix-metadata"])
    ap.add_argument("symbols", nargs="*")
    ap.add_argument("--refresh", action="store_true", help="download the backfill source again")
    args = ap.parse_args(argv)
    factory = _session_factory()
    with factory() as s:
        if args.command == "fix-metadata":
            print(json.dumps({"updated": fix_metadata(s)}))
            s.commit()
            return 0
        if args.symbols:
            ids = [i for i in (s.scalar(select(Asset.id).where(Asset.symbol == x.upper())) for x in args.symbols) if i]
        else:
            ids = pending(s)
        if args.command == "pending":
            print(json.dumps({"pending": [s.get(Asset, i).symbol for i in ids]}))
            return 0
    registry = default_registry()          # one registry: the provider rate limiters are shared across listings
    for aid in ids:
        with factory() as s:
            a = s.get(Asset, aid)
            try:
                v = prepare_backfill(MarketDataService(s, registry), a, refresh=args.refresh)
                s.commit()
                print(json.dumps({"symbol": a.symbol, "status": v["status"], "reason_code": v.get("reason_code"),
                                  "reason": (v.get("reason") or "")[:200], "from": v.get("from"),
                                  "trimmed": bool(v.get("trimmed_start")), "boundary": v.get("boundary")}),
                      flush=True)
            except Exception as exc:  # noqa: BLE001 - reported, the next listing goes on (resumable)
                s.rollback()
                print(json.dumps({"symbol": a.symbol, "status": "ERROR",
                                  "reason": f"{type(exc).__name__}: {str(exc)[:200]}"}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
