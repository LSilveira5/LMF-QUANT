"""Human-reviewed corporate-action records (B3.6, decision of the user 2026-10-18).

Why this exists
---------------
The Alpaca corporate-actions dataset sometimes reports ONE cash distribution twice under two action ids (B3.6.2 H2:
``possible_duplicate`` / ``same_terms_other_payment`` in the ledger). The bars applied every copy, so a dividend was
counted twice on 17 bars of 11 listings plus QQQ 2022-09-19 and XEL 2024-06-14. Two copies of the same amount on the
same dates can also be two REAL distributions (Ford 2025-02-18: 0.15 regular + 0.15 supplemental), and the source's
fields alone do not always tell them apart. Each case was therefore classified ONCE, with evidence, and recorded here:

* ``duplicate``  - one distribution reported twice; the copy described by ``not_applied`` is NOT applied to the bars
  (``providers.alpaca.apply_reviews``) and is flagged ``reviewed_duplicate`` in the ledger (it stays stored: the
  ledger is append-only and the two copies are compared, never merged - I4); the other copy is ``reviewed_kept``;
* ``legitimate`` - two real distributions; both copies are applied (as before) and flagged ``reviewed_legitimate``
  (no ``possible_duplicate`` warning any more).

Cases WITHOUT conclusive evidence are NOT here: they keep the generic flag, the bars keep both copies and every run
warns ``possible_duplicate_corporate_action`` (human review). This table is part of the Alpaca dataset basis
(``providers.alpaca.ACTIONS_BASIS``): changing it changes stored bars, so its SHA-256 is pinned by a test and a new
version needs a new basis token (a full, lineage-recorded refresh of every Alpaca listing - never an in-place edit).

Matching is by CONTENT, never by Alpaca id alone (the ids are kept as evidence): the review applies to a download only
when the listing's answer has EXACTLY the reviewed pair (two cash dividends with the reviewed ex-date and rate) and
exactly one of them matches ``not_applied``; anything else (the source changed its answer) applies nothing - both
copies stay in the bars and the ledger keeps the generic flag, so the warning comes back instead of a silent guess.

Evidence register (2026-10-18; Yahoo = ``YahooFinanceProvider.fetch_bars`` read in memory, not stored; Yahoo amounts
are in today's shares and were brought back to the ex-date share with Yahoo's own later split factors; Alpaca fields
from the live ledger rows):
* cusip_change (APA, BG, FRT, GE, HACK, LIN, MRVL, STX, TPL): the two copies have the same ex / record / payable /
  process date and rate but the issuer's two CUSIPs (old and new security identifier of one listing: Alpaca itself
  dates the change for BG 2023-11-01, FRT 2022-01-01, GE 2021-08-02, HACK 2024-01-29, LIN 2023-03-01); Yahoo has ONE
  amount equal to a single copy in every case. Not applied: the copy under the CUSIP the listing did NOT carry on the
  ex-date (the re-emission); for APA, MRVL, STX and TPL the change date is not in Alpaca's records - the copy under the
  later CUSIP is the one not applied (immaterial to the amount: both copies carry the same rate).
* other_payment_date (QQQ, XEL): same CUSIP, ex / record date and rate, two payable dates; Yahoo has ONE amount; the
  listing's other quarters pay on a regular pattern (QQQ: end of the following month, 2022-10-31 here; XEL: ~20th of the
  following month, 2024-07-22 here): the copy off the pattern is not applied.
* special_flag (TDG, F): same CUSIP and every date and rate, only ``special`` differs. TDG 2025-09-02: Yahoo 90.0 =
  one copy -> duplicate (decision of the user 2026-10-18; the special copy is kept: TransDigm declared the 90.0 as a
  special dividend - NOT VERIFIED here, immaterial to the amount). F 2025-02-18: Yahoo 0.30 = both copies -> legitimate
  (regular 0.15 + supplemental 0.15; decision of the user 2026-10-18).
Known exception (audit 2026-10-19 LOW-1, documented, NOT corrected): APA-2021-04-21 does not follow its own rule - the
ex-date is after the APA Corp holding reorganization (2021-03-01, public record, not dated in Alpaca's data), so
03743Q108 WAS the listing's CUSIP that day and the copy not applied is the right-CUSIP one (the kept copy is under
Apache's 037411105). Both copies carry 0.025 with the same dates: no numeric effect; the table and its SHA-256 are left
unchanged on purpose (a new version would force another full Alpaca refresh for no change).
Not decided (human review, kept as is): XLF 2016-03-18 (three copies of 0.122995; Yahoo 0.10 per ex-date share: matches
neither one nor three copies; no Alpaca bar - iex history starts 2020-07-27).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field

DUPLICATE, LEGITIMATE = "duplicate", "legitimate"
REVIEW_TABLE = "alpaca_dividend_reviews_v1"
DECIDED_ON = "2026-10-18"
_AGENT = ("data agent under the decision of the user 2026-10-18 (fix the cases with conclusive evidence; comparison "
          "with Yahoo, never a merge)")
_USER = "user 2026-10-18"


@dataclass(frozen=True)
class DividendReview:
    """One reviewed pair of cash-dividend copies of one listing (module notes)."""

    review_id: str
    provider: str
    symbol: str                      # the provider symbol the copies were reported for
    ex_date: str
    rate: float
    verdict: str                     # DUPLICATE | LEGITIMATE
    pattern: str                     # cusip_change | other_payment_date | special_flag
    evidence: str
    decided_by: str
    not_applied: dict = field(default_factory=dict)   # DUPLICATE: fields that select the copy NOT applied
    alpaca_ids: tuple[str, ...] = ()                   # evidence only (matching is by content)


def _cusip(sym, ex, rate, drop, ids, yahoo, why):
    return DividendReview(f"{sym}-{ex}", "alpaca", sym, ex, rate, DUPLICATE, "cusip_change",
                          f"two Alpaca ids, same ex / record / payable / process date and rate {rate:g} under the "
                          f"issuer's two CUSIPs; Yahoo {yahoo} = one copy; {why}", _AGENT, {"cusip": drop}, ids)


REVIEWS: tuple[DividendReview, ...] = (
    _cusip("APA", "2021-01-21", 0.025, "03743Q108", ("19ad5d7c-14ac-4f0c-900f-5b14c95cf75d",
           "e0d5f90c-787c-48aa-b7ff-a8d22f5a0589"), "0.025", "not applied: the later CUSIP 03743Q108 (APA Corp)"),
    _cusip("APA", "2021-04-21", 0.025, "03743Q108", ("68b196ba-3714-4d78-8855-ac9da8c514ac",
           "c089ef61-4019-43e2-b99e-0a5d20895049"), "0.025", "not applied: the later CUSIP 03743Q108 (APA Corp)"),
    _cusip("BG", "2023-02-15", 0.625, "H11356104", ("a8da2ba6-60bf-4806-87a3-c5048889ff34",
           "e246252f-9175-48bb-8122-9dd2c1397444"), "0.625", "CUSIP change G16962105 -> H11356104 dated 2023-11-01 "
           "by Alpaca: H11356104 not applied"),
    _cusip("BG", "2023-08-17", 0.6625, "H11356104", ("7f261b80-4e44-4ecd-b713-30a8414f4651",
           "fb6f2bcb-5195-4e8e-90a6-dabb8a985afe"), "0.663", "CUSIP change G16962105 -> H11356104 dated 2023-11-01 "
           "by Alpaca: H11356104 not applied"),
    *(_cusip("FRT", ex, rate, "313745101", ids, f"{rate:g}", "reorganization 313747206 -> 313745101 dated "
             "2022-01-01 by Alpaca: 313745101 not applied") for ex, rate, ids in (
        ("2020-12-31", 1.06, ("2d8749e1-1418-4eaa-b372-533659619630", "94795066-229c-4350-ba2e-2240e24427c5")),
        ("2021-03-15", 1.06, ("0881240e-f044-429d-9902-4385e1c679ff", "6176b68f-c70f-4d40-9ebe-1266aeecf1e5")),
        ("2021-06-21", 1.06, ("3aefe18e-7a64-4aa1-9ff9-0c7ae324bb75", "7f8ca688-8b25-407a-9db6-004cd66151a1")),
        ("2021-09-21", 1.07, ("934c6807-89bf-4b0c-a51e-bc82300945f5", "fabf6851-a30c-4750-9253-e8c1aa078473")),
        ("2021-12-31", 1.07, ("279d39f3-4ab7-455b-b639-62fa94d6786d", "9f5878ca-f069-4c84-b820-7d80e44acf26")))),
    _cusip("GE", "2021-06-25", 0.01, "369604301", ("7c01dc24-13ea-4091-a9d0-cd9b472ca76c",
           "aa385e97-f373-40b6-b286-ce499d61b977"), "0.049841 x 0.200637 (its later 1:8 and spin-off factors) = 0.01",
           "CUSIP change 369604103 -> 369604301 dated 2021-08-02 (1:8 reverse split) by Alpaca: 369604301 not applied"),
    *(_cusip("HACK", ex, rate, "032108664", ids, y, "CUSIP change 26924G201 -> 032108664 dated 2024-01-29 by "
             "Alpaca: 032108664 not applied") for ex, rate, y, ids in (
        ("2023-06-21", 0.03, "0.03", ("27c8b57c-6488-4ffe-8cdc-3733f3cb9291", "55ebfc3e-ac13-4d58-88cf-6c0f24792469")),
        ("2023-09-20", 0.01, "0.01", ("895e0ab6-a428-4fd5-a89f-1b1fb05eaaab", "c3d819dc-66c8-4c3a-85a4-ce13272db010")),
        ("2023-12-27", 0.0835944, "0.084", ("21e18f2f-e4fd-48fd-8996-e3223ef990c9",
                                            "2ff85260-88f7-45d6-b576-921c3476a9a9")))),
    _cusip("LIN", "2023-03-13", 1.275, "G5494J103", ("27dbe90c-ac90-48cf-8617-f3dd553ef85a",
           "aea26e13-6bdd-420f-a819-3d5e9f76db16"), "1.275", "reorganization G5494J103 -> G54950103 dated 2023-03-01 "
           "by Alpaca (before the ex-date): the old G5494J103 not applied"),
    _cusip("MRVL", "2021-04-08", 0.06, "573874104", ("7151c099-926f-4b23-a593-a7f1fee80aed",
           "ca889417-b74a-4464-9340-51dab337123d"), "0.06", "G5876H105 is still the acquirer CUSIP of Alpaca's "
           "2021-04-20 merger: the later 573874104 not applied"),
    _cusip("STX", "2021-05-11", 0.67, "G7997R103", ("41b127bb-bd78-4967-9996-e4f2158e86c3",
           "d08ea098-e6bd-4775-9bb6-abda5545428d"), "0.67", "not applied: the later CUSIP G7997R103 (Alpaca's 2025 "
           "merger record)"),
    _cusip("TPL", "2020-12-10", 10.0, "88262P102", ("3a7062c5-bedc-4dd0-a218-d177359d0664",
           "ab71eb9f-3323-46a2-9650-43c15fc8d794"), "1.111111 x 9 (its later 3:1 splits 2024-03-27, 2025-12-23) = 10",
           "not applied: the later CUSIP 88262P102 (Alpaca's 2024 / 2025 split records)"),
    DividendReview("QQQ-2022-09-19", "alpaca", "QQQ", "2022-09-19", 0.51856, DUPLICATE, "other_payment_date",
                   "same CUSIP 46090E103, ex / record date and rate, payable 2022-09-23 and 2022-10-31; Yahoo 0.519 = "
                   "one copy; QQQ's other quarters pay at the end of the following month (2022-10-31): the "
                   "2022-09-23 copy is not applied", _AGENT, {"payable_date": "2022-09-23"},
                   ("1966d92d-c3ae-4da1-8daa-483789298533", "d0409c14-2b32-4cdb-9d5d-57a8a9a0818f")),
    DividendReview("XEL-2024-06-14", "alpaca", "XEL", "2024-06-14", 0.5475, DUPLICATE, "other_payment_date",
                   "same CUSIP 98389B100, ex / record date and rate, payable 2024-06-20 and 2024-07-22; Yahoo 0.548 = "
                   "one copy; XEL's other quarters pay around the 20th of the following month (2024-07-22): the "
                   "2024-06-20 copy is not applied", _AGENT, {"payable_date": "2024-06-20"},
                   ("a789bd9f-2a40-4c63-b8d1-233900c325eb", "fbeda605-1cd1-48ba-ad66-4e2b0d6d9cb7")),
    DividendReview("TDG-2025-09-02", "alpaca", "TDG", "2025-09-02", 90.0, DUPLICATE, "special_flag",
                   "same CUSIP 893641100 and every date and rate, only `special` differs; Yahoo 90.0 = one copy: one "
                   "distribution; the copy with special=false is not applied", _USER, {"special": False},
                   ("e86d8488-e01b-46c8-9ad7-d1c40997c83a", "f9d7d660-bfba-4668-a5d4-9086fa9aefe9")),
    DividendReview("F-2025-02-18", "alpaca", "F", "2025-02-18", 0.15, LEGITIMATE, "special_flag",
                   "same CUSIP 345370860 and every date and rate, only `special` differs; Yahoo 0.30 = both copies: "
                   "regular 0.15 + supplemental 0.15, two real distributions", _USER, {},
                   ("70638c53-d35b-4195-b4f1-1793018526a9", "fdc9aab7-f66a-4dea-9bb5-a13beacfc271")),
)


def table_sha256(reviews: tuple[DividendReview, ...] = REVIEWS) -> str:
    """SHA-256 of the canonical table (pinned by a test: a change needs a new table and basis version)."""
    rows = [asdict(r) for r in sorted(reviews, key=lambda r: r.review_id)]
    return hashlib.sha256(json.dumps({"table": REVIEW_TABLE, "rows": rows}, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def _day(v) -> str | None:
    return None if v in (None, "") else str(v)[:10]


def _same_rate(a, b: float) -> bool:
    try:
        return abs(float(a) - b) <= 1e-9 * max(1.0, abs(b))
    except (TypeError, ValueError):
        return False


def _selects(item: dict, selector: dict) -> bool:
    for k, v in selector.items():
        got = item.get(k)
        if k.endswith("_date"):
            got = _day(got)
        elif isinstance(v, bool):
            got = bool(got)
        if got != v:
            return False
    return True


def match(provider: str, symbol: str, items: list[dict]) -> list[tuple[DividendReview, list[dict], dict | None]]:
    """The reviews that APPLY to one listing's cash-dividend items as the source answered them (Alpaca field names:
    ``ex_date``, ``rate``, ``cusip``, ``special``, ``payable_date``): [(review, the reviewed pair, the copy NOT applied
    or None for a legitimate pair)]. A review applies only when the answer holds exactly the reviewed pair and, for a
    duplicate, exactly one copy matches ``not_applied`` (module notes)."""
    sym = (symbol or "").upper()
    out = []
    for rv in REVIEWS:
        if rv.provider != provider or rv.symbol != sym:
            continue
        pair = [it for it in items if _day(it.get("ex_date")) == rv.ex_date and _same_rate(it.get("rate"), rv.rate)]
        if len(pair) != 2:
            continue
        if rv.verdict == LEGITIMATE:
            out.append((rv, pair, None))
            continue
        drop = [it for it in pair if _selects(it, rv.not_applied)]
        if len(drop) == 1:
            out.append((rv, pair, drop[0]))
    return out


def unmatched(provider: str, symbol: str, items: list[dict]) -> list[DividendReview]:
    """Reviews of this listing whose ex-date the answer covers but which did NOT apply (the source changed): reported
    in the lineage, nothing is dropped."""
    sym = (symbol or "").upper()
    hit = {rv.review_id for rv, _, _ in match(provider, sym, items)}
    days = {_day(it.get("ex_date")) for it in items}
    return [rv for rv in REVIEWS if rv.provider == provider and rv.symbol == sym and rv.review_id not in hit
            and rv.ex_date in days]


def flag_for(rv: DividendReview, not_applied: bool, twin_key: str) -> dict:
    """The ledger flag of one reviewed copy (``corporate_actions.validate``): ``reviewed_duplicate`` (the copy NOT
    applied), ``reviewed_kept`` (its twin) or ``reviewed_legitimate``; ``of`` = the other copy's event key."""
    if rv.verdict == LEGITIMATE:
        code = "reviewed_legitimate"
    else:
        code = "reviewed_duplicate" if not_applied else "reviewed_kept"
    return {"code": code, "of": twin_key, "review": rv.review_id, "review_table": REVIEW_TABLE,
            "verdict": rv.verdict, "pattern": rv.pattern, "decided_by": rv.decided_by, "decided_on": DECIDED_ON,
            "detail": rv.evidence}
