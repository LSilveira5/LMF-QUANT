"""Versioned execution rules of a run (engine 0.8.0, decision 2026-10-15).

An EXECUTION parameter like the availability rule (``data.availability``): never a ``BacktestConfig`` field (the
config hash does not depend on it). Recorded in ``data_snapshot.execution_rules`` and - when it is not the legacy
version - in the dataset snapshot as the hashed item ``methodology:execution_rules``.

Resolution (``BacktestRunner.resolve_execution_rules``): a snapshot replay -> the version recorded in the snapshot
(absent -> ``rules_v0``); else the explicit parameter (reruns: the original's, absent -> ``rules_v0``; paper accounts:
the one fixed in their ``account_created`` event, absent -> ``rules_v0``); else the version a recording already
recorded (later cells of a study); else ``rules_v12`` (new runs, engine 0.18.0; rules_v11 in engine 0.17.0; rules_v10 in engine 0.16.x; rules_v9 in engine 0.15.2; rules_v8 in engine 0.15.0 / 0.15.1; rules_v7 in engine 0.14.x; rules_v6 in engine 0.13.x; rules_v5 in engine 0.12.x; rules_v4 in 0.11.x; rules_v3 in 0.10.x, rules_v2 in 0.9.x).

Versions
--------
``rules_v0`` (every run of engine <= 0.7.0, kept for reruns / replays / existing paper accounts):
* late_entry ``cash_v0`` - see ``backtest.late_entry``;
* whole_shares ``local_price_v0`` - DEFECT kept only to reproduce old runs: with ``fractional_shares=False`` the
  whole-share rounding of a listing in a currency other than the portfolio's divided the target value (portfolio
  currency) by the traded price in the LISTING currency (``share_scale`` was the base-currency adjusted close over
  the local traded close). A KRW listing in BRL rounded to blocks of ~270 shares (0 orders when the pre-split price
  exceeded the target value); a USD listing in BRL rounded to 1/5 share. Same-currency listings are unaffected.
  Reruns under it warn ``legacy_whole_share_rounding``.

``rules_v1`` (runs of engine 0.8.0, kept for their reruns / replays / paper accounts):
* late_entry ``renormalize_v1`` - see ``backtest.late_entry``;
* whole_shares ``base_price_v1`` - the share count is computed with price and cash in the SAME currency: the traded
  price converted to the portfolio currency (``share_scale`` = local adjusted close / local traded close, the price
  adjustment factor only);
* history_backfill ``none_v0`` - an asset served from a later date by its primary provider enters late.

``rules_v2`` (new runs since engine 0.9.0, decision 2026-10-16):
* late_entry ``renormalize_v1`` and whole_shares ``base_price_v1`` as in rules_v1;
* history_backfill ``source_backfill_v1``: when the SAME listing has a source with role ``backfill``
  (``asset_sources``) whose verdict, PREPARED once per listing (``data.backfill.prepare_backfill``), is SPLICE, the bars
  before the primary's first bar (the boundary) come from that source's STORED bars - the run reads the verdict and
  the bars, never downloads or decides, so the past is the same for every start / end (a window ending before the
  boundary included), walk-forward fold and paper step. Volume before the boundary is DATA NOT AVAILABLE. Stable
  warnings ``source_backfill`` / ``source_backfill_survivorship`` (spliced), ``source_backfill_refused`` /
  ``source_backfill_stale`` / ``source_backfill_unavailable`` (not spliced: the asset enters late as under rules_v1),
  ``backfill_volume_unavailable`` (volume criteria); the record in ``data_snapshot.assets[].backfill``; the verdict is
  recorded in the dataset snapshot (``backfill:<listing>``) and the backfill provider counts in the data tier (Yahoo ->
  EXPLORATORY). Runs whose assets have no backfill source give the same numbers as rules_v1.

``rules_v3`` (new runs since engine 0.10.0, decision of the user 2026-10-16): rules_v2 + ``suspension_bars``
``xtai_xkrx_v1`` - the trading-SUSPENSION fillers of the calendars XTAI and XKRX (a bar of a real session with zero volume
and open = high = low = close: the provider repeats the last price, nothing traded) are WITHHELD when the run loads bars
(``calendars.withhold_suspension_bars``), with the quality alert ``... trading-SUSPENSION fillers ... WITHHELD`` in the
run's ``data_quality`` warnings; the stored rows are untouched and nothing is filled. The rule reaches the data layer as an
EXPLICIT argument (``MarketDataService.get_bars(..., suspension_calendars=...)``, ``suspension_calendars(version)``); there
is no global switch. Versions before rules_v3 keep ``xtai_v0`` (XTAI only - the Taiwanese rule is calendar-level; B3.7: ONE
Taiwanese rules_v2 run predates it and resolves to ``RULES_V2_NO_SUSPENSION``, see "Recorded meanings restored"): a rerun
of a rules_v2 run with XKRX listings, a snapshot replay and an existing paper account read exactly the bars they always
did (Korean runs recorded before 0.10.0 do not change). Runs without XKRX listings give the same numbers as rules_v2.

``rules_v4`` (new runs since engine 0.11.0, 2026-10-16): rules_v3 + ``closures`` ``evidenced_v1`` - the days in
``calendars.EVIDENCED_CLOSURES`` (CONFIRMED closures the exchange_calendars library lists as sessions: XTAI 2022-02-04,
2023-01-18, 2024-10-31, 2026-07-10; XKRX 2026-06-03, 2026-07-17; evidence table in docs/B3.5.6_TAIWAN_SOURCE_GATE.md
section 13) are NOT sessions of the run (table ``evidenced_v1``): expected sessions / missing-session counts, the session schedule behind the bar
instants (weekly and monthly opens, intraday caps) and the non-session bar rule (a provider bar on such a day is withheld
and reported) all use the calendar without them. The set of calendars reaches the data layer as an EXPLICIT argument
(``closures=``), never as a global switch, so reruns of runs recorded under rules_v3 and older, snapshot replays and
existing paper accounts keep the library calendar bit for bit: their recorded ``missing_sessions`` (quality) would
otherwise differ for every Taiwanese / Korean run whose window contains a closure. Runs with no XTAI / XKRX listing give
the same numbers as rules_v3.

``rules_v5`` (new runs since engine 0.12.0, 2026-10-16; audit rt8 M1): rules_v4 + ``suspension_bars`` ``xtai_xkrx_xbom_v2`` (the
suspension fillers of XBOM too) + ``closures`` ``evidenced_v2`` = the overlay table ``evidenced_v2``: the closures of v1 AND, for the
XBOM calendar (NSE / BSE listings, B3.5.7), the EVIDENCED SPECIAL SESSIONS (``calendars.EVIDENCED_SPECIAL_SESSIONS``: Muhurat,
budget Sunday, DR-test Saturdays), which are sessions of the run with their own hours. The overlay tables are VERSIONED and
IMMUTABLE (``calendars.OVERLAY_TABLES``, SHA-256 in ``calendars.OVERLAY_SHA256`` pinned by a test); the record of a rules_v5 run
carries ``closures_sha256``, and a rerun / replay / paper account reads the table of the version it recorded. Rules_v3 and older
are exactly what they were (no XBOM anywhere); the in-place extension tried earlier on 2026-10-16 was reverted for them, and its
rules_v4 RECORD is unchanged (``evidenced_v1``, no hash) - but rules_v4 RUNS the XBOM calendar as its only record did (B3.7,
"Recorded meanings restored" below). A new date (Muhurat 2026, 2015-11-11, 2016-10-30, the 2013 Muharram correction...) is a NEW table
version and a NEW rules version, only for runs created afterwards.

``rules_v6`` (new runs since engine 0.13.0, 2026-10-17; B3.5.2 Europe, Yahoo as the explicit exploratory source): rules_v5 +
``suspension_bars`` ``xtai_xkrx_xbom_eu_v3`` + ``closures`` ``evidenced_v3``. The sixteen European calendars (``calendars.EUROPE_CALENDARS``:
XLON XPAR XAMS XBRU XLIS XDUB XETR XFRA XSWX XMIL XMAD XSTO XHEL XCSE XOSL XWBO) join both withholding rules, FOR NEW RUNS ONLY:
(a) a provider bar on a library NON-session of such a calendar is withheld (``OverlayTable.non_session`` of the table ``evidenced_v3``;
Yahoo carries zero-volume holiday fillers on 24 / 25 / 26 / 31 December, Easter and so on), and (b) a suspension filler is withheld
- but on these calendars a filler is a flat zero-volume bar whose close ALSO repeats the previous bar's (``SUSPENSION_STALE_ONLY``): the
1990s histories of NESN.SW, GSK.L, HSBA.L, VOD.L, AZN.L and G.MI are CLOSE-ONLY real prices (open = high = low = close, volume 0, the
close moving), which the XTAI / XKRX / XBOM definition would have deleted. ``evidenced_v3`` has the content of ``evidenced_v2`` (no
European closure is confirmed: the candidates are in ``CALENDAR_DEFECT_WATCH``), its own SHA-256 (``closures_sha256``) and the new
withheld set. Audit rt9 (adjusted in place: rules_v6 was not public): CLOSE-ONLY stretches (``calendars.close_only_mask``) have open / high / low
= NaN and an unknown volume, their unchanged closes are kept, a ``next_open`` run across them is a grave error ``close_only_history``, bars
WITH volume on non-sessions inside the low-confidence span are kept and reported, and the grave-data gate ``spliced_series`` applies to all
rules. rules_v5 and older keep ``evidenced_v2`` / ``evidenced_v1`` and read the bars of the European listings exactly as they
did (the live database held no run, snapshot or paper account with a European listing when this was written, 2026-10-17: the
rule is versioned anyway, so that no other database changes what its recorded runs mean). Runs without European listings give
the same numbers as rules_v5.

``rules_v7`` (new runs since engine 0.14.0, 2026-10-21; B3.6.5 + the consumption of the B3.6.4 knowledge layer): rules_v6 +
``corporate_actions`` ``ledger_v1`` + ``event_knowledge`` ``knowledge_v2`` revision ``3`` (``event_knowledge_revision``: the
knowledge RULE label and its exact revision, ``detail.rule_revision``, whose rows the run accepts; rows of another label or
revision fall back to the ex bar - a later revision of the rule is a NEW rules version, never a silent change of v7 runs). Accounting (``backtest.corporate_events``, engine 0.14.0): (a) a cash
dividend (``price_adjustment = cash_income``) is ACCRUED on the ex bar and paid on its PAYMENT date when the ledger of the bars'
provider gives one (income receivable inside equity; a short owes it from the ex bar and pays on the payment date; a payment
after the run's end stays a pending receivable, reported in ``data_snapshot.income.pending_receivables``); without a payment
date the cash moves on the ex bar as before, warning ``dividend_payment_date_missing``; (b) a ledger cash dividend of the bars'
provider stated in ANOTHER currency than the listing's and absent from the bars is converted at the fixing known at the ex
bar's close (warning ``event_currency_converted``; no fixing = DATA NOT AVAILABLE); (c) a stock dividend the provider's prices
do NOT carry (rule per provider, ``corporate_events.QUANTITY_EVENT_PROVIDERS``: Alpaca only; never Yahoo / Tencent / Sina / CSV /
COTAHIST, invariant I1) multiplies the position on its ex bar, only with a ledger factor, no split on that bar and a price
drop consistent with the factor; (d) with whole shares, the fraction a split-like event CREATES (whole shares before x its
ratio; a total-return reinvestment fraction is never sold) is paid in cash at the ex bar's open; (e) a delisted listing whose
ledger has an IMPLEMENTED cash merger (acquiree side) effective on / just after its last bar is redeemed at the merger's cash
per share instead of the last price, a receivable until its payable date (stock-and-cash: cash + ratio x the acquirer's close
when the acquirer is an asset of the run, else the last price and a warning; spin-offs stay unsupported). Decisions:
the trailing dividend criteria (universe / factor ``dividend_yield``, valuation ``dividend_yield``) count an event from the
later of its ex bar and the first bar at / after its ``usable_from`` (``data.event_knowledge.visible``; accepted bases
``cvm_ipe_decision_filing`` and ``provider_announcement`` by default, the CVM IPE text tier only by opt-in -
``BacktestConfig.event_knowledge_bases``), the knowledge frame consumed being recorded in the dataset snapshot
(``corporate_action_knowledge:<listing>``, format 8). Runs without dividends, splits or mergers in the period (or with
fractional shares and total return) give the same numbers as rules_v6; rules_v6 and older (reruns, replays, existing paper
accounts) are unchanged.

``rules_v8`` (new runs since engine 0.15.0, decision of the user 2026-10-24; B3.6.6): rules_v7 + ``br_event_values``
``br_values_v3`` - the reconciled Brazilian event VALUES (Yahoo events of the listing reconciled with the COTAHIST ESPECI
markers, ``data.br_event_reconciliation``, rule pinned as ``br_reconciliation_rule`` = ``br_reconcile_v4``; the dispute
table ``br_event_disputes_v1`` pinned by its SHA-256 ``br_disputes_sha256``; the policy table of
``backtest.br_events.POLICY`` pinned by ``br_policy_sha256``; JCP withholding ``br_jcp_withholding`` 15%) are applied to
the RAW B3 COTAHIST bars of a run (a COTAHIST primary or a ``<SYM>.B3`` alias; never to bars that already carry events -
Yahoo ``.SA`` - invariant I1): cash dividends (JCP NET of the 15% IRRF, dividends gross, an indeterminate EDJ treated as
JCP) on the ex-date bar (the COTAHIST marker's bar for a date shift), splits / bonus shares with price evidence as
quantity / scale steps on their ex bar (the raw bars become canonical provider-basis bars, ``br_events.canonical_bars``).
Disputed, date-only, contradicted and unverified-split rows are NOT applied (warning). The rows are read at the run's
event instant (the knowledge instant, recorded); decisions see each value from the later of its bar and its knowledge
row's ``usable_from``. Runs without raw COTAHIST listings (or without reconciliation rows for them) give the same numbers
as rules_v7; rules_v7 and older (reruns, replays, existing paper accounts) are unchanged. Details:
``backtest.br_events`` and docs/BACKTEST_METHODOLOGY.md.

``rules_v9`` (new runs since engine 0.15.2, 2026-10-31; B3.7 condition C9): rules_v8 + the PINNED calendar library
(``data.calendar_pin``): the record carries ``calendar_pin`` (``xc_4.13.2``), ``calendar_library`` (``exchange_calendars
4.13.2``), ``calendar_sessions_through`` (the horizon, 2027-12-31) and ``calendar_sessions_sha256`` (one hash over the
per-calendar schedule hashes of the 26 exchange calendars). NO number changes: every rule of rules_v8 is unchanged and a
rules_v9 run gives the numbers of a rules_v8 run. What changes is that a future library upgrade can no longer change a
rules_v9 run silently: a record whose pin is not this code's is refused (``version_of_record``), a run with another library
installed refuses to record the pin (``record``), and the test gate (tests/unit/test_calendar_pin.py) fails when the
installed library leaves the pin in version or in any session / hour of the horizon. rules_v0 .. rules_v8 records stay
byte-identical (their meaning is the 4.13.2 calendar: the only version ever locked in backend/uv.lock); the same gate
protects them. A pin that changes is a NEW rules version, never in place.

``rules_v10`` (new runs since engine 0.16.0, 2026-11-04; B4 phase 0 F0.3): rules_v9 + ``attribute_pit`` ``available_at_v1`` +
``universe_delisted`` ``excluded_after_v1`` (docs/B4.0_PHASE0_PIT_POLICY.md):
(a) a universe criterion, factor score or group that reads an imported attribute reads the append-only ledger
``asset_attribute_versions`` through ``data.attribute_pit``: a value is used at a decision (close of t, executed at T+1) only
when it was known then - ``available_at`` of an EVIDENCED row, else ``imported_at``, the only instant the platform proves;
a later correction changes the past only from its own instant. A row without verifiable availability that a selection of the run
would use and that arrived more than one bar after it STOPS a new run (``DataQualityError`` type ``attributes_not_pit``) unless
``attributes_pit_override``, its own permission (``data_quality_override`` does not release it, nor the reverse; a stop lists
both blocks); with it, and on a reproduction or replay, exactly the versions listed are read under the stated assumption with the
warning ``attributes_not_pit``, recorded in the run and in the snapshot (``attributes_pit:<hash>``, format 10). An existing paper
account reads strictly, with the warning, and never stops. The ledger is read as the platform held it at the run's knowledge
instant. rules_v0..v9 read ``asset_attributes`` as before. A value is typed by its row, and a value of the wrong type is not eligible
(``incompatible_value``, warning ``attribute_value_incompatible``).
(b) a candidate whose ``delisted_at`` is before the selection date is not selected (reason ``delisted``): up to rules_v9 a
selection less than ``stale_bars`` sessions after the last bar kept it as a member, so its share of the portfolio stayed in cash
until the next selection (the engine ignores a target on a redeemed listing). Runs without imported attributes among their
criteria and without a delisting inside ``stale_bars`` of a selection give the same numbers as rules_v9.
(c) ``asset_class_pit`` ``known_only_v1`` (decision of the user, B4.0.2): the cadastre has no history, so it is no evidence of what was
known in the past. ``asset_class`` comes only from the rows of the ledger, on the bars each is valid and known; before the first known
row, after ``valid_to`` and for a listing without rows it is unknown (``no data: asset_class``, ``not_in`` included; warning
``asset_class_unknown``), and a PATCH of the cadastre changes no selection. Only a continuous future is one by construction.
(d) ``nonfinite_inputs`` ``excluded_v1`` (B4.0.2, ``data.invalid_values``): a stored attribute of inf / -inf / NaN is no value (warning
``attribute_value_nonfinite``); a criterion or score that comes out infinite is missing, and a value that overflows a z-score leaves it alone
(``score_value_overflow``); invalid values of a stored bar are withheld, excluded or recorded by column (``price_bar_nonfinite``; an infinite
dividend is also a grave error, and never used); an invalid observation of a series is read as not published (``series_observation_invalid``);
a non-finite number in a result block is null with its path (``result_value_nonfinite``); a run whose NAV still comes out non-finite stops
before anything is persisted.
(e) ``country_pit`` ``listing_country_known_only_v1`` (decision of the user, B4.0.3, the policy of (c)): the criterion ``country`` means the
LISTING country and reads only the ledger attribute ``listing_country``, on the bars each row is valid and known; the register
(``assets.market``) has no history and fills no bar - before the first known row, after ``valid_to`` and for a listing without rows the
country is unknown (``no data: country``, ``not_in`` included; warning ``country_unknown``), and a PATCH of the register changes no
selection. Nothing is derived from the venue. The other country facts (``domicile_country``, ``risk_country``,
``incorporation_country``) are plain attributes, never read for the listing country. The 0.16.1 build read the register here
(``country_from_register``); its record has no ``country_pit`` and is refused.
The record of rules_v10 names each component because the name alone meant four things during development (commit d98d02d, B4.0.1,
B4.0.2, B4.0.3), with no artifact recorded: ``available_at_v1`` is the first of them and ``version_of_record`` refuses a record that does not
carry these labels. tests/unit/test_rules_v10_identity.py pins the record and the code that defines them.

``rules_v11`` (new runs and NEW paper accounts since engine 0.17.0, 2026-11-26; B4.2c, authorised by the user): rules_v10 +
``slippage_side`` ``sized_side_v1`` + ``participation_cap`` ``adv_participation_v1`` (docs/BACKTEST_METHODOLOGY.md section 2):
(a) ``sized_side_v1`` (``backtest.engine`` step 2 and ``paper.broker`` step 3, the same rule): the side sigma of a target-value order
is chosen from the reference as before (+1 iff target value - held x exec price x multiplier > 0), the reference r is the ask (buy) /
bid (sell) when quoted, else the exec price, the fill is f = r x (1 + slippage x sigma) and the quantity is sized at f. An order whose
sized quantity has the OTHER sign than sigma is NOT SENT (engine: ``EngineResult.side_undefined``; paper: ``order_done``, reason
``side not defined after slippage (rules_v11)``); up to rules_v10 it was filled at f, on the FAVOURABLE side of r (BACKTEST_METHODOLOGY
section 10). So every rules_v11 order has (f - r) x signed quantity = r x slippage x |quantity| >= 0; a buy never fills at the bid, a
sell never at the ask. Runs without such an order give the numbers of rules_v10 bit for bit. CONSERVATIVE by design (audit L4): the
side comes from the exec price even when it lies OUTSIDE [bid, ask] (crossed or stale quotes); e.g. open 100, bid 101, ask 103, a
target slightly below the position at 100: side = buy, sized at the ask 103 the quantity is a sale -> not sent, although a sale at
the bid 101 would have been well defined. No order is ever filled better than its reference; such an order is merely skipped
(counted), and the next decision re-targets.
(b) ``adv_participation_v1`` (``backtest.liquidity``): the opt-in ``BacktestConfig.liquidity`` caps the notional of an order executed at
t+1 at ``max_participation`` x ADV(t), the mean financial volume of the listing's last ``adv_lookback`` bars up to and including the
decision bar t (never the execution bar's volume); the remainder is dropped and reported; forced liquidations are not capped; assets
without a usable volume are exempt with a warning. Every rules_v11 run measures the participation of its orders
(``data_snapshot.capacity``, warning ``capacity_exceeded`` without a cap) - on DAILY bars only (audit M2). A run without ``liquidity``
is never capped. The paper broker refuses ``liquidity``. Audit fixes (before any rules_v11 record existed): eligibility is static
(asset class, futures), never read from bars (H1: it read bars after the decision); a window recording only zero volume is UNKNOWN
(neither capped nor measured), sessions complemented from a secondary source are unknown volume (L3); ``liquidity`` does not extend the
warm-up (M1: it changed late entry); with ``liquidity`` the eligibility facts are a frame of the run's dataset_hash and a snapshot
reference (M3).
rules_v0..v10 records, reruns, replays and existing paper accounts are unchanged (their engine path is the b6f9b1f code, proved by
differential tests). tests/unit/test_rules_v11_identity.py pins the record and the code that defines it; ``resolve_record`` refuses a
rules_v11 record that does not carry exactly these components.

``rules_v12`` (new runs and NEW paper accounts since engine 0.18.0, 2026-11-27; phase V12, authorised by the user): rules_v11 +
``futures_settlement`` ``last_trade_date_v1`` + ``maturity_redemption`` ``next_bar_v1`` + ``roll_deadline`` ``exchange_calendar_v1`` +
``execution_delay`` ``decision_bar_v1`` (docs/BACKTEST_METHODOLOGY.md section 2, "rules_v12"). The v11 code is NOT edited: the v12
behaviour lives in new functions chosen by the version (``BacktestRunner._redemptions_v12``, ``BacktestRunner._build_continuous_v12``,
``data.continuous.calendar_deadline``, ``backtest.engine_delay.run_engine_delayed``; paper: ``Instrument.maturity_rule``):
(a) ``last_trade_date_v1``: a futures CONTRACT listing is settled from its registered ``last_trade_date``: at the close of the LAST run
bar dated on that date AFTER that bar's execution (audit M1: no margin of that close in the cash of its open; the bar before is not
skipped), or - without its close there - at the start of the first bar on / after the date following its last bar, at its last
close (final variation margin 0); ``delisted_at`` / ``is_active`` / ``delisting_value`` play no role for futures (up to rules_v11 a
contract was converted only when recorded as delisted - at its last DATA bar, at price 0 with ``delisting_value = "zero"`` - and
otherwise kept a dead quantity whose notional stayed in the margin / band tests);
(b) ``next_bar_v1``: a bond whose maturity date has no bar is redeemed on the first bar on / after it at the value DUE AT MATURITY
(no accrual until the payment bar): the contractual face + final coupon of a nominal PU bond in the portfolio currency; otherwise the
value is not in the data and ``redemption_missing`` stays (up to rules_v11 only an exact date was redeemed);
(c) ``exchange_calendar_v1``: the roll deadline of a continuous future comes from the exchange calendar of the contract listing, never
from the sessions stored so far (up to rules_v11 a run ending within roll_days sessions of the stored data rolled early or failed, and
was not reproducible once more sessions were stored); a deadline beyond the stored bars holds the contract (no roll yet) only at the
data edge of the chain - a gap in the held contract's data is refused (audit H1); a listing without a supported calendar is refused;
(d) ``decision_bar_v1``: the opt-in ``BacktestConfig.execution_delay`` = k executes an order decided at the close of t at bar t + k
(queue of decisions per symbol, the most recent DUE decision wins; forced liquidations are not delayed; unset / 1 = the T+1 engine).
rules_v0..v11 records, reruns, replays and existing paper accounts are unchanged (their code path is the 67f5ef5 code, kept verbatim and
proved by differential tests). tests/unit/test_rules_v12_identity.py pins the record and the code that defines it; ``record_version``
refuses a rules_v12 record that does not carry exactly these components.

Recorded meanings restored (B3.7 replay audit, 2026-10-30)
-----------------------------------------------------------
Two versions had their meaning changed IN PLACE during development after a run had been recorded under them; the replay of
every recorded run (rerun under its recorded rules, transaction rolled back) found that these two runs no longer
reproduced. Both are restored without touching any record (the records stay byte-identical; nothing in the database is
edited):

* ``rules_v4`` and XBOM (run ``06725191``, the ONLY run, snapshot or paper account ever recorded under rules_v4; created
  2026-10-16 20:36Z, while B3.5.7 extended rules_v4 in place - its own recorded ``yahoo_in_caveats`` text says the Muhurat
  sessions are real sessions "for new runs (rules_v4)"). The audit rt8 M1 then moved the XBOM special sessions and the XBOM
  suspension fillers to rules_v5 and declared rules_v4 "no XBOM anywhere", so the rerun dropped the 8 Muhurat bars it had
  traded (2017-10-19 ... 2025-10-21) and kept the 2025-03-18 suspension filler it had withheld. The committed rules_v4 code
  (engine 0.11.0, before B3.5.7) had no XBOM calendar at all, so no XBOM run could ever have meant anything else. Restored by
  VERSION (``_EFFECTIVE``): under rules_v4 the XBOM calendar uses the content of the overlay table ``evidenced_v2``
  (= ``evidenced_v1`` + the XBOM special sessions; the XTAI / XKRX closures are the same dict, so non-XBOM listings are
  unchanged) and the XBOM suspension fillers are withheld. The record still says ``closures: evidenced_v1`` /
  ``suspension_bars: xtai_xkrx_v1`` (no hash key), exactly as recorded. rules_v3 is unchanged (no run was ever recorded
  under it).
* ``rules_v2`` and the XTAI suspension fillers (run ``8099e4d8``, created 2026-10-16 02:51:43Z, before the XTAI suspension
  rule ``xtai_v0`` existed; the notes of rules_v3 claimed "no Taiwanese run predates it"). It traded the flat zero-volume
  2330.TW bar of 2021-08-17 that every later run withholds. A version gate is NOT enough: the run ``27f26a19`` (also
  rules_v2, engine 0.9.0, created 2026-10-16 17:33:15Z) records the withholding, and the two records are byte-identical.
  The discriminator is the run's RECORDED INSTANT: a rules_v2 record without a ``suspension_bars`` key recorded before
  ``XTAI_SUSPENSION_RECORDED_FROM`` (the instant of the first record showing the rule) resolves to the internal version
  ``RULES_V2_NO_SUSPENSION`` (no suspension filler is withheld), whose record is the rules_v2 record + the explicit key
  ``suspension_bars: none_v0`` - so a rerun of the rerun keeps it whatever its own instant. Callers pass the instant
  (``version_of_record(rec, recorded_at=original.created_at)``: the rerun endpoint); a call without it (snapshot manifests,
  paper accounts) resolves as before. No snapshot or paper account is affected (the live database has none with an XTAI
  listing under rules_v0..v2). rules_v0 / rules_v1 keep ``xtai_v0``: no run under them had an XTAI listing before the rule
  (the Taiwanese listings appeared in the same development session).
"""

from __future__ import annotations

from datetime import UTC, datetime

from lmf_quant.backtest import late_entry as le
from lmf_quant.data import calendar_pin, calendars

RULES_V0 = "rules_v0"
RULES_V1 = "rules_v1"
RULES_V2 = "rules_v2"
RULES_V3 = "rules_v3"
RULES_V4 = "rules_v4"
RULES_V5 = "rules_v5"
RULES_V6 = "rules_v6"
RULES_V7 = "rules_v7"
RULES_V8 = "rules_v8"
RULES_V9 = "rules_v9"
RULES_V10 = "rules_v10"
RULES_V11 = "rules_v11"
RULES_V12 = "rules_v12"
DEFAULT_RULES_NEW_RUNS = RULES_V12
EXECUTION_RULES_KEY = "methodology:execution_rules"

LOCAL_PRICE_V0 = "local_price_v0"
BASE_PRICE_V1 = "base_price_v1"
NO_BACKFILL_V0 = "none_v0"
SOURCE_BACKFILL_V1 = "source_backfill_v1"
NO_CLOSURES_V0 = "none_v0"
EVIDENCED_CLOSURES_V1 = "evidenced_v1"
EVIDENCED_CLOSURES_V2 = "evidenced_v2"
EVIDENCED_CLOSURES_V3 = "evidenced_v3"
SUSPENSION_NONE_V0 = "none_v0"   # B3.7: nothing withheld (rules_v2 runs recorded before xtai_v0 existed)
SUSPENSION_XTAI_V0 = "xtai_v0"
SUSPENSION_XTAI_XKRX_V1 = "xtai_xkrx_v1"
SUSPENSION_XTAI_XKRX_XBOM_V2 = "xtai_xkrx_xbom_v2"
SUSPENSION_XTAI_XKRX_XBOM_EU_V3 = "xtai_xkrx_xbom_eu_v3"
NO_LEDGER_ACCOUNTING_V0 = "none_v0"
LEDGER_ACCOUNTING_V1 = "ledger_v1"          # rules_v7: payment-date receivables, event currency, stock dividends, in lieu, mergers
KNOWLEDGE_RULE_V7 = "knowledge_v2"          # the event-knowledge rule label (data.event_knowledge) rules_v7 accepts ...
KNOWLEDGE_REVISION_V7 = "3"                 # ... and its exact revision (``detail.rule_revision``): a later revision of the
                                            # rule needs a NEW rules version - rows of another revision fall back to the ex bar
BR_VALUES_V8 = "br_values_v3"               # rules_v8: Brazilian event values on raw COTAHIST bars (fixed in place)
BR_RECONCILIATION_RULE_V8 = "br_reconcile_v4"   # the ONE reconciliation rule label rules_v8 reads
BR_DISPUTES_TABLE_V8 = "br_event_disputes_v1"
# SHA-256 of the dispute table (data.br_event_reconciliation.disputes_sha256) and of the policy table
# (backtest.br_events.policy_sha256) as of rules_v8 - pinned by tests; the runner refuses to apply values when the code's
# tables differ (an edited table is a NEW rules version)
BR_DISPUTES_SHA256_V8 = "adea206231f428e4f01dd5592954978cde9228b1daad635bc47f468fab2387ea"
BR_POLICY_SHA256_V8 = "51ec1086326f4c94468cba27b02d09fd8bc90528a04e0476377d83679b8f527e"
BR_JCP_WITHHOLDING_V8 = "0.15"
CALENDAR_PIN_V9 = calendar_pin.PIN_XC_4_13_2  # rules_v9: the pinned calendar library (fixed for the version, never "latest")
ATTRIBUTE_PIT_V10 = "available_at_v2"       # rules_v10: data.attribute_pit.AVAILABILITY_RULE (a new rule is a new rules version)
UNIVERSE_DELISTED_V10 = "excluded_after_v1"  # rules_v10: a candidate is not selected after its delisted_at
ASSET_CLASS_PIT_V10 = "known_only_v1"       # rules_v10: asset_class from ledger rows only, the cadastre never classifies
COUNTRY_PIT_V10 = "listing_country_known_only_v1"   # rules_v10: criterion country = ledger rows of listing_country only (B4.0.3)
NONFINITE_INPUTS_V10 = "excluded_v1"        # rules_v10: a non-finite attribute, criterion, score or stored bar is not used
SLIPPAGE_SIDE_V0 = "reference_v0"           # rules_v0..v10 (never recorded): side from the reference, any sized sign filled
SLIPPAGE_SIDE_V11 = "sized_side_v1"         # rules_v11: an order whose sized quantity contradicts its side is not sent
PARTICIPATION_CAP_V11 = "adv_participation_v1"   # rules_v11: backtest.liquidity (ADV known at the decision, opt-in cap)
FUTURES_SETTLEMENT_V12 = "last_trade_date_v1"    # rules_v12: a futures contract settles on its registered last trade date
MATURITY_REDEMPTION_V12 = "next_bar_v1"          # rules_v12: a bond maturing without a bar is redeemed on the next bar
ROLL_DEADLINE_V12 = "exchange_calendar_v1"       # rules_v12: continuous futures roll deadline from the exchange calendar
EXECUTION_DELAY_V12 = "decision_bar_v1"          # rules_v12: opt-in execution_delay (orders decided at t execute at t + k)
NO_ALIAS_COMPLEMENT_V1 = "no_alias_v1"      # rules_v8: a secondary source registered under an alias (PETR4.B3) never
                                            # complements the primary's missing sessions (older rules: it may)
# suspension-bar rule -> the calendars whose suspension fillers are withheld at load (a version without the key = xtai_v0)
SUSPENSION_CALENDARS: dict[str, frozenset[str]] = {
    SUSPENSION_NONE_V0: frozenset(),        # B3.7: rules_v2 before the XTAI rule (RULES_V2_NO_SUSPENSION)
    SUSPENSION_XTAI_V0: frozenset({"XTAI"}),
    # rules_v3 / rules_v4: XTAI + XKRX (B3.5.7 first extended this set in place with XBOM; the audit rt8 M1 moved XBOM to
    # rules_v5). B3.7: a rules_v4 run withholds the XBOM fillers too, by VERSION (``_EFFECTIVE``) - its only record did
    SUSPENSION_XTAI_XKRX_V1: frozenset({"XTAI", "XKRX"}),
    SUSPENSION_XTAI_XKRX_XBOM_V2: frozenset({"XTAI", "XKRX", "XBOM"}),   # rules_v5: + the NSE / BSE calendar (B3.5.7)
    # rules_v6: + the sixteen European calendars (B3.5.2), whose filler is the STALE flat zero-volume bar
    # (calendars.SUSPENSION_STALE_ONLY); rules_v3..v5 are byte-identical to what they were
    SUSPENSION_XTAI_XKRX_XBOM_EU_V3: frozenset({"XTAI", "XKRX", "XBOM"}) | calendars.EUROPE_CALENDARS,
}

# evidenced-closure rule -> the calendars whose CONFIRMED closures (calendars.EVIDENCED_CLOSURES) are removed from the sessions
CLOSURE_CALENDARS: dict[str, frozenset[str]] = {
    NO_CLOSURES_V0: frozenset(),
    EVIDENCED_CLOSURES_V1: calendars.OVERLAY_TABLES[EVIDENCED_CLOSURES_V1].calendars,
    EVIDENCED_CLOSURES_V2: calendars.OVERLAY_TABLES[EVIDENCED_CLOSURES_V2].calendars,
    EVIDENCED_CLOSURES_V3: calendars.OVERLAY_TABLES[EVIDENCED_CLOSURES_V3].calendars,
}

VERSIONS: dict[str, dict[str, str]] = {
    RULES_V0: {"late_entry": le.CASH_V0, "whole_shares": LOCAL_PRICE_V0},
    RULES_V1: {"late_entry": le.RENORMALIZE_V1, "whole_shares": BASE_PRICE_V1},
    RULES_V2: {"late_entry": le.RENORMALIZE_V1, "whole_shares": BASE_PRICE_V1, "history_backfill": SOURCE_BACKFILL_V1},
    RULES_V3: {"late_entry": le.RENORMALIZE_V1, "whole_shares": BASE_PRICE_V1, "history_backfill": SOURCE_BACKFILL_V1,
               "suspension_bars": SUSPENSION_XTAI_XKRX_V1},
    RULES_V4: {"late_entry": le.RENORMALIZE_V1, "whole_shares": BASE_PRICE_V1, "history_backfill": SOURCE_BACKFILL_V1,
               "suspension_bars": SUSPENSION_XTAI_XKRX_V1, "closures": EVIDENCED_CLOSURES_V1},
    RULES_V5: {"late_entry": le.RENORMALIZE_V1, "whole_shares": BASE_PRICE_V1, "history_backfill": SOURCE_BACKFILL_V1,
               "suspension_bars": SUSPENSION_XTAI_XKRX_XBOM_V2, "closures": EVIDENCED_CLOSURES_V2},
    RULES_V6: {"late_entry": le.RENORMALIZE_V1, "whole_shares": BASE_PRICE_V1, "history_backfill": SOURCE_BACKFILL_V1,
               "suspension_bars": SUSPENSION_XTAI_XKRX_XBOM_EU_V3, "closures": EVIDENCED_CLOSURES_V3},
    RULES_V7: {"late_entry": le.RENORMALIZE_V1, "whole_shares": BASE_PRICE_V1, "history_backfill": SOURCE_BACKFILL_V1,
               "suspension_bars": SUSPENSION_XTAI_XKRX_XBOM_EU_V3, "closures": EVIDENCED_CLOSURES_V3,
               "corporate_actions": LEDGER_ACCOUNTING_V1, "event_knowledge": KNOWLEDGE_RULE_V7,
               "event_knowledge_revision": KNOWLEDGE_REVISION_V7},
}
VERSIONS[RULES_V8] = {**VERSIONS[RULES_V7], "br_event_values": BR_VALUES_V8,
                      "br_reconciliation_rule": BR_RECONCILIATION_RULE_V8, "br_disputes_table": BR_DISPUTES_TABLE_V8,
                      "br_jcp_withholding": BR_JCP_WITHHOLDING_V8, "secondary_complement": NO_ALIAS_COMPLEMENT_V1}
VERSIONS[RULES_V9] = {**VERSIONS[RULES_V8], "calendar_pin": CALENDAR_PIN_V9}
VERSIONS[RULES_V10] = {**VERSIONS[RULES_V9], "attribute_pit": ATTRIBUTE_PIT_V10, "universe_delisted": UNIVERSE_DELISTED_V10,
                       "asset_class_pit": ASSET_CLASS_PIT_V10, "nonfinite_inputs": NONFINITE_INPUTS_V10,
                       "country_pit": COUNTRY_PIT_V10}
VERSIONS[RULES_V11] = {**VERSIONS[RULES_V10], "slippage_side": SLIPPAGE_SIDE_V11, "participation_cap": PARTICIPATION_CAP_V11}
VERSIONS[RULES_V12] = {**VERSIONS[RULES_V11], "futures_settlement": FUTURES_SETTLEMENT_V12,
                       "maturity_redemption": MATURITY_REDEMPTION_V12, "roll_deadline": ROLL_DEADLINE_V12,
                       "execution_delay": EXECUTION_DELAY_V12}

# B3.7 (module notes, "Recorded meanings restored"): the rules_v2 runs recorded before the XTAI suspension rule existed. An
# INTERNAL version (never the default, never chosen by a caller): its record is labelled rules_v2 (``LABELS``) and carries
# the explicit key ``suspension_bars: none_v0``; ``version_of_record`` returns it for such a record, and for a rules_v2
# record WITHOUT the key recorded before ``XTAI_SUSPENSION_RECORDED_FROM``.
RULES_V2_NO_SUSPENSION = "rules_v2+suspension_none_v0"
VERSIONS[RULES_V2_NO_SUSPENSION] = {**VERSIONS[RULES_V2], "suspension_bars": SUSPENSION_NONE_V0}
LABELS: dict[str, str] = {RULES_V2_NO_SUSPENSION: RULES_V2}
# bracketed by the last run recorded without the rule (8099e4d8, 2026-10-16 02:51:43.6Z) and the first one recorded with it
# (27f26a19, 2026-10-16 17:33:15.6Z): the instant of the first evidence, truncated to the second
XTAI_SUSPENSION_RECORDED_FROM = datetime(2026, 10, 16, 17, 33, 15, tzinfo=UTC)

# B3.7: what a version DOES where it differs from the names in its record (the record stays byte-identical). rules_v4: the
# XBOM calendar as its only record ran it (the in-place B3.5.7 extension) - the special sessions of the table evidenced_v2
# (its XTAI / XKRX closures are the same dict as evidenced_v1's) and the XBOM suspension fillers withheld.
_EFFECTIVE: dict[str, dict] = {
    RULES_V4: {"closures_table": EVIDENCED_CLOSURES_V2,
               "suspension": SUSPENSION_CALENDARS[SUSPENSION_XTAI_XKRX_V1] | frozenset({"XBOM"})},
}


def closure_calendars(version: str) -> frozenset[str]:
    """Calendars whose evidenced overlay a run under ``version`` applies (empty before rules_v4), as an ``Overlay`` that names
    the immutable table version (``evidenced_v1`` for rules_v4, ``evidenced_v2`` for rules_v5)."""
    rule = VERSIONS[check_rules(version)].get("closures", NO_CLOSURES_V0)
    if rule == NO_CLOSURES_V0:
        return CLOSURE_CALENDARS[rule]
    rule = _EFFECTIVE.get(version, {}).get("closures_table", rule)     # B3.7: rules_v4 -> the content it was recorded with
    return calendars.Overlay(CLOSURE_CALENDARS[rule], rule)       # the calendars AND the table version the run uses


def suspension_calendars(version: str) -> frozenset[str]:
    """Calendars whose suspension fillers a run under ``version`` withholds (``xtai_v0`` for versions before rules_v3; none
    for ``RULES_V2_NO_SUSPENSION``; rules_v4 adds XBOM - B3.7)."""
    eff = _EFFECTIVE.get(check_rules(version), {}).get("suspension")
    if eff is not None:
        return eff
    return SUSPENSION_CALENDARS[VERSIONS[version].get("suspension_bars", SUSPENSION_XTAI_V0)]


def history_backfill(version: str) -> str:
    """The history-backfill rule of a version (``none_v0`` for versions recorded before it existed)."""
    return VERSIONS[check_rules(version)].get("history_backfill", NO_BACKFILL_V0)


def ledger_accounting(version: str) -> bool:
    """rules_v7+: the corporate-actions ledger enters the ACCOUNTING (``backtest.corporate_events``)."""
    return VERSIONS[check_rules(version)].get("corporate_actions", NO_LEDGER_ACCOUNTING_V0) == LEDGER_ACCOUNTING_V1


def knowledge_rule(version: str) -> str | None:
    """rules_v7+: the event-knowledge rule version whose rows decisions may use (None: the layer is not read)."""
    return VERSIONS[check_rules(version)].get("event_knowledge")


def knowledge_revision(version: str) -> int | None:
    """rules_v7+: the exact revision of the knowledge rule (``detail.rule_revision`` of the rows) the run accepts."""
    rev = VERSIONS[check_rules(version)].get("event_knowledge_revision")
    return int(rev) if rev is not None else None


def br_event_values(version: str) -> bool:
    """rules_v8+: the reconciled Brazilian event values are applied to raw COTAHIST bars (``backtest.br_events``)."""
    return VERSIONS[check_rules(version)].get("br_event_values") == BR_VALUES_V8


def bar_load_rules(version: str) -> dict:
    """Bar-load arguments of a version beyond the calendars (``MarketDataService.get_bars``): rules_v8 ->
    ``alias_complement=False``; empty before (the call is byte-identical to what older runs made)."""
    if VERSIONS[check_rules(version)].get("secondary_complement") == NO_ALIAS_COMPLEMENT_V1:
        return {"alias_complement": False}
    return {}


def br_reconciliation_rule(version: str) -> str | None:
    """rules_v8+: the reconciliation rule label whose rows the run reads (None: not read for values)."""
    return VERSIONS[check_rules(version)].get("br_reconciliation_rule")


def attribute_pit(version: str) -> bool:
    """rules_v10+: universe attributes are read point in time from the ledger (``data.attribute_pit``); before, from
    ``asset_attributes``, known from ``valid_from``."""
    return VERSIONS[check_rules(version)].get("attribute_pit") == ATTRIBUTE_PIT_V10


def nonfinite_excluded(version: str) -> bool:
    """rules_v10+: a non-finite criterion, score or stored bar is not used, and a non-finite NAV stops the run; before, as it was."""
    return VERSIONS[check_rules(version)].get("nonfinite_inputs") == NONFINITE_INPUTS_V10


def country_known_only(version: str) -> bool:
    """rules_v10+: the criterion ``country`` reads only known ``listing_country`` rows of the ledger; before, ``assets.market``."""
    return VERSIONS[check_rules(version)].get("country_pit") == COUNTRY_PIT_V10


def universe_excludes_delisted(version: str) -> bool:
    """rules_v10+: the universe does not select a candidate after its ``delisted_at``."""
    return VERSIONS[check_rules(version)].get("universe_delisted") == UNIVERSE_DELISTED_V10


def slippage_side(version: str) -> str:
    """rules_v11+: ``sized_side_v1`` (an order whose sized quantity contradicts its slippage side is not sent); before,
    ``reference_v0`` (the engine path of rules_v0..v10, unchanged)."""
    return VERSIONS[check_rules(version)].get("slippage_side", SLIPPAGE_SIDE_V0)


def participation_rule(version: str) -> str | None:
    """rules_v11+: the ADV participation rule (``backtest.liquidity``) - capacity measured, ``liquidity`` cap allowed; None
    before (no measurement; a configuration with ``liquidity`` is refused)."""
    return VERSIONS[check_rules(version)].get("participation_cap")


def resolve_record(rec: dict | None, recorded_at: datetime | str | None = None) -> str:
    """``version_of_record`` (unchanged, pinned for rules_v10) + rules_v11, STRICT (audit L5): the record of a backtest or a
    snapshot (the two callers: the rerun endpoint and ``snapshots.manifest_execution_rules``) must be EXACTLY this code's
    ``record(rules_v11)`` - a missing, different or unknown extra key, or a label-only record (only a paper account stores the
    label, and it resolves through ``version_of_record``), was recorded under another meaning: a rerun or replay would not be a
    reproduction."""
    version = version_of_record(rec, recorded_at=recorded_at)
    if version == RULES_V11:
        expected = record(RULES_V11)
        for key in sorted(set(rec) | set(expected)):
            if rec.get(key) != expected.get(key):
                raise ValueError(f"the record of {version!r} says {key} = {rec.get(key)!r}, this code implements "
                                 f"{expected.get(key)!r}: it was recorded under other semantics of the version - a rerun or replay "
                                 "would not be a reproduction")
    return version


def futures_settlement(version: str) -> str | None:
    """rules_v12+: ``last_trade_date_v1`` (``BacktestRunner._redemptions_v12``: futures contracts settle on their registered last
    trade date, bonds maturing without a bar are redeemed on the next bar); None before (``_redemptions``, unchanged)."""
    return VERSIONS[check_rules(version)].get("futures_settlement")


def maturity_redemption(version: str) -> str | None:
    """rules_v12+: ``next_bar_v1`` (a bond whose maturity date has no bar is redeemed on the next bar at the value due at maturity);
    None before (only an exact date)."""
    return VERSIONS[check_rules(version)].get("maturity_redemption")


def roll_deadline(version: str) -> str | None:
    """rules_v12+: ``exchange_calendar_v1`` (continuous futures roll deadline from the exchange calendar); None before (the
    sessions stored so far, ``data.continuous._calendar_roll``, unchanged)."""
    return VERSIONS[check_rules(version)].get("roll_deadline")


def execution_delay_rule(version: str) -> str | None:
    """rules_v12+: ``decision_bar_v1`` (``BacktestConfig.execution_delay`` allowed); None before (a configuration with it is
    refused)."""
    return VERSIONS[check_rules(version)].get("execution_delay")


def record_version(rec: dict | None, recorded_at: datetime | str | None = None) -> str:
    """``resolve_record`` (unchanged, pinned for rules_v11) + rules_v12, STRICT like v11: the record of a backtest or a snapshot (the
    callers: the rerun endpoint and ``snapshots.manifest_execution_rules``) must be EXACTLY this code's ``record(rules_v12)``; a
    missing, different or unknown extra key, or a label-only record, was recorded under another meaning."""
    version = resolve_record(rec, recorded_at=recorded_at)
    if version == RULES_V12:
        expected = record(RULES_V12)
        for key in sorted(set(rec) | set(expected)):
            if rec.get(key) != expected.get(key):
                raise ValueError(f"the record of {version!r} says {key} = {rec.get(key)!r}, this code implements "
                                 f"{expected.get(key)!r}: it was recorded under other semantics of the version - a rerun or replay "
                                 "would not be a reproduction")
    return version


def calendar_pin_of(version: str) -> str | None:
    """rules_v9+: the calendar pin of a version (``data.calendar_pin``); None before (the library was not recorded)."""
    return VERSIONS[check_rules(version)].get("calendar_pin")


def calendar_pin_warnings(version: str, end) -> list[dict]:
    """rules_v9+: ``calendar_pin_horizon`` when the run ends after the pin's horizon; nothing for older versions."""
    return calendar_pin.horizon_warnings(calendar_pin_of(version), end)


def check_rules(version: str) -> str:
    if version not in VERSIONS:
        raise ValueError(f"unknown execution rules {version!r} (known: {', '.join(VERSIONS)})")
    return version


def record(version: str) -> dict:
    """The JSON record of a version (data_snapshot.execution_rules, snapshot item)."""
    check_rules(version)
    rec = {"version": LABELS.get(version, version), **VERSIONS[version]}      # an internal version keeps its label (B3.7)
    if rec.get("closures") in (EVIDENCED_CLOSURES_V2, EVIDENCED_CLOSURES_V3):   # rules_v5+: the table version is immutable, its hash recorded
        rec["closures_sha256"] = calendars.OVERLAY_SHA256[rec["closures"]]
    if rec.get("br_event_values") == BR_VALUES_V8:     # rules_v8: the pinned tables, by hash
        rec["br_disputes_sha256"] = BR_DISPUTES_SHA256_V8
        rec["br_policy_sha256"] = BR_POLICY_SHA256_V8
    pin = rec.get("calendar_pin")
    if pin is not None:                                 # rules_v9: the pinned calendar library (C9)
        rec.update(calendar_pin.record(pin))            # refuses when the installed library is not the pin's
    return rec


def version_of_record(rec: dict | None, recorded_at: datetime | str | None = None) -> str:
    """Version of a recorded ``execution_rules`` record; absent -> ``rules_v0`` (runs before engine 0.8.0).

    ``recorded_at`` (B3.7): the instant the record was written (``backtests.created_at`` of the original). A rules_v2 record
    carrying ``suspension_bars: none_v0``, or one without a ``suspension_bars`` key recorded before
    ``XTAI_SUSPENSION_RECORDED_FROM``, resolves to ``RULES_V2_NO_SUSPENSION``; without ``recorded_at`` a key-less record
    resolves as before."""
    if not rec:
        return RULES_V0
    version = check_rules(rec.get("version"))
    if version in LABELS:                      # an internal version is never a recorded label
        raise ValueError(f"{version!r} is an internal execution-rules version, not a recorded label")
    susp = rec.get("suspension_bars")
    if susp == SUSPENSION_NONE_V0:
        if version != RULES_V2:
            raise ValueError(f"suspension_bars {susp!r} exists only in rules_v2 records (got {version!r})")
        version = RULES_V2_NO_SUSPENSION
    elif (version == RULES_V2 and susp is None and recorded_at is not None
          and _utc(recorded_at) < XTAI_SUSPENSION_RECORDED_FROM):
        version = RULES_V2_NO_SUSPENSION
    sha = rec.get("closures_sha256")
    if sha is not None and sha != calendars.OVERLAY_SHA256.get(rec.get("closures")):
        raise ValueError(f"the recorded overlay table {rec.get('closures')!r} has SHA-256 {sha}, but this code's table has "
                         f"{calendars.OVERLAY_SHA256.get(rec.get('closures'))}: the table was edited after the run - a rerun "
                         "would not be a reproduction")
    for key, pinned in (("br_disputes_sha256", BR_DISPUTES_SHA256_V8), ("br_policy_sha256", BR_POLICY_SHA256_V8)):
        if rec.get(key) is not None and rec[key] != pinned:
            raise ValueError(f"the recorded {key} {rec[key]} differs from this code's {pinned}: a table of rules_v8 was "
                             "edited after the run - a rerun would not be a reproduction")
    pin = VERSIONS[version].get("calendar_pin")
    label_only = set(rec) == {"version"}            # a paper account's ``account_created`` stores the label only
    if version == RULES_V10 and not label_only:     # the name meant other semantics during development (module notes)
        for key in ("attribute_pit", "universe_delisted", "asset_class_pit", "nonfinite_inputs", "country_pit"):
            if rec.get(key) != VERSIONS[version][key]:
                raise ValueError(f"the record of {version!r} says {key} = {rec.get(key)!r}, this code implements "
                                 f"{VERSIONS[version][key]!r}: it was recorded under other semantics of the version - a rerun or "
                                 "replay would not be a reproduction")
    if (pin is not None and not label_only) or rec.get("calendar_pin") is not None:   # rules_v9: the version's pin
        if rec.get("calendar_pin") != pin:
            raise ValueError(f"the record of {version!r} names the calendar pin {rec.get('calendar_pin')!r}, the version "
                             f"pins {pin!r}")
        calendar_pin.check_record(rec)              # CalendarPinError is a ValueError (refused like a table hash)
    if pin is not None:
        calendar_pin.check_installed_library(pin)   # the label-only record of a paper account too: never another library
    return version


def _utc(ts) -> datetime:
    """An instant as an aware UTC datetime (ISO text accepted; a naive value is taken as UTC)."""
    if isinstance(ts, str):
        ts = datetime.fromisoformat(ts)
    return ts.replace(tzinfo=UTC) if ts.tzinfo is None else ts.astimezone(UTC)
