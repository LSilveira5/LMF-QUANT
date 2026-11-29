"""Version identifiers recorded with every backtest for reproducibility.

APP_VERSION tracks the whole platform. ENGINE_VERSION must be bumped whenever a change
could alter the numerical output of a backtest (execution, costs, accounting, metrics).
"""

APP_VERSION = "0.1.0"
# 0.1.1: orders sized by target value at the fill price (notional orders) instead of by
#        share quantity at the decision close.
# 0.2.0: full rebalance of all positions when any target weight changes (multi-asset only).
# 0.2.1: scheduled rebalancing for portfolio allocators (positions return to budgets each period).
# 0.2.2: rate accrual timing fixed - the rate published for date d accrues after d (was applied
#        to the period ending at d); affects risk-free, CDI benchmark and interest on cash.
# 0.3.0: FX conversion of foreign assets (fills at open use the previous fixing); executable
#        bid/ask fills where published (Tesouro Direto); cash income mode; redemption at maturity;
#        bid/ask scaled with the total-return factor.
# 0.4.0: negative cash pays risk-free + financing spread; short proceeds are collateral (earn
#        short_rebate x rf) and shorts pay a borrow fee; ruin / maintenance-margin liquidation;
#        interest_on_cash defaults to true; whole shares rounded as traded (not in adjusted units);
#        delisted assets converted to cash at their last bar.
# 0.5.0: per-asset P&L attribution (asset_pnl) and trading_costs outputs; risk report (B4).
#        No existing number changes; results gain the risk section.
# 0.6.0: futures (daily variation margin, contract multiplier, notional exposure, rolls of continuous
#        futures); annualization from the listings' calendars (365 with 24/7 listings). Backtests
#        without futures or 24/7 listings produce the same numbers as 0.5.0.
# 0.6.1: futures in a currency other than the portfolio's: variation margin computed in the contract
#        currency and converted at each day's fixing (0.6.0 settled on converted prices, creating FX P&L
#        on the whole notional); futures trade P&L = margin settled and trade quantity in contracts
#        (0.6.0 reported contracts x multiplier); continuous futures stop at the
#        backtest end (0.6.0 kept trading on chain bars loaded past it). Same-currency futures and
#        every non-futures backtest produce the same numbers as 0.6.0.
# 0.7.0: availability by instant for every listing/frequency; series PIT gateway; legacy by_date_v0 preserved for
#        reruns, paper and snapshot replay. New runs (rule instant_v1, an execution parameter recorded in
#        data_snapshot.availability_rule and in the dataset snapshot): FX at the fixing known at each bar's close /
#        open instant (venues closing before the fixing, intraday, weekly/monthly opens change; NYSE/B3 daily and
#        24/7 daily keep the same NAV/valuation/fills for the same signals), open price at the open fixing and
#        high/low at the envelope (the converted open/high/low columns change on EVERY converted listing, NYSE/B3
#        included - strategies reading them, e.g. BREAKOUT, may change signals in new runs), max_sharpe's risk-free as
#        known at the decision instant, warnings fx_stale_tail / bar_instants_fallback. Reruns of backtests without
#        a recorded rule, existing paper accounts and replays of snapshots without a rule keep by_date_v0 (0.6.1
#        numbers).
# 0.8.0: versioned EXECUTION RULES (backtest.execution_rules), an execution parameter recorded in
#        data_snapshot.execution_rules and, unless legacy, in the dataset snapshot (methodology:execution_rules).
#        New runs (rules_v1): late entry renormalize_v1 (an asset with data only from a later date - or a provider
#        coverage limit, e.g. Alpaca iex before 2020-07-27 - is loaded from its first bar and is not investable until
#        its own warm-up is complete; its allocation is renormalized among the investable assets and it enters at
#        the next rebalance; an asset without any bar in the period is left out with a strong warning instead of
#        failing the run) and whole shares base_price_v1 (fractional_shares=false rounds the share count with the
#        traded price converted to the portfolio currency: engine <= 0.7.0 divided the target value by the price in
#        the LISTING currency for listings in another currency). Reruns of backtests without recorded rules,
#        snapshot replays without the item and paper accounts created before keep rules_v0 (0.7.0 numbers; the
#        rounding defect is stated in the warning legacy_whole_share_rounding). New runs whose assets all start
#        before the period, in the portfolio currency (or with fractional shares) give the same numbers as 0.7.0.
# 0.9.0: execution rules rules_v2 for new runs (decision 2026-10-16, redesigned after audit rt5): history_backfill
#        source_backfill_v1 - a listing whose source with role "backfill" (e.g. Yahoo for an Alpaca iex listing) has a
#        verdict SPLICE prepared once per listing (data.backfill) is loaded from that source's stored bars before the
#        primary's first bar (no download or decision at run time; volume before the boundary NaN); warnings
#        source_backfill* / backfill_volume_unavailable; the backfill provider counts in the data tier; ADV / Amihud
#        are NaN on windows reaching the backfilled span. Runs without a backfill source give the same numbers as
#        0.8.0; reruns / replays / paper accounts keep the recorded rules (rules_v1 / rules_v0).
# 0.10.0: execution rules rules_v3 for new runs (decision of the user 2026-10-16): rules_v2 + suspension_bars xtai_xkrx_v1 -
#         a bar of a real session with zero volume and open = high = low = close (a trading-suspension filler repeated by
#         the provider) is WITHHELD from the series the run loads, for XTAI (Taiwan; baseline of every version) and XKRX
#         (Korea; rules_v3 only), with a data_quality alert; stored rows untouched. The set of calendars reaches the data
#         layer as an explicit argument. Runs without XKRX listings give the same numbers as 0.9.0; reruns of runs
#         recorded under rules_v2 / v1 / v0 (the 2 recorded Korean backtests included), snapshot replays and existing
#         paper accounts keep their recorded rules and read the same bars.
# 0.11.0: execution rules rules_v4 for new runs (2026-10-16): rules_v3 + closures evidenced_v1 - the CONFIRMED closures the
#         exchange_calendars library lists as sessions (calendars.EVIDENCED_CLOSURES: XTAI 2022-02-04, 2023-01-18,
#         2024-10-31, 2026-07-10; XKRX 2026-06-03, 2026-07-17) are not sessions of the run: fewer expected / missing
#         sessions in data_quality and data_snapshot.assets[].missing_sessions, the schedule behind weekly / monthly /
#         intraday bar instants, and a provider bar on such a day is withheld and reported. Returns, trades and NAV of a
#         series without a bar on those days are unchanged. The set of calendars is an explicit argument of the data
#         layer; reruns of rules_v3 and older runs (the recorded Taiwanese and Korean backtests included), snapshot
#         replays and existing paper accounts keep the library calendar.
# 0.12.0: execution rules rules_v5 for new runs (2026-10-16, audit rt8 M1): rules_v4 + suspension fillers of XBOM (NSE / BSE
#         calendar) + the VERSIONED overlay table ``evidenced_v2`` (calendars.OVERLAY_TABLES; SHA-256 recorded in the run's
#         execution_rules record): the closures of v1 and the evidenced special sessions of XBOM (Muhurat, budget Sunday,
#         DR-test Saturdays) as sessions with their own hours. Runs without XNSE / XBOM listings give the same numbers as 0.11.0;
#         rules_v4 and older are unchanged bit for bit (a rules_v4 rerun reads evidenced_v1). Also in 0.12.0 (all rules): the
#         cut before an EVIDENCED listing date, cross-venue copies withheld, and new quality alerts (audit rt8 H1).
# 0.13.0: execution rules rules_v6 for new runs (2026-10-17, B3.5.2 Europe via Yahoo, exploratory): rules_v5 + the sixteen European
#         calendars (calendars.EUROPE_CALENDARS) join the withholding rules - a provider bar on a library NON-session is withheld
#         (overlay table evidenced_v3, SHA-256 recorded; OverlayTable.non_session) and a suspension filler is withheld, defined on
#         these calendars as a flat zero-volume bar whose close repeats the previous bar's (SUSPENSION_STALE_ONLY: the 1990s
#         close-only histories are real prices); suspension_bars xtai_xkrx_xbom_eu_v3. Runs without European listings give the same
#         numbers as 0.12.0; rules_v5 and older (reruns, replays, existing paper accounts) read the bars of European listings as
#         before. Also in 0.13.0 (all rules, data layer only): FX routes for SEK / NOK / DKK (FRED H.10 DEXSDUS / DEXNOUS / DEXDNUS).
#         Audit rt9 (2026-10-17, before any publication, adjusted in place): close-only stretches (open / high / low NaN, unknown volume,
#         next_open refused), low-confidence volume bars on non-sessions kept, grave-data gate ``spliced_series``, unit / currency
#         revalidation of every Yahoo download, empty Yahoo answers never recorded as coverage.
# 0.14.0: execution rules rules_v7 for new runs (2026-10-21, B3.6.5 + consumption of the B3.6.4 knowledge layer): rules_v6 +
#         corporate_actions ledger_v1 (cash dividends accrued on the ex bar and paid on the ledger's payment date as an
#         income receivable inside equity - cash_income mode, warning dividend_payment_date_missing without one; ledger cash
#         in another currency than the listing's and absent from the bars converted at the ex-close fixing; stock dividends
#         the provider's prices do not carry applied to the quantity (Alpaca only, factor + price evidence, invariant I1);
#         cash in lieu of the fraction a split-like event leaves with whole shares; cash mergers valued at the ledger's
#         consideration at the delisting) + event_knowledge knowledge_v2 (the trailing dividend criteria never count an
#         event before its knowledge row's usable_from; text tier opt-in; frame recorded, snapshot format 8). Runs without
#         such events give the same numbers as 0.13.0; rules_v6 and older reruns / replays / paper accounts are unchanged.
#         Corrected IN PLACE after the independent audit of 2026-10-22 (no rules_v7 run was recorded yet): cash in lieu only
#         of the fraction the event creates (whole shares before x ratio - total-return reinvestment stays fractional),
#         foreign-currency cash added only without a local dividend / record on the date, merger consideration paid on its
#         payable date (receivable), only implemented mergers, term currency converted, foreign cash in the payment schedule /
#         PIT guard / paper bars, stock dividends respect the backfill interval, knowledge_as_of to child processes and
#         recorded even when empty, January IPE refresh of the previous year, backtest_timeseries.income_receivable
#         persisted, warning dividend_payment_date_anomaly.
# 0.15.0: execution rules rules_v8 for new runs (2026-10-24, decision of the user; B3.6.6): rules_v7 + br_event_values
#         br_values_v3 - the reconciled Brazilian event values (Yahoo events reconciled with the COTAHIST ESPECI markers,
#         rule br_reconcile_v4, dispute table br_event_disputes_v1 and policy table pinned by SHA-256) applied to RAW B3
#         COTAHIST bars (COTAHIST primaries and <SYM>.B3 aliases; never to Yahoo .SA bars): cash on the ex bar (the marker's
#         bar for a date shift; not-confirmed values applied with a warning, date-only / disputed values not applied),
#         JCP NET of the 15% IRRF (an indeterminate dividend-or-JCP treated as JCP), dividends and rendimentos gross,
#         splits / bonus shares with price evidence as split steps of canonical bars (contradicted / mismatched /
#         unverified factors and events of a predecessor code not applied); rows read at the run's knowledge instant;
#         decisions see a value from its knowledge row's usable_from. The raw stored bars, the dataset hash and the
#         quality checks are unchanged; runs without raw COTAHIST listings give the same numbers as 0.14.0; rules_v7 and
#         older reruns / replays / paper accounts are unchanged.
#         Corrected IN PLACE after the independent audit of 2026-10-28 (no rules_v8 run was recorded yet): policy
#         br_values_v2 (new pinned SHA-256, with POLICY_CODE_VERSION): a date_only dividend whose non-standard marker OPENS
#         on the Yahoo ex-date bar is applied, warned (user decision: the BBAS3 semi-annual EX); not_covered only when the
#         first bar after an ex-date without trading opens a COTAHIST cash marker; unconfirmed never; splits only with a B /
#         G marker on the bar of application (the marker's bar for a date shift) and raw-price evidence that does not
#         contradict the factor, or a dispute resolved by price; every marker no applied value explains keeps the STRONG
#         br_unadjusted_event_in_window, markers without a value and Yahoo events without a reconciliation row are listed in
#         br_event_not_applied; decisions (signals, dividend_yield, valuation) use the GROSS values, the accounting the net;
#         fund quotas (FUND / ETF) never JCP; cash shifted onto a split bar after the split not divided again; the event
#         instant recorded for every raw COTAHIST listing; valuation splits_known only without an unapplied split; and
#         secondary_complement no_alias_v1 - bars of an alias-pinned source (PETR4.B3) never complement the primary.
#         Corrected IN PLACE again after the re-verification of 2026-10-29 (still no rules_v8 run recorded; the policies
#         br_values_v1 / v2 were never used by a recorded run): policy br_values_v3 - one applied event per COTAHIST marker
#         (bar, family; confirmed > date_shift > date_only > not_covered; equal-rank duplicates once, divergent values
#         none: KLBN3 2010-04-27 0.0594 was applied twice), date_only only for the code EX of a listing that is not a fund
#         quota (ERS / EA / ERA of funds - amortisation, capital reduction - never).
# 0.15.1: corrections of the B3.7 freeze audit (2026-10-30); no recorded run changes except the two restored below.
#         (a) PIT-4: a listing counts as delisted in a run only when its delisted_at falls inside the window; today's
#         is_active = False no longer writes off (delisting_value "zero") or redeems a position of a run that ends before
#         the delisting date - it counts only for a listing without delisted_at whose data ends before the run's end (the
#         pre-existing rule for undated delistings). All execution-rules versions: no recorded run has an inactive listing
#         whose delisted_at is after its end (live database checked read-only), so no recorded number depends on the old
#         rule. (b) Recorded meanings restored (backtest.execution_rules notes): rules_v4 XBOM listings use the special
#         sessions of the table evidenced_v2 and withhold the XBOM suspension fillers, as the only rules_v4 run (06725191)
#         was recorded; a rules_v2 run recorded before the XTAI suspension rule existed (8099e4d8) resolves, by its recorded
#         instant, to the internal version rules_v2 + suspension_bars none_v0 (records unchanged; reruns of both now
#         reproduce them bit for bit). (c) warning risk_free_tail: bars after the last risk-free observation inside the
#         7-day tolerance of risk_free_coverage accrue zero risk-free - now stated (numbers unchanged).
# 0.15.2: B3.7 condition C9 (2026-10-31): new runs use rules_v9 = rules_v8 + the pinned calendar library
#         (data.calendar_pin: exchange_calendars 4.13.2, 26 exchange calendars hashed through 2027-12-31). No number
#         changes (every rule of rules_v8 is unchanged); the record carries the pin, a record with another pin is refused,
#         a run with another library installed refuses to record it, and a run ending after the pin's horizon warns
#         calendar_pin_horizon. rules_v0..v8 records are byte-identical; no recorded run, snapshot or paper account
#         changes.
# 0.16.0: execution rules rules_v10 for new runs (2026-11-04, B4 phase 0 F0.3): rules_v9 + attribute_pit available_at_v1 (universe
#         attributes read from the append-only ledger asset_attribute_versions, used at a decision only when known then:
#         available_at of an evidenced row, else imported_at; a row without verifiable availability that costs a decision stops
#         a new run, type attributes_not_pit, unless attributes_pit_override; warning and snapshot item attributes_pit, format 10) +
#         universe_delisted excluded_after_v1 (a candidate is not selected after its delisted_at; before, inside stale_bars its
#         share stayed in cash until the next selection). Runs without imported attributes among their criteria and
#         without a delisting inside stale_bars of a selection give the same numbers as 0.15.2; rules_v9 and older (reruns,
#         replays, existing paper accounts) read asset_attributes and select as before.
#         Corrected IN PLACE after the pre-deploy validation of 2026-11-05 (B4.0.1, decision of the user; no rules_v10 run, snapshot or
#         paper account was recorded): the type of an attribute value belongs to its row, never to the column (a future text row
#         emptied earlier numeric values); a value of the wrong type is not eligible (incompatible_value), not converted, not zero, and
#         named in the warning attribute_value_incompatible (run and snapshot), instead of a bare ValueError; the import refuses a
#         non-number in an attribute the engine reads as a number; asset_class: a row replaces the cadastral value only on the bars it
#         is valid and known, instead of removing it from the listing's whole life.
# 0.16.1: B4.0.2 (2026-11-05, decision of the user; no rules_v10 run, snapshot or paper account recorded, 0.16.0 never deployed; rules_v0..v9
#         byte-identical). rules_v10 keeps its name; its record now says what it means: attribute_pit available_at_v2 (0.16.0 was
#         available_at_v1, with the B4.0.1 corrections above under the same label), asset_class_pit known_only_v1, nonfinite_inputs excluded_v1;
#         a record with another label is refused. asset_class: the cadastre has no history and classifies nothing, in any bar: unknown
#         before the first known row, after valid_to and without rows (not eligible, warning asset_class_unknown), replacing the reading of
#         B4.0.1. A stored attribute of inf / -inf / NaN is no value (warning attribute_value_nonfinite); an infinite criterion or score is
#         missing, and a value that overflows a z-score leaves it alone (score_value_overflow); invalid values of a stored bar are withheld,
#         excluded or recorded (price_bar_nonfinite; an infinite dividend is a grave error and never used); an invalid observation of a risk-free,
#         FX, benchmark or factor series reads as not published (series_observation_invalid); a non-finite result is null with its path
#         (result_value_nonfinite); a non-finite NAV stops the run; the criterion country says it reads the register (country_from_register).
#         All rules: a study whose cells have no Sharpe (an empty universe) completes instead of crashing in overfitting_report; it produced
#         nothing, so no recorded result changes. Rules_v10: a failed cell keeps its warnings, a fold skip names its cause, a walk-forward with no
#         fold completes as not computable.
# 0.16.2: B4.0.3 F7 (2026-11-12, decision of the user: the policy of asset_class applies to country; no rules_v10 run, snapshot or paper
#         account recorded, 0.16.1 never deployed; rules_v0..v9 byte-identical). rules_v10 gains the record component country_pit
#         listing_country_known_only_v1: the criterion country means the listing country and reads only known rows of the ledger attribute
#         listing_country; the register's market fills no bar (unknown before the first known row, after valid_to and without rows: not
#         eligible, under not_in too, warning country_unknown, replacing country_from_register). Nothing is derived from the venue.
#         domicile_country, risk_country and incorporation_country are distinct plain attributes; the four are imported as ISO 3166-1
#         alpha-2 codes (anything else is refused, 422). A record of rules_v10 without country_pit (0.16.1) is refused.
# 0.17.0: execution rules rules_v11 for new runs and NEW paper accounts (2026-11-26, B4.2c, authorised by the user): rules_v10 +
#         slippage_side sized_side_v1 (an order whose quantity sized at the slipped fill price has the other sign than the side chosen
#         from the reference is not sent; up to rules_v10 it filled on the favourable side of its reference - BACKTEST_METHODOLOGY
#         section 10) + participation_cap adv_participation_v1 (opt-in BacktestConfig.liquidity: notional of an order <= max_participation
#         x the ADV known at the decision, remainder dropped and reported; capacity measured on every rules_v11 run, data_snapshot.capacity,
#         warning capacity_exceeded; GET /backtests/{id}/capacity). Runs without such an order and without liquidity give the numbers of
#         0.16.2 bit for bit; rules_v10 and older (reruns, replays, existing paper accounts) run the b6f9b1f engine path unchanged.
# 0.18.0: execution rules rules_v12 for new runs and NEW paper accounts (2026-11-27, phase V12, authorised by the user): rules_v11 +
#         futures_settlement last_trade_date_v1 (a futures contract settles at the start of the first bar on / after its registered
#         last trade date, never at 0, whatever delisted_at / delisting_value say) + maturity_redemption next_bar_v1 (a bond maturing on
#         a date without a bar is redeemed on the next bar at the value due at maturity) + roll_deadline exchange_calendar_v1 (continuous
#         futures roll deadline from the exchange calendar) + execution_delay decision_bar_v1 (opt-in BacktestConfig.execution_delay:
#         orders decided at t execute at t + k). Runs without futures contracts held to their last trade date, without such a bond,
#         without continuous futures near the data edge and without execution_delay give the numbers of 0.17.0; rules_v11 and older
#         (reruns, replays, existing paper accounts) run the 67f5ef5 code unchanged.
ENGINE_VERSION = "0.18.0"
