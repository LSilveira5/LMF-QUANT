"""B4 phase 0 F0.3 (part A): the historical universe, scenario by scenario, through the real runner on a test database.

Study 2015-01-05 .. 2024-06-28, monthly dynamic universe, equal weight. What each scenario checks: the date the asset enters
the universe, the first date it is used (T+1), the exit, nothing before the first bar, nothing filled, no look-ahead (the
same selections with the future cut or altered) and no survivorship (the universe is not limited to who exists on the start
date, nor to the listings of today). Tickers, ISINs and prices are SYNTHETIC.

(1) OLD3   listed 2010, bars 2012 -> before the start: member from the first selection of the period
(2) LATE3  listed 2020-03-16 -> not before: enters at the first selection after its first bar
(3) DATA3  listed 2018-01-02, bars only from 2019-03-15 -> not before the bars
(4) GONE3  delisted 2023-06-29 -> out after the last valid date (the rules_v10 correction: reason ``delisted``)
(5) FLIP3  price below the filter throughout 2018, and SET1 membership with a gap -> out and back
(6) HOLE3  no bars 2017-03-01 .. 2017-06-30 -> "not trading" while silent, nothing filled, no trade in the hole
(7) RENM3 -> RENN3 ticker change of one listing (same asset); PRED3 / SUCC3 two listings of one business: NOT stitched
(8) SECT3  attribute valid from 2016 but published 2018-02-15 -> not used before (more in test_attributes_pit_runs.py)
(E) FUTR3  exists today, listed 2025 -> never in the period; PRE3 bars before its official listing date -> cut
"""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from lmf_quant.backtest import execution_rules as xr
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.enums import AssetClass, Frequency, InstrumentType
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.service import MarketDataService
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import DataProvider
from lmf_quant.factors.config import ScoreConfig
from lmf_quant.research.factor_study import FactorStudy, run_factor_study
from lmf_quant.services import instruments as ins
from lmf_quant.services.universes import import_attributes, import_membership
from tests.comparison import assert_identical_bits

pytestmark = pytest.mark.integration
SRC = "test fixture (synthetic)"
TODAY = date(2026, 9, 1)
START, END = "2015-01-05", "2024-06-28"
PRICE_ON = {"criterion": "price", "op": ">", "value": 0}
CANDIDATES = ["OLD3", "LATE3", "DATA3", "GONE3", "FLIP3", "HOLE3", "FUTR3", "PRE3"]


def _bars(start: str, end: str, seed: int, scale=None, holes=()) -> pd.DataFrame:
    days = pd.bdate_range(start, end, tz="UTC")
    for a, b in holes:
        days = days[(days < pd.Timestamp(a, tz="UTC")) | (days > pd.Timestamp(b, tz="UTC"))]
    rng = np.random.default_rng(seed)
    c = 20 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, len(days))))
    if scale:
        c = np.where((days >= pd.Timestamp(scale[0], tz="UTC")) & (days <= pd.Timestamp(scale[1], tz="UTC")), c * scale[2], c)
    return pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "adj_close": np.nan,
                         "volume": 1e5, "dividends": 0.0, "split_ratio": 1.0}, index=days)


@pytest.fixture(scope="module")
def world(db_engine):
    from sqlalchemy.orm import Session

    conn = db_engine.connect()
    trans = conn.begin()
    s = Session(bind=conn, join_transaction_mode="create_savepoint", expire_on_commit=False)
    prov = DataProvider(code="csv", name="CSV import")
    s.add(prov)
    s.flush()

    def listing(ticker, isin, listed, delisted, bars, seed, meta=None, **kw):
        sec = ins.ensure_security(s, isin=isin, name=f"{ticker} Co (synthetic)", source=SRC)
        a = ins.create_listing(s, ticker=ticker, venue="BVMF", currency="BRL", instrument_type=InstrumentType.STOCK,
                               instrument_type_source=SRC, security=sec, listed_at=listed, delisted_at=delisted,
                               provider_id=prov.id, provider_symbol=ticker)
        a.asset_class = AssetClass.EQUITY.value
        if meta:
            a.metadata_ = {**(a.metadata_ or {}), **meta}
        repo.upsert_bars(s, a.id, "1d", prov.id, _bars(*bars, seed=seed, **kw))
        return a

    w = SimpleNamespace(s=s)
    w.old = listing("OLD3", "BROLD3000001", date(2010, 1, 4), None, ("2012-01-02", "2024-12-30"), 1)
    w.late = listing("LATE3", "BRLATE300001", date(2020, 3, 16), None, ("2020-03-16", "2024-12-30"), 2)
    w.data = listing("DATA3", "BRDATA300001", date(2018, 1, 2), None, ("2019-03-15", "2024-12-30"), 3)
    w.gone = listing("GONE3", "BRGONE300001", date(2012, 1, 2), date(2023, 6, 29), ("2012-01-02", "2023-06-29"), 4)
    w.flip = listing("FLIP3", "BRFLIP300001", date(2012, 1, 2), None, ("2012-01-02", "2024-12-30"), 5,
                     scale=("2018-01-02", "2018-12-28", 0.4))
    w.hole = listing("HOLE3", "BRHOLE300001", date(2012, 1, 2), None, ("2012-01-02", "2024-12-30"), 6,
                     holes=[("2017-03-01", "2017-06-30")])
    w.ren = listing("RENM3", "BRRENM300001", date(2012, 1, 2), None, ("2012-01-02", "2024-12-30"), 7)
    ins.change_ticker(s, w.ren, "RENN3", date(2019, 1, 7), source=SRC)
    w.pred = listing("PRED3", "BRPRED300001", date(2012, 1, 2), date(2019, 12, 30), ("2012-01-02", "2019-12-30"), 8)
    w.succ = listing("SUCC3", "BRSUCC300001", date(2020, 1, 2), None, ("2020-01-02", "2024-12-30"), 9)
    w.futr = listing("FUTR3", "BRFUTR300001", date(2025, 1, 2), None, ("2025-01-02", "2025-12-30"), 10)
    w.pre = listing("PRE3", "BRPRE3000001", date(2021, 2, 1), None, ("2019-01-02", "2024-12-30"), 11,
                    meta={"listed_at_source": {"kind": "evidenced_listing", "source": "exchange notice (synthetic)"}})
    w.sect = listing("SECT3", "BRSECT300001", date(2012, 1, 2), None, ("2012-01-02", "2024-12-30"), 12)
    s.flush()
    w.run = lambda assets=None, universe=None, rules=None, **extra: BacktestRunner(
        s, MarketDataService(s, ProviderRegistry([]), today=TODAY), execution_rules=rules).run(
        cfg(assets or CANDIDATES, universe=universe, **extra), persist=False)
    w.base = w.run()
    w.base_v9 = w.run(rules=xr.RULES_V9)
    yield w
    s.close()
    trans.rollback()
    conn.close()


def cfg(assets, universe=None, start=START, end=END, **extra) -> BacktestConfig:
    return BacktestConfig.model_validate({
        "assets": assets, "strategy": "BUY_AND_HOLD", "parameters": {}, "start_date": start, "end_date": end,
        "initial_capital": 100000, "commission": 0.0005, "slippage": 0.0005, "currency": "BRL", "risk_free": 0.0,
        "fractional_shares": True, "portfolio": {"method": "equal_weight", "rebalance": "M"},
        "universe": universe or {"type": "dynamic", "rebalance": "M", "filters": [PRICE_ON]}, **extra})


def selections(out) -> dict[str, dict]:
    return {x["date"][:10]: x for x in out.backtest.data_snapshot["universe"]["selections"]}


def first_member(out, sym) -> str:
    return min(d for d, x in selections(out).items() if sym in x["members"])


def last_member(out, sym) -> str:
    return max(d for d, x in selections(out).items() if sym in x["members"])


def first_weight(out, sym) -> str:
    w = out.engine.weights[sym]
    return w[w > 0].index[0].date().isoformat()


# --- (1) (2) (3) entry -----------------------------------------------------------------------------------------------

def test_1_asset_existing_before_the_start_is_a_member_from_the_first_selection(world):
    assert first_member(world.base, "OLD3") < START             # the first selection, in the warm-up before the start
    assert first_weight(world.base, "OLD3") <= "2015-01-06"     # held from the first bars of the period
    assert "OLD3" not in world.base.backtest.data_snapshot["universe"]["survivorship"]["listed_after_start"]


def test_2_listed_after_the_start_enters_at_the_first_selection_after_its_first_bar(world):
    """Study from 2015, listed 2020-03-16: excluded on 2020-03-02 ("not trading"), member on 2020-04-01, held from T+1."""
    sel = selections(world.base)
    assert "LATE3" in sel["2020-03-02"]["excluded"]["not trading"]["symbols"]
    assert first_member(world.base, "LATE3") == "2020-04-01"
    assert first_weight(world.base, "LATE3") == "2020-04-02"    # decided at the close of 04-01, executed at T+1
    survivorship = world.base.backtest.data_snapshot["universe"]["survivorship"]
    assert "LATE3" in survivorship["listed_after_start"]        # the universe is not limited to who exists on the start date
    late = world.base.backtest.data_snapshot["late_entry"]["late_assets"]["LATE3"]
    assert late["first_bar"].startswith("2020-03-16") and late["listed_at"] == "2020-03-16"


def test_3_listed_before_but_data_only_later_never_enters_before_the_data(world):
    """Listed 2018-01-02, first bar 2019-03-15: no selection before 2019-04-01, no weight before 2019-04-02."""
    sel = selections(world.base)
    assert "DATA3" in sel["2019-03-01"]["excluded"]["not trading"]["symbols"]
    assert "DATA3" in sel["2018-02-01"]["excluded"]["not trading"]["symbols"]
    assert first_member(world.base, "DATA3") == "2019-04-01" and first_weight(world.base, "DATA3") == "2019-04-02"
    assert world.base.engine.weights["DATA3"].loc[:"2019-04-01"].eq(0).all()
    late = world.base.backtest.data_snapshot["late_entry"]["late_assets"]["DATA3"]
    assert late["first_bar"].startswith("2019-03-15") and late["listed_at"] == "2018-01-02"


# --- (4) delisted ----------------------------------------------------------------------------------------------------

def test_4_delisted_during_the_period_is_not_selected_after_its_last_valid_date(world):
    """Delisted 2023-06-29. Selection of 2023-07-03 (2 sessions later, inside stale_bars): rules_v10 excludes it with reason
    ``delisted``; the position became cash at the last price on 06-29 and the portfolio is fully invested again at T+1."""
    out = world.base
    sel = selections(out)
    assert "GONE3" in sel["2023-06-01"]["members"]
    assert "GONE3" not in sel["2023-07-03"]["members"]
    assert sel["2023-07-03"]["excluded"]["delisted"]["symbols"] == ["GONE3"]
    assert last_member(out, "GONE3") == "2023-06-01"
    w = out.engine.weights["GONE3"]
    assert w.loc["2023-06-28"] > 0 and w.loc["2023-06-29":].eq(0).all()
    assert out.backtest.data_snapshot["universe"]["survivorship"]["delisted_or_stopped"].count("GONE3") == 1
    assert any(x["code"] == "delisted" and "GONE3" in x["message"] for x in out.warnings)
    assert out.engine.timeseries["gross_exposure"].loc["2023-07-05"] > 0.99     # its share is reinvested, not lost


def test_4_rules_v9_keeps_the_legacy_selection_that_left_the_share_in_cash(world):
    """The defect the new version corrects, preserved for runs of rules_v9 and older: the delisted asset stayed a member for
    a month and the target on it was ignored (25% in cash in this world until 2023-08-01)."""
    out = world.base_v9
    assert "GONE3" in selections(out)["2023-07-03"]["members"]
    assert "delisted" not in selections(out)["2023-07-03"]["excluded"]
    assert out.engine.timeseries["gross_exposure"].loc["2023-07-05"] < 0.90
    assert out.backtest.data_snapshot["execution_rules"]["version"] == "rules_v9"


def test_4_the_selection_on_the_delisting_day_itself_is_not_a_look_ahead(world):
    """On its last date the listing still trades: nothing excludes it (a rule with <= would use tomorrow's silence)."""
    day = world.gone.delisted_at
    runner = BacktestRunner(world.s, MarketDataService(world.s, ProviderRegistry([]), today=TODAY))
    idx = pd.DatetimeIndex(pd.to_datetime([day.isoformat(), "2023-06-30"]), tz="UTC")
    panel = runner._delisted_panel([world.gone], idx, ["GONE3"])
    assert panel["GONE3"].tolist() == [False, True]


# --- (5) eligibility lost and recovered ------------------------------------------------------------------------------

def test_5_loses_and_recovers_eligibility_by_a_filter(world):
    """FLIP3 trades at 40% of its level throughout 2018: out by the price filter on the 2018 selections, back on 2019-01-01."""
    level = round(float(_bars("2012-01-02", "2024-12-30", 5).loc["2017-12-29", "close"]) * 0.7, 2)
    uni = {"type": "dynamic", "rebalance": "M", "filters": [{"criterion": "price", "op": ">=", "value": level}]}
    out = world.run(["OLD3", "FLIP3"], universe=uni)
    sel = selections(out)
    assert "FLIP3" in sel["2017-12-01"]["members"]
    assert "FLIP3" not in sel["2018-02-01"]["members"] and "FLIP3" not in sel["2018-12-03"]["members"]
    assert "FLIP3" in sel["2018-02-01"]["excluded"][f"filter price >= {level}"]["symbols"]
    assert "FLIP3" in sel["2019-01-01"]["members"]
    w = out.engine.weights["FLIP3"]
    assert w.loc["2018-03-01":"2018-12-28"].eq(0).all() and w.loc["2019-02-01"] > 0


def test_5_loses_and_recovers_eligibility_by_membership(world):
    import_membership(world.s, "F03SET", b"symbol,start_date,end_date\nOLD3,2015-01-02,\nHOLE3,2015-01-02,2015-12-30\n"
                                         b"HOLE3,2018-01-02,\n", "index (synthetic)")
    out = world.run(["OLD3", "HOLE3"], universe={"type": "membership", "membership_set": "F03SET", "rebalance": "M"})
    sel = selections(out)
    assert "HOLE3" in sel["2015-12-01"]["members"]
    assert "HOLE3" in sel["2016-02-01"]["excluded"]["not a member of the set"]["symbols"]
    assert "HOLE3" not in sel["2017-12-01"]["members"] and "HOLE3" in sel["2018-02-01"]["members"]


# --- (6) incomplete history ------------------------------------------------------------------------------------------

def test_6_incomplete_history_is_not_filled_and_not_selected_while_silent(world):
    """No bars 2017-03-01 .. 2017-06-30: the 04-03 .. 06-01 selections say "not trading", it returns on 07-03; no bar is made up
    and nothing is bought or sold on a date without a bar."""
    out = world.base
    sel = selections(out)
    for day in ("2017-04-03", "2017-05-01", "2017-06-01"):
        assert "HOLE3" in sel[day]["excluded"]["not trading"]["symbols"], day
    assert "HOLE3" in sel["2017-07-03"]["members"]
    bars = MarketDataService(world.s, ProviderRegistry([]), today=TODAY).get_bars(world.hole, Frequency.D1,
                                                                                date(2017, 2, 1), date(2017, 7, 31))
    silent = bars.loc["2017-03-01":"2017-06-30"]
    assert silent.empty, "a bar was created inside the hole"
    t = out.engine.trades
    inside = t[(t["symbol"] == "HOLE3") & (t["entry_ts"] >= pd.Timestamp("2017-03-01", tz="UTC"))
               & (t["entry_ts"] <= pd.Timestamp("2017-06-30", tz="UTC"))]
    assert inside.empty


# --- (7) ticker change -----------------------------------------------------------------------------------------------

def test_7_ticker_change_of_one_listing_is_one_asset_in_the_whole_period(world):
    """RENM3 became RENN3 on 2019-01-07 (same listing): either name resolves to the listing, and it is a member on both sides."""
    out = world.run(["RENM3", "OLD3"])
    assert "RENM3" in selections(out)["2018-12-03"]["members"] and "RENM3" in selections(out)["2019-02-01"]["members"]
    assert {x["symbol"]: x["listing"]["listing_id"] for x in out.backtest.data_snapshot["assets"]}["RENM3"] == world.ren.id


def test_7_predecessor_listing_is_not_stitched_limitation(world):
    """LIMITATION: PRED3 -> SUCC3 (another ISIN, another listing of one business) are
    NOT linked. History does not carry over: SUCC3 needs its OWN 60 bars, nothing fills the gap."""
    uni = {"type": "dynamic", "rebalance": "M", "filters": [{"criterion": "history", "op": ">=", "value": 60}]}
    out = world.run(["PRED3", "SUCC3", "OLD3"], universe=uni)
    sel = selections(out)
    assert "PRED3" in sel["2019-12-02"]["members"] and "PRED3" not in sel["2020-01-01"]["members"]
    assert "filter history >= 60.0" in sel["2020-02-03"]["excluded"] or "filter history >= 60" in sel["2020-02-03"]["excluded"]
    assert first_member(out, "SUCC3") == "2020-04-01"
    assert out.engine.weights["SUCC3"].loc[:"2020-04-01"].eq(0).all()


# --- (8) available today, not on the date evaluated --------------------------------------------------------------------

def test_8_data_available_today_but_not_on_the_date_evaluated_is_not_used(world):
    """A sector valid from 2016-01-04 but published on 2018-02-15: DATA NOT AVAILABLE on the 2018-02-01 selection although the
    database holds it today; member on 2018-03-01."""
    import_attributes(world.s, b"symbol,attribute,valid_from,value,available_at,availability_evidence\n"
                               b"SECT3,f03sector,2016-01-04,Energy,2018-02-15,gazette 2018-02-15 (synthetic)\n", "registry")
    uni = {"type": "dynamic", "rebalance": "M", "filters": [{"criterion": "f03sector", "op": "in", "value": ["energy"]}]}
    out = world.run(["SECT3", "OLD3"], universe=uni)
    sel = selections(out)
    assert sel["2018-02-01"]["members"] == []
    assert "SECT3" in sel["2018-02-01"]["excluded"]["no data: f03sector"]["symbols"]
    assert sel["2018-03-01"]["members"] == ["SECT3"]


# --- (E) what exists today and did not exist then ----------------------------------------------------------------------

def test_e_asset_of_today_never_appears_before_it_existed(world):
    """FUTR3 listed 2025 with bars today: left out of a period ending 2024-06, and stated; PRE3 has provider bars from 2019 but an
    evidenced listing date of 2021-02-01: nothing before it."""
    out = world.base
    assert not any("FUTR3" in x["members"] or "FUTR3" in x["short_members"] for x in selections(out).values())
    assert "FUTR3" in out.backtest.data_snapshot["universe"]["survivorship"]["unresolved_candidates"]
    assert "FUTR3" not in out.engine.weights.columns
    assert first_member(out, "PRE3") == "2021-02-01" and first_weight(out, "PRE3") == "2021-02-02"


def test_e_the_universe_is_not_the_list_of_today(world):
    """GONE3 is not active today and is a member while it traded; LATE3 did not exist on the start date and is a member later."""
    assert world.gone.is_active is False or world.gone.delisted_at is not None
    ever = world.base.backtest.data_snapshot["universe"]["ever_members"]
    assert {"GONE3", "LATE3", "DATA3", "OLD3"} <= set(ever)


# --- no look-ahead, whole run --------------------------------------------------------------------------------------------

def test_no_future_in_the_selections_of_a_truncated_run(world):
    """Ending the run on 2021-06-30 gives the same selections and weights up to the end: what happens afterwards (GONE3's
    delisting in 2023, FUTR3's listing) leaves no trace in the earlier decisions."""
    short = world.run(end="2021-06-30")
    full, cut = selections(world.base), selections(short)
    assert cut and all(full[d]["members"] == x["members"] and full[d]["excluded"] == x["excluded"] for d, x in cut.items())
    a, b = world.base.engine.weights.loc[:"2021-06-29"], short.engine.weights.loc[:"2021-06-29"]
    assert_identical_bits(a[b.columns], b, "weights up to the cut")


def test_factor_study_universe_follows_the_same_rules(world):
    """The study path (``universe_inputs``): a late asset has no score before its bars, a delisted one none after."""
    study = FactorStudy(score=ScoreConfig.model_validate({"factors": [{"name": "momentum", "window": 21, "skip": 0}]}), quantiles=2)
    runner = BacktestRunner(world.s, MarketDataService(world.s, ProviderRegistry([]), today=TODAY))
    res = run_factor_study(runner, cfg(["OLD3", "LATE3", "GONE3", "FLIP3"]).model_copy(update={"universe": None}), study)
    eligible = {p["date"][:10]: p["eligible"] for p in res["periods"]}
    assert eligible["2020-03-02"] == 3 and eligible["2020-04-01"] == 4      # OLD3, GONE3, FLIP3; LATE3 from its first selection
    assert eligible["2023-06-01"] == 4 and eligible["2023-07-03"] == 3      # GONE3 delisted 2023-06-29
