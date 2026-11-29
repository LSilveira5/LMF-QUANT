"""B4.2b SY (DB-free): rate + spread synthetic contracts (SY1) and the declared history splice (SY2).

SY1: hand-computed accruals against the published conventions (BUS/252 exponential, CDI % per business day, IPCA pro rata
between 15ths), labels in the user's format, point in time (the value at t does not move when later index publications are
added, corrupted or removed). SY2: the pure splice (``backtest.history_splice``): level continuity at the cut, proxy returns
before / asset returns after, drag, dividends at the cut, truncation, errors. Config: a configuration without the new field
is bit-identical (dump, canonical JSON, hash), the field validates and enters the hash only when set. Comparison: the caveat
dimension appears only when a run declares a splice."""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError as PydanticValidationError

from lmf_quant.analytics.comparison import DIMENSION_KEYS, RunRecord, comparability
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.history_splice import splice_bars
from lmf_quant.core.errors import DataUnavailableError, ValidationError
from lmf_quant.data.availability import DEFAULT_DAILY, SERIES_PUBLICATION
from lmf_quant.data.data_tier import bar_providers, data_tier
from lmf_quant.fixed_income import synthetic as syn
from lmf_quant.fixed_income.calendar import BrazilCalendar
from lmf_quant.research.experiment import ResearchSpec

pytestmark = pytest.mark.strategy_research
CAL = BrazilCalendar()


# --- SY1: contracts and labels ------------------------------------------------------------------------------------------

def test_labels_in_the_users_format():
    assert syn.IndexedTerms("CDI", date(2024, 1, 2), date(2030, 1, 2), cdi_mode="spread", spread_pct=3.0).label == \
        "CDI + 3,00% a.a."
    assert syn.IndexedTerms("IPCA", date(2024, 1, 2), date(2030, 1, 2), spread_pct=5.0).label == "IPCA + 5,00% a.a."
    assert syn.IndexedTerms("CDI", date(2024, 1, 2), date(2030, 1, 2), cdi_mode="percent", cdi_pct=110).label == \
        "110% do CDI"
    assert syn.IndexedTerms("PRE", date(2024, 1, 2), date(2030, 1, 2), rate_pct=12.0).label == "12,00% a.a."


@pytest.mark.parametrize("kw", [dict(rate_pct=None), dict(rate_pct=100.0), dict(rate_pct=-20.0),
                                dict(rate_pct=12.0, spread_pct=1.0), dict(rate_pct=12.0, cdi_mode="spread")])
def test_prefixed_terms_are_validated(kw):
    with pytest.raises(ValidationError):
        syn.IndexedTerms("PRE", date(2024, 1, 2), date(2025, 1, 2), **kw)


def test_rate_pct_is_refused_outside_prefixed():
    with pytest.raises(ValidationError):
        syn.IndexedTerms("IPCA", date(2024, 1, 2), date(2025, 1, 2), spread_pct=6.0, rate_pct=1.0)


def test_metadata_of_cdi_and_ipca_keeps_its_exact_keys_and_prefixed_adds_its_rate():
    cdi = syn.IndexedTerms("CDI", date(2024, 1, 2), date(2025, 1, 2), cdi_mode="spread", spread_pct=3.0)
    assert set(cdi.metadata()) == {"synthetic", "indexer", "cdi_mode", "cdi_pct", "spread_pct", "rate_label", "coupons"}
    pre = syn.IndexedTerms("PRE", date(2024, 1, 2), date(2025, 1, 2), rate_pct=12.0)
    assert pre.metadata()["rate_pct"] == 12.0
    assert syn.IndexedTerms.from_metadata(pre.metadata(), pre.issue, pre.maturity, pre.face) == pre


def test_prefixed_accrual_hand_computed():
    """12% a.a. from 2024-01-02: January 2024 has 22 national business days from the 2nd (the 1st is a holiday) ->
    V(2024-02-01) = 1000 * 1.12^(22/252); Carnival 2024 (Feb 12-13) does not accrue."""
    t = syn.IndexedTerms("PRE", date(2024, 1, 2), date(2025, 1, 2), rate_pct=12.0)
    s = syn.pre_accrual(t, [date(2024, 1, 2), date(2024, 2, 1), date(2024, 2, 9), date(2024, 2, 14)])
    assert s.values[0] == 1000.0
    assert s.values[1] == pytest.approx(1000 * 1.12 ** (22 / 252), rel=1e-15)
    # Feb 1 -> Feb 9: 6 business days (1,2,5,6,7,8); Feb 9 -> 14: only Feb 9 (12, 13 Carnival; 10, 11 weekend)
    assert s.values[2] == pytest.approx(1000 * 1.12 ** (28 / 252), rel=1e-15)
    assert s.values[3] == pytest.approx(1000 * 1.12 ** (29 / 252), rel=1e-15)
    assert s.projected == [0, 0, 0, 0] and s.stopped is None
    assert syn.accrual(t, [date(2024, 2, 1)], None, None).values == [s.values[1]]


def test_cdi_plus_spread_hand_computed():
    """CDI + 3% a.a.: factor per business day (1 + cdi) * 1.03^(1/252); everything published one minute after its date."""
    from lmf_quant.data.availability import Publication

    days = [date(2023, 12, 29), date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4), date(2024, 1, 5)]
    cdi = pd.Series([0.03, 0.04, 0.05, 0.045, 0.043], index=pd.DatetimeIndex(days))     # a value before the issue
    t = syn.IndexedTerms("CDI", date(2024, 1, 2), date(2025, 1, 2), cdi_mode="spread", spread_pct=3.0)
    early = Publication(0, pd.Timedelta(minutes=1))
    s = syn.cdi_accrual(t, [date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 5)], cdi, early)
    k = 1.03 ** (1 / 252)
    assert s.values[0] == 1000.0
    assert s.values[1] == pytest.approx(1000 * 1.0004 * k, rel=1e-15)
    assert s.values[2] == pytest.approx(1000 * 1.0004 * 1.0005 * 1.00045 * k ** 3, rel=1e-15)


def _cdi(seed=3):
    days = [d.date() for d in pd.date_range("2023-11-01", "2025-06-30") if CAL.is_business_day(d.date())]
    return pd.Series(0.045 + np.random.default_rng(seed).normal(0, 0.002, len(days)), index=pd.DatetimeIndex(days))


def _ipca(seed=4):
    months = pd.date_range("2023-01-01", "2025-06-01", freq="MS")
    return pd.Series(np.round(0.4 + np.random.default_rng(seed).normal(0, 0.3, len(months)), 2), index=months)


@pytest.mark.parametrize("indexer", ["CDI", "IPCA"])
def test_point_in_time_later_publications_added_corrupted_or_removed(indexer):
    """The value at t uses only what was published by t (platform rule): every later observation added, corrupted (x100)
    or removed leaves the bars up to t bit-identical."""
    t_end = date(2024, 9, 30)
    if indexer == "CDI":
        t = syn.IndexedTerms("CDI", date(2024, 1, 2), date(2025, 7, 1), cdi_mode="spread", spread_pct=3.0)
        obs, pub = _cdi(), DEFAULT_DAILY
    else:
        t = syn.IndexedTerms("IPCA", date(2024, 1, 15), date(2025, 7, 15), spread_pct=5.0)
        obs, pub = _ipca(), SERIES_PUBLICATION["IPCA"]
    dates = syn.bar_dates(t.issue, t.maturity, t_end)
    ref = syn.accrual(t, dates, obs, pub)
    assert len(ref.dates) == len(dates) and ref.stopped is None
    # the first instant after t_end at which a further observation becomes known (by the rule)
    known = obs.index[obs.index <= pd.Timestamp(t_end)]
    later = obs.index[obs.index > pd.Timestamp(t_end) - pd.Timedelta(days=70)]     # incl. values not yet published at t_end
    used_until = pd.Timestamp(t_end)          # the valuation instant of the last bar: 00:00 UTC of t_end
    from lmf_quant.data.availability import available_at
    avail = available_at(obs.index, pub)
    unpublished = obs.index[(avail > used_until.tz_localize("UTC")) | avail.isna()]
    assert len(unpublished) and len(known)
    corrupted = obs.copy()
    corrupted[corrupted.index.isin(unpublished)] *= 100.0
    removed = obs[~obs.index.isin(unpublished)]
    for variant in (corrupted, removed):
        got = syn.accrual(t, dates, variant, pub)
        assert got.values == ref.values and got.dates == ref.dates, indexer
    assert len(later)


def test_descriptor_only_for_synthetic_model_listings():
    meta = {"price_basis": "model", "model": {"synthetic": True, "indexer": "CDI", "rate_label": "CDI + 3,00% a.a.",
                                              "issue_date": "2015-01-02"}}
    assert syn.descriptor(meta, date(2099, 12, 30)) == {"kind": "synthetic_accrual", "indexer": "CDI",
                                                         "rate_label": "CDI + 3,00% a.a.", "issue_date": "2015-01-02",
                                                         "maturity": "2099-12-30"}
    assert "maturity" not in syn.descriptor(meta)
    assert syn.descriptor({"price_basis": "model", "model": {"curve": "BR_PRE"}}) is None    # curve-marked PRE bond
    assert syn.descriptor({"model": {"synthetic": True}}) is None and syn.descriptor(None) is None


# --- SY2: the pure splice -------------------------------------------------------------------------------------------------

def _frame(days, close, div=None):
    idx = pd.DatetimeIndex([pd.Timestamp(d, tz="UTC") for d in days], name="ts")
    c = np.asarray(close, float)
    return pd.DataFrame({"open": c * 0.99, "high": c * 1.01, "low": c * 0.98, "close": c, "adj_close": c,
                         "volume": 1000.0, "dividends": np.asarray(div if div is not None else [0.0] * len(c), float),
                         "split_ratio": 1.0}, index=idx)


D = [date(2021, 2, 22), date(2021, 2, 23), date(2021, 2, 24), date(2021, 2, 25), date(2021, 2, 26), date(2021, 3, 1)]
PROXY = _frame(D, [100.0, 102.0, 101.0, 104.0, 105.0, 107.0], div=[0, 0, 0.5, 0, 0, 0])
ASSET = _frame(D[3:], [10.0, 11.0, 12.0], div=[0.3, 0, 0])


def test_splice_level_continuity_proxy_returns_before_asset_after():
    out, used, rec = splice_bars("FUND", "IDX", ASSET, PROXY, date(2021, 2, 25), date(2021, 2, 22), None)
    assert list(out.index.date) == D
    c = out["close"].to_numpy()
    k = 10.0 / 104.0                                  # P_asset(cut) / P_proxy(anchor = cut date)
    assert c[:3] == pytest.approx([100 * k, 102 * k, 101 * k], rel=1e-15)
    assert c[3:] == pytest.approx([10.0, 11.0, 12.0], rel=0)
    assert c[2] / c[3] == pytest.approx(101.0 / 104.0, rel=1e-15)        # level-continuous: the proxy's return into the cut
    assert c[4] / c[3] == 11.0 / 10.0                                    # the asset's own return after it
    assert out["open"].iloc[0] == pytest.approx(99.0 * k) and np.isnan(out["volume"].iloc[:3]).all()
    assert np.isnan(out["adj_close"].iloc[:3]).all() and (out["split_ratio"].iloc[:3] == 1.0).all()
    assert out["dividends"].iloc[2] == pytest.approx(0.5 * k)            # the proxy's dividend scaled with its prices
    assert out["dividends"].iloc[3] == 0.0 and rec["asset_dividend_at_cut_dropped"] == 0.3
    assert rec["cut_bar"].startswith("2021-02-25") and rec["anchor_bar"].startswith("2021-02-25")
    assert rec["proxy_bars_used"] == 3 and rec["level_ratio"] == k and rec["drag_modelled"] is False
    assert list(used.index.date) == D[:4]                                # the proxy bars used (anchor included)
    # the asset's own bars are untouched (no mutation of the input)
    assert ASSET["dividends"].iloc[0] == 0.3


def test_splice_total_return_ratio_of_the_proxy_is_preserved():
    from lmf_quant.core.enums import PriceAdjustment
    from lmf_quant.data.adjustments import apply_price_adjustment

    out, _, _ = splice_bars("FUND", "IDX", ASSET, PROXY, date(2021, 2, 25), date(2021, 2, 22), None)
    tr = apply_price_adjustment(out, PriceAdjustment.TOTAL_RETURN).bars["close"]
    ptr = apply_price_adjustment(PROXY, PriceAdjustment.TOTAL_RETURN).bars["close"]
    assert (tr.iloc[1:4].to_numpy() / tr.iloc[:3].to_numpy()) == pytest.approx(
        ptr.iloc[1:4].to_numpy() / ptr.iloc[:3].to_numpy(), rel=1e-12)


def test_splice_annual_drag_act365():
    out, _, rec = splice_bars("FUND", "IDX", ASSET, PROXY, date(2021, 2, 25), date(2021, 2, 22), 0.01)
    k = 10.0 / 104.0
    assert out["close"].iloc[0] == pytest.approx(100 * k * 0.99 ** (-3 / 365), rel=1e-14)      # 3 days before the cut
    assert out["close"].iloc[2] == pytest.approx(101 * k * 0.99 ** (-1 / 365), rel=1e-14)
    assert rec["drag_modelled"] and rec["annual_drag"] == 0.01 and "ACT/365" in rec["drag_convention"]


def test_the_cut_bar_dividend_is_the_proxys_on_the_anchor_scaled():
    """Audit L4, hand-computed: the proxy pays 0.4 on the anchor dated the cut date; the asset's own 0.3 on its cut bar is
    dropped and replaced by 0.4 x P_asset(cut) / P_proxy(anchor) = 0.4 x 10 / 104."""
    proxy = _frame(D, [100.0, 102.0, 101.0, 104.0, 105.0, 107.0], div=[0, 0, 0, 0.4, 0, 0])
    out, _, rec = splice_bars("FUND", "IDX", ASSET, proxy, date(2021, 2, 25), date(2021, 2, 22), 0.03)
    assert out["dividends"].iloc[3] == pytest.approx(0.4 * 10.0 / 104.0, rel=1e-15)
    assert rec["asset_dividend_at_cut_dropped"] == 0.3
    from lmf_quant.core.enums import PriceAdjustment
    from lmf_quant.data.adjustments import apply_price_adjustment
    tr = apply_price_adjustment(out, PriceAdjustment.TOTAL_RETURN).bars["close"]
    ptr = apply_price_adjustment(proxy, PriceAdjustment.TOTAL_RETURN).bars["close"]
    # the total return INTO the cut bar is the proxy's (its dividend on the anchor included), minus one day of drag
    assert tr.iloc[3] / tr.iloc[2] == pytest.approx(ptr.iloc[3] / ptr.iloc[2] * 0.97 ** (1 / 365), rel=1e-12)


def test_splice_cut_on_a_non_session_and_anchor_before_the_cut():
    asset = _frame([date(2021, 3, 1)], [20.0])
    proxy = PROXY.iloc[:5]                               # no proxy bar on 2021-03-01: anchor = 2021-02-26
    out, _, rec = splice_bars("FUND", "IDX", asset, proxy, date(2021, 2, 27), date(2021, 2, 22), None)
    assert rec["cut_bar"].startswith("2021-03-01") and rec["anchor_bar"].startswith("2021-02-26")
    assert out["close"].iloc[4] == pytest.approx(20.0, rel=1e-15)        # flat into the cut: the proxy did not move
    assert out["dividends"].iloc[5] == 0.0


def test_splice_returns_before_the_cut_ignore_the_asset_after_it():
    """Truncation / corruption: the bars before the cut depend on the asset only through its close AT the cut."""
    ref, _, _ = splice_bars("FUND", "IDX", ASSET, PROXY, date(2021, 2, 25), date(2021, 2, 22), 0.02)
    corrupted = ASSET.copy()
    corrupted.iloc[1:, corrupted.columns.get_loc("close")] *= 1000.0
    for variant in (corrupted, ASSET.iloc[:1]):
        got, _, _ = splice_bars("FUND", "IDX", variant, PROXY, date(2021, 2, 25), date(2021, 2, 22), 0.02)
        assert got["close"].iloc[:4].tolist() == ref["close"].iloc[:4].tolist()
    later = PROXY.copy()
    later.iloc[4:, later.columns.get_loc("close")] *= 7.0              # proxy bars after the cut are never used
    got, _, _ = splice_bars("FUND", "IDX", ASSET, later, date(2021, 2, 25), date(2021, 2, 22), 0.02)
    assert got.equals(ref)


def test_splice_window_after_the_cut_uses_no_proxy_bar():
    out, used, rec = splice_bars("FUND", "IDX", ASSET, PROXY.iloc[4:], date(2021, 2, 25), date(2021, 2, 26), None)
    assert list(out.index.date) == D[4:] and rec["proxy_bars_used"] == 0 and used.empty and "note" in rec


def test_splice_errors():
    with pytest.raises(DataUnavailableError, match="no bar on/after"):
        splice_bars("FUND", "IDX", ASSET, PROXY, date(2021, 3, 2), date(2021, 2, 22), None)
    with pytest.raises(DataUnavailableError, match="no bar on/after"):
        splice_bars("FUND", "IDX", None, PROXY, date(2021, 2, 25), date(2021, 2, 22), None)
    with pytest.raises(DataUnavailableError, match="no finite positive"):
        splice_bars("FUND", "IDX", ASSET, PROXY.iloc[4:], date(2021, 2, 25), date(2021, 2, 22), None)


# --- config: opt-in, out of every hash while unset ------------------------------------------------------------------------

BASE = {"assets": ["FUND", "IDX"], "strategy": "BUY_AND_HOLD", "start_date": "2020-01-02", "end_date": "2021-12-30",
        "initial_capital": 100000, "commission": 0.0, "slippage": 0.0}
SPLICE = {"FUND": {"proxy": "idx2", "cut_date": "2021-03-01", "annual_drag": 0.005}}


def test_a_config_without_splices_dumps_and_hashes_as_before():
    plain = BacktestConfig(**BASE)
    assert "history_splices" not in plain.model_dump() and "history_splices" not in plain.model_dump(mode="json")
    assert "history_splices" not in json.loads(plain.canonical_json())
    assert BacktestConfig(**BASE, history_splices={}).config_hash() == plain.config_hash()
    assert BacktestConfig(**BASE, history_splices=None).model_dump(mode="json") == plain.model_dump(mode="json")
    spec = ResearchSpec(config=plain)
    assert ResearchSpec(config=BacktestConfig(**BASE, history_splices={})).spec_hash() == spec.spec_hash()
    # the stored configuration of an older run validates and rehashes identically
    assert BacktestConfig.model_validate(plain.model_dump(mode="json")).config_hash() == plain.config_hash()


PIN_BASE = {"assets": ["PETR4", "VALE3"], "strategy": "SMA_CROSSOVER", "parameters": {"fast_period": 20, "slow_period": 50},
            "start_date": "2018-01-02", "end_date": "2024-12-30", "initial_capital": 100000, "commission": 0.0005,
            "slippage": 0.0005, "currency": "BRL", "benchmark": "IBOV", "risk_free": "CDI"}
PIN_BASE_HASH = "5d39757eda5d77c4d5719a4659ad5ba7041af622737ccd1605c0ddfc515ef11c"     # tests/unit/test_hash_pins.py "base"


def test_the_literal_pins_would_kill_a_leak_of_the_unset_field():
    """Mutation proof of LATE_UNSET_FIELDS (run without editing the shared config module): the pinned 'base' hash holds,
    and the same canonical JSON WITH ``"history_splices": null`` - what a dump without ``_drop_unset_late_fields`` would
    give - hashes to something else, so tests/unit/test_hash_pins.py would fail."""
    import hashlib

    cfg = BacktestConfig(**PIN_BASE)
    assert cfg.config_hash() == PIN_BASE_HASH
    leaked = {**json.loads(cfg.canonical_json()), "history_splices": None}
    text = json.dumps(leaked, sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(text.encode()).hexdigest() != PIN_BASE_HASH


def test_a_splice_enters_the_hash_and_the_stored_config():
    with_splice = BacktestConfig(**BASE, history_splices=SPLICE)
    d = with_splice.model_dump(mode="json")
    assert d["history_splices"] == {"FUND": {"proxy": "IDX2", "cut_date": "2021-03-01", "annual_drag": 0.005}}
    assert with_splice.config_hash() != BacktestConfig(**BASE).config_hash()
    assert BacktestConfig.model_validate(d).config_hash() == with_splice.config_hash()       # stored -> same hash
    other = BacktestConfig(**BASE, history_splices={"fund": {**SPLICE["FUND"], "annual_drag": None}})
    assert other.config_hash() not in (with_splice.config_hash(), BacktestConfig(**BASE).config_hash())


@pytest.mark.parametrize("patch, needle", [
    ({"history_splices": {"OTHER": {"proxy": "IDX", "cut_date": "2021-03-01"}}}, "keys must be in assets"),
    ({"history_splices": {"FUND": {"proxy": "FUND", "cut_date": "2021-03-01"}}}, "another listing"),
    ({"history_splices": {"FUND": {"proxy": "IDX", "cut_date": "2021-03-01"},
                          "IDX": {"proxy": "X", "cut_date": "2021-03-01"}}}, "itself spliced"),
    ({"history_splices": {"FUND": {"proxy": "IDX", "cut_date": "2022-03-01"}}}, "after end_date"),
    ({"history_splices": {"FUND": {"proxy": "IDX", "cut_date": "2021-03-01", "annual_drag": 0.2}}}, "less than or equal"),
    ({"history_splices": {"FUND": {"proxy": "IDX"}}}, "cut_date"),
    ({"history_splices": {"FUND": {"proxy": "IDX", "cut_date": "2021-03-01", "extra": 1}}}, "extra"),
    ({"history_splices": {"FUND": {"proxy": "IDX", "cut_date": "2021-03-01"}}, "frequency": "1w"}, "daily"),
    ({"history_splices": {"FUND": {"proxy": "IDX", "cut_date": "2021-03-01"}}, "portfolio": {"method": "equal_weight"},
      "universe": {"type": "static"}}, "universe"),
])
def test_splice_validation(patch, needle):
    with pytest.raises(PydanticValidationError) as exc:
        BacktestConfig(**{**BASE, **patch})
    assert needle in str(exc.value), str(exc.value)


# --- tier and comparison ----------------------------------------------------------------------------------------------

def test_tier_counts_the_proxy_provider_and_labels_synthetic_and_spliced_only_when_present():
    plain = {"symbol": "FUND", "provider": "csv"}
    spliced = {**plain, "history_splice": {"proxy_provider": "yahoo", "proxy_bars_used": 10}}
    assert bar_providers(spliced) == ["csv", "yahoo"] and bar_providers(plain) == ["csv"]
    assert bar_providers({**plain, "history_splice": {"proxy_provider": "yahoo", "proxy_bars_used": 0}}) == ["csv"]
    t0 = data_tier([plain], labels=True)
    assert "synthetic_symbols" not in t0 and "spliced_symbols" not in t0
    recs = [spliced, {"symbol": "CDB", "provider": "model", "synthetic": {"kind": "synthetic_accrual"}}]
    refs = [{"type": "asset", "symbol": "CDI3", "provider": "model", "synthetic": {"kind": "synthetic_accrual"}}]
    t1 = data_tier(recs, refs, labels=True)
    assert t1["spliced_symbols"] == ["FUND"] and t1["synthetic_symbols"] == ["CDB", "benchmark:CDI3"]
    assert t1["tier"] == "exploratory" and "yahoo" in t1["exploratory_providers"]       # the proxy's licence counts
    assert {k: v for k, v in t1.items() if k not in ("spliced_symbols", "synthetic_symbols")}.keys() == t0.keys()
    # audit HIGH-1: every other consumer (factor study result, paper tier event, derived tier) gets the record of before
    plain_tier = data_tier(recs, refs)
    assert "synthetic_symbols" not in plain_tier and "spliced_symbols" not in plain_tier
    assert plain_tier == {k: v for k, v in t1.items() if k not in ("spliced_symbols", "synthetic_symbols")}


def test_synthetic_benchmark_is_not_kept_by_study_cells_but_the_splice_warning_is():
    """Audit HIGH-1: a sensitivity cell keeps DATA_WARNING_CODES; an older study with a synthetic benchmark must replay with
    identical results, so ``synthetic_benchmark`` is not one of them (like ``synthetic_fixed_income``)."""
    from lmf_quant.data.data_tier import DATA_WARNING_CODES

    assert "synthetic_benchmark" not in DATA_WARNING_CODES and "synthetic_fixed_income" not in DATA_WARNING_CODES
    assert "history_splice" in DATA_WARNING_CODES


def _record(i, splices=None):
    cfg = BacktestConfig(**BASE, **({"history_splices": splices} if splices else {})).model_dump(mode="json")
    return RunRecord(f"bt{i}", cfg, {}, "h", "0.16.2")


def test_comparison_payload_is_unchanged_without_splices_and_carries_a_caveat_with_them():
    plain = comparability([_record(1), _record(2)])
    assert [d["key"] for d in plain["dimensions"]] == list(DIMENSION_KEYS) and "history_splice" not in plain["caveats"]
    both = comparability([_record(1, SPLICE), _record(2, SPLICE)])
    dim = both["dimensions"][-1]
    assert dim["key"] == "history_splice" and dim["effect"] == "caveat" and dim["status"] == "equal"
    assert "history_splice" in both["caveats"] and both["verdict"] != "comparable"
    assert dim["values"][0] == {"FUND": {"proxy": "IDX2", "cut_date": "2021-03-01", "annual_drag": 0.005}}
    mixed = comparability([_record(1), _record(2, SPLICE)])
    assert mixed["dimensions"][-1]["status"] == "different" and "other_config" in mixed["blocking"]
    assert mixed["dimensions"][-1]["values"][0] is None
