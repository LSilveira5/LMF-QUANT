"""B4.1.1 plumbing (D3, review H8): ``RawMarketData`` / ``RawPanelStrategy`` without the database, on the OHLCV world
(gaps, NaN bars, an exchange closure, a 24/7 listing on a shared index). The runner path is in
tests/integration/test_raw_panels_runner.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lmf_quant.core.errors import ValidationError
from lmf_quant.strategies.base import MarketData
from lmf_quant.strategies.identity import implementation_identity
from lmf_quant.strategies.indicators.panels import FIELDS, RawPanels
from lmf_quant.strategies.indicators.raw_strategy import RawMarketData, RawPanelStrategy
from lmf_quant.strategies.registry import all_strategies
from tests import ohlcv_world as ow
from tests.raw_panels_world import RawOwnBars

pytestmark = pytest.mark.strategy_research


def _frames() -> dict[str, pd.DataFrame]:
    w = ow.world()
    w["EQ_A"] = ow.adjust(w["EQ_A"])
    return {s: w[s] for s in ("EQ_A", "EQ_B", "CRY")}       # two business-day listings (one with NaN bars) + 24/7


def _md(frames, series_source=None) -> MarketData:
    index = None
    for f in frames.values():
        index = f.index if index is None else index.union(f.index)
    return MarketData({s: f.reindex(index).ffill() for s, f in frames.items()}, 365.0, series_source=series_source)


@pytest.fixture(scope="module")
def world():
    frames = _frames()
    md = _md(frames)
    return frames, md, RawMarketData.attach(md, frames)


def test_the_forward_filled_view_is_the_same_objects(world):
    frames, md, rmd = world
    assert isinstance(rmd, MarketData) and type(rmd) is RawMarketData
    assert rmd.bars is md.bars and rmd.periods_per_year == md.periods_per_year
    assert rmd.symbols == md.symbols
    pd.testing.assert_frame_equal(rmd.close, md.close, check_exact=True)


def test_raw_values_are_the_frames_unfilled_and_present_is_the_listings_own_rows(world):
    frames, md, rmd = world
    raw = rmd.raw
    assert raw.index.equals(md.index) and list(raw.columns) == md.symbols
    for s, f in frames.items():
        own = raw.index.isin(f.index)
        np.testing.assert_array_equal(raw.present[s].to_numpy(), own)
        for fld in FIELDS:
            got = raw.field(fld)[s]
            np.testing.assert_array_equal(got[own].to_numpy(), f[fld].to_numpy())      # bit for bit (NaN == NaN)
            assert got[~own].isna().all()
    # the 24/7 listing makes weekends labels of the run: the exchange listings have no bar there (NaN, not present)
    # while the forward-filled view carries their last close
    weekend = raw.index[raw.index.dayofweek >= 5]
    assert len(weekend) > 100
    assert not raw.present.loc[weekend, "EQ_A"].any() and raw.close.loc[weekend, "EQ_A"].isna().all()
    assert md.close.loc[weekend[weekend > pd.Timestamp("2020-02-01", tz="UTC")], "EQ_A"].notna().all()
    # the exchange closure (8 sessions) is not present either; the crypto listing trades through it
    closure = raw.index[(raw.index >= ow.CLOSURE[0]) & (raw.index <= ow.CLOSURE[1])]
    assert not raw.present.loc[closure, "EQ_A"].any() and raw.present.loc[closure, "CRY"].all()
    # a NaN bar of EQ_B is a MISSING bar (a row of its own series): present, NaN
    nan_rows = frames["EQ_B"].index[list(ow.NAN_BARS)]
    assert raw.present.loc[nan_rows, "EQ_B"].all() and raw.close.loc[nan_rows, "EQ_B"].isna().all()
    assert md.close.loc[nan_rows, "EQ_B"].notna().all()                                  # filled in MarketData
    # volume is never filled either (the corruption review H8 is about)
    assert raw.volume.loc[weekend, "EQ_A"].isna().all() and md.bars["EQ_A"]["volume"].loc[weekend[5:]].notna().all()


def test_truncation_cuts_both_views_at_the_same_label(world):
    frames, md, rmd = world
    for end in md.index[[0, 10, 57, 200, 333, -1]]:
        cut = rmd.truncate(end)
        assert type(cut) is RawMarketData
        assert cut.index.equals(md.index[md.index <= end]) and cut.raw.index.equals(cut.index)
        for fld in FIELDS:
            pd.testing.assert_frame_equal(cut.raw.field(fld), rmd.raw.field(fld).loc[:end], check_exact=True)
        pd.testing.assert_frame_equal(cut.raw.present, rmd.raw.present.loc[:end])
        pd.testing.assert_frame_equal(cut.close, md.truncate(end).close, check_exact=True)


def test_the_series_port_stays_private_and_truncated():
    frames = _frames()
    calls = []

    def port(code):
        calls.append(code)
        return pd.Series(np.arange(len(idx), dtype="float64"), index=idx)

    md = _md(frames, port)
    idx = md.index
    rmd = RawMarketData.attach(md, frames)
    with pytest.raises(AttributeError):
        rmd.series_source  # noqa: B018
    pd.testing.assert_series_equal(rmd.series("X"), md.series("X"), check_exact=True)
    end = idx[100]
    assert rmd.truncate(end).series("X").index[-1] == end


def test_panels_that_do_not_match_the_bars_are_refused(world):
    frames, md, rmd = world
    end = md.index[150]
    with pytest.raises(ValueError, match="exactly the index"):     # truncated bars, untruncated panels
        RawMarketData(md.truncate(end).bars, md.periods_per_year, raw=rmd.raw)
    with pytest.raises(ValueError, match="exactly the index"):     # untruncated bars, truncated panels
        RawMarketData(md.bars, md.periods_per_year, raw=rmd.raw.truncate(end))
    with pytest.raises(TypeError):
        RawMarketData(md.bars, md.periods_per_year)
    with pytest.raises(ValueError, match="same order"):
        RawMarketData.attach(md, dict(reversed(list(frames.items()))))
    shifted = {**frames, "EQ_B": frames["EQ_B"].set_axis(frames["EQ_B"].index + pd.Timedelta(hours=1))}
    with pytest.raises(ValueError, match="inside the bars' index"):
        RawMarketData.attach(md, shifted)


def test_a_raw_strategy_refuses_a_forward_filled_market_data(world):
    frames, md, rmd = world
    with pytest.raises(ValidationError, match="forward-filled"):
        RawOwnBars().generate_signals(md)
    assert RawPanelStrategy.raw_panels(rmd) is rmd.raw


def test_a_raw_strategy_is_truncation_invariant_on_every_bar(world):
    frames, md, rmd = world
    strat = RawOwnBars({"fast": 3, "slow": 8})
    full = strat.generate_signals(rmd)
    assert full.abs().sum().sum() > 0 and (full.diff().abs() > 0).sum().sum() > 10      # it trades
    for i in range(0, len(md.index), 7):
        end = md.index[i]
        pd.testing.assert_frame_equal(strat.generate_signals(rmd.truncate(end)), full.loc[:end], check_exact=True)


def test_the_raw_view_changes_what_a_volume_window_sees(world):
    """Same strategy logic on the forward-filled view (as raw) would see repeated weekend/closure bars: the raw route is
    what makes the own-bar windows right. Here: on EQ_A, the own-bar 8-bar average differs from a filled 8-bar average."""
    frames, md, rmd = world
    own = rmd.raw.close["EQ_A"][rmd.raw.present["EQ_A"]].rolling(8).mean().reindex(md.index)
    filled = md.close["EQ_A"].rolling(8).mean()
    both = own.notna() & filled.notna()
    assert (own[both] != filled[both]).mean() > 0.5


def test_identity_raw_strategies_contain_the_route_and_the_nine_do_not():
    comps = {c["component"] for c in implementation_identity(RawOwnBars)["components"]}
    assert "lmf_quant.strategies.indicators.raw_strategy:RawPanelStrategy" in comps
    assert "lmf_quant.strategies.indicators.raw_strategy:RawMarketData" in comps
    assert "lmf_quant.strategies.indicators.panels:RawPanels" in comps
    assert "lmf_quant.strategies.base:MarketData" in comps
    nine = [c for c in all_strategies() if c.code != "RULE_BUILDER"]     # B4.1.3a: the 10th IS a raw-panel strategy
    assert len(nine) == 9
    for cls in nine:
        assert not issubclass(cls, RawPanelStrategy)
        assert not any(".indicators" in c["component"] for c in implementation_identity(cls)["components"]), cls.code


def test_raw_panels_type_is_the_library_one(world):
    assert isinstance(world[2].raw, RawPanels)


# --- audit B4.1.1 M2: a volume that is NOT RECORDED reaches the panels as NaN, never as a zero ------------------------------

def _close_only_frame():
    """What data/calendars.py serves on a CLOSE-ONLY stretch (rules_v6): open/high/low NaN, volume 0 (not recorded)."""
    idx = pd.date_range("2022-01-03", periods=40, freq="B", tz="UTC", name="ts")
    k = np.arange(40, dtype="float64")
    c = 20.0 * (1.0 + 0.01 * np.sin(k)) + 0.05 * k
    f = pd.DataFrame({"open": c * 0.999, "high": c * 1.01, "low": c * 0.99, "close": c,
                      "volume": 1e4 + 500.0 * (k % 7)}, index=idx)
    co = idx[10:20]
    f.loc[co, ["open", "high", "low"]] = np.nan
    f.loc[co, "volume"] = 0.0
    f.attrs["close_only"] = {"bars": 10, "dates": [d.date().isoformat() for d in co]}
    return f, co


def test_not_recorded_volume_is_nan_in_the_panels_and_volume_indicators_restart():
    from lmf_quant.strategies.indicators.registry import compute

    f, co = _close_only_frame()
    md = MarketData({"X": f}, 252.0)
    rmd = RawMarketData.attach(md, {"X": f}, {"X": co})
    raw = rmd.raw
    assert raw.present.loc[co, "X"].all() and raw.volume.loc[co, "X"].isna().all()     # missing bars, not zeros
    rest = f.index.difference(co)
    np.testing.assert_array_equal(raw.volume.loc[rest, "X"].to_numpy(), f.loc[rest, "volume"].to_numpy())
    assert (rmd.bars["X"]["volume"].loc[co] == 0.0).all()                               # MarketData keeps what was served
    after = f.index[20:]
    vsma = compute("VOLUME_SMA", raw, {"period": 5})["value"]["X"]
    assert vsma.loc[co].isna().all() and vsma.loc[after[:4]].isna().all() and vsma.loc[after[4:]].notna().all()
    assert vsma.loc[after[4]] == pytest.approx(f.loc[after[:5], "volume"].mean(), rel=1e-12)    # restarted after the stretch
    rvol = compute("RELATIVE_VOLUME", raw, {"period": 5})["value"]["X"]
    assert rvol.loc[co].isna().all() and rvol.loc[after[:4]].isna().all()
    obv = compute("OBV", raw)["value"]["X"]
    assert obv.loc[co].isna().all()                                                    # not flat while the close moves
    assert obv.loc[f.index[1:10]].notna().all() and obv.loc[after[1:]].notna().all()   # before: a level; after: again
    # consistent with the price indicators that read high/low on the same bars
    assert compute("ATR", raw, {"period": 3})["value"]["X"].loc[co].isna().all()


def test_without_the_not_recorded_mask_the_zero_would_be_read_as_no_trading():
    """The audit repro, inverted: the mask is what turns the served 0 into a missing value."""
    from lmf_quant.strategies.indicators.registry import compute

    f, co = _close_only_frame()
    raw = RawMarketData.attach(MarketData({"X": f}, 252.0), {"X": f}).raw
    assert (raw.volume.loc[co, "X"] == 0.0).all()
    assert (compute("VOLUME_SMA", raw, {"period": 5})["value"]["X"].loc[co[4:]] == 0.0).all()


def test_the_not_recorded_mask_must_name_symbols_of_the_bars():
    f, co = _close_only_frame()
    with pytest.raises(ValueError, match="volume_unknown"):
        RawMarketData.attach(MarketData({"X": f}, 252.0), {"X": f}, {"Y": co})
    # labels outside the listing's own rows change nothing (they are NaN anyway)
    rmd = RawMarketData.attach(MarketData({"X": f}, 252.0), {"X": f}, {"X": pd.DatetimeIndex([], tz="UTC")})
    assert (rmd.raw.volume.loc[co, "X"] == 0.0).all()
