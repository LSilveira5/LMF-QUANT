"""B4.1.1 plumbing (D3, review H8): raw panels through a REAL BacktestRunner on the OHLCV world served by a provider
(EQ_A raw with a split and a dividend -> the production price adjustment; EQ_B with NaN bars; EQ_C with a zero-volume bar;
CRY 24/7 -> a mixed-calendar union index). SYNTHETIC prices.

* a RawPanelStrategy gets RawMarketData: raw = the runner's own adjusted frames, unfilled, present = the listing's rows;
  MarketData (filled) is exactly what any strategy gets;
* every other strategy gets the plain MarketData, built exactly as before (attach is never called for it);
* snapshot replay rebuilds identical panels and identical results; truncation invariance; sensitivity (serial) and the
  per-cell function of the parallel path; paper trading (same prepare) reconciles with the backtest."""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.enums import AssetClass, Frequency
from lmf_quant.data.providers.base import DataProvider, ProviderCapabilities
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.schema import BAR_COLUMNS
from lmf_quant.data.service import MarketDataService
from lmf_quant.database.models import Asset
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.strategies import registry
from lmf_quant.strategies.base import MarketData
from lmf_quant.strategies.indicators.panels import FIELDS
from lmf_quant.strategies.indicators.raw_strategy import RawMarketData
from tests import ohlcv_world as ow
from tests.raw_panels_world import FLAG_CODE, RAW_CODE, FlagOnly, RawOwnBars

pytestmark = pytest.mark.integration

START, END, TODAY = date(2020, 3, 2), date(2021, 2, 19), date(2021, 6, 1)
SYMBOLS = ("EQ_A", "EQ_B", "EQ_C", "CRY")


class OhlcvWorld(DataProvider):
    code, name = "ohlcvworld", "OHLCV world (synthetic)"

    @property
    def capabilities(self):
        return ProviderCapabilities(native_frequencies={Frequency.D1: None})

    def fetch_bars(self, provider_symbol, frequency, start, end):
        f = ow.world()[provider_symbol].copy()
        f["adj_close"] = np.nan
        f = f[BAR_COLUMNS]
        f.index = f.index.rename("ts")
        return f[(f.index >= pd.Timestamp(start, tz="UTC")) & (f.index <= pd.Timestamp(end, tz="UTC"))]


@pytest.fixture
def world(db_session, monkeypatch):
    s = db_session
    prov = ProviderRow(code="ohlcvworld", name="OHLCV world")
    s.add(prov)
    s.flush()
    for sym in SYMBOLS:
        crypto = sym == "CRY"
        s.add(Asset(symbol=sym, asset_class=(AssetClass.CRYPTO if crypto else AssetClass.EQUITY).value, currency="USD",
                    exchange="BINANCE" if crypto else "XNYS", provider_id=prov.id, provider_symbol=sym))
    s.flush()
    monkeypatch.setitem(registry._REGISTRY, RAW_CODE, RawOwnBars)
    monkeypatch.setitem(registry._REGISTRY, FLAG_CODE, FlagOnly)
    reg = ProviderRegistry([OhlcvWorld()])
    return SimpleNamespace(s=s, registry=reg, svc=MarketDataService(s, reg, today=TODAY))


def cfg(strategy=RAW_CODE, params=None, **kw):
    base = dict(assets=list(SYMBOLS), strategy=strategy, parameters=params or {"fast": 3, "slow": 8},
                start_date=START, end_date=END, initial_capital=1_000_000, commission=0.001, slippage=0.0005,
                currency="USD", risk_free=0.0, fractional_shares=True)
    if strategy != RAW_CODE:
        base["parameters"] = params or {}
    return BacktestConfig(**{**base, **kw})


def frames_of(runner, p) -> dict[str, pd.DataFrame]:
    """The frames the runner forward-fills for MarketData (its rules_v8 signal basis where it applies)."""
    return {s: runner._br_signal.get(s, b) for s, b in p.adjusted.items()}


def assert_same_panels(a, b):
    for f in FIELDS:
        pd.testing.assert_frame_equal(a.field(f), b.field(f), check_exact=True)
    pd.testing.assert_frame_equal(a.present, b.present, check_exact=True)


def test_a_raw_strategy_gets_the_runners_frames_unfilled(world):
    runner = BacktestRunner(world.s, world.svc)
    p = runner.prepare(cfg(), False, [])
    assert type(p.md) is RawMarketData
    frames = frames_of(runner, p)
    raw, idx = p.md.raw, p.full_index
    assert raw.index.equals(idx) and p.md.index.equals(idx) and list(raw.columns) == list(SYMBOLS)
    # MarketData is the forward-filled view of the same frames, exactly as for every strategy
    for s, f in frames.items():
        pd.testing.assert_frame_equal(p.md.bars[s], f.reindex(idx).ffill(), check_exact=True)
        own = idx.isin(f.index)
        np.testing.assert_array_equal(raw.present[s].to_numpy(), own)
        for fld in FIELDS:
            np.testing.assert_array_equal(raw.field(fld)[s][own].to_numpy(), f[fld].to_numpy(dtype="float64"))
            assert raw.field(fld)[s][~own].isna().all()
    # the production adjustment of EQ_A (split + dividend) is the basis: same values as the adjusted frame, not the raw
    # provider bars
    served = ow.world()["EQ_A"]["close"]
    common = served.index.intersection(raw.index[raw.present["EQ_A"]])
    early = common[common < served.index[ow.DIVIDEND_BAR]]
    assert (raw.close.loc[early, "EQ_A"] != served.loc[early]).all()
    # mixed calendars: weekend labels exist (CRY), the exchange listings are not present there, MarketData carries them
    weekend = idx[idx.dayofweek >= 5]
    assert len(weekend) > 50
    for s in ("EQ_A", "EQ_B", "EQ_C"):
        assert not raw.present.loc[weekend, s].any() and raw.close.loc[weekend, s].isna().all()
        later = weekend[weekend > frames[s].index[0]]          # before its first bar there is nothing to carry
        assert len(later) > 50 and p.md.close.loc[later, s].notna().all()
        assert raw.volume.loc[weekend, s].isna().all() and p.md.bars[s]["volume"].loc[later].notna().all()
    assert raw.present.loc[weekend, "CRY"].all()
    # the exchange closure of the world: no EQ bar, CRY trades
    closure = idx[(idx >= ow.CLOSURE[0]) & (idx <= ow.CLOSURE[1])]
    assert len(closure) and not raw.present.loc[closure, "EQ_A"].any() and raw.present.loc[closure, "CRY"].all()
    # the signals are computed from those panels
    pd.testing.assert_frame_equal(p.signals, RawOwnBars({"fast": 3, "slow": 8}).generate_signals(p.md),
                                  check_exact=True)


def test_a_bar_the_data_layer_does_not_serve_is_not_present_and_never_filled(world):
    """EQ_B's provider bars with NaN OHLCV are not served as rows (the data layer drops them): on those XNYS session days
    the listing has no row, so it is not present (skipped by the indicators, as a non-session) and NaN - while CRY and
    the other equities have a bar there and MarketData carries EQ_B's last close."""
    runner = BacktestRunner(world.s, world.svc)
    p = runner.prepare(cfg(), False, [])
    f = frames_of(runner, p)["EQ_B"]
    holes = ow.business_index()[list(ow.NAN_BARS)]
    assert not holes.isin(f.index).any() and holes.isin(p.full_index).all()
    raw = p.md.raw
    assert not raw.present.loc[holes, "EQ_B"].any() and raw.close.loc[holes, "EQ_B"].isna().all()
    assert raw.present.loc[holes, "EQ_A"].all()
    assert p.md.close.loc[holes, "EQ_B"].notna().all()


def test_a_listings_panel_does_not_depend_on_the_other_listings(world):
    """present = the listing's own rows, so its compressed column (its own bars) is the same alone or in a mixed
    portfolio: an indicator of EQ_B never depends on which other assets are in the run."""
    mixed = BacktestRunner(world.s, world.svc).prepare(cfg(), False, [])
    alone = BacktestRunner(world.s, world.svc).prepare(cfg(assets=["EQ_B"]), False, [])
    a, m = alone.md.raw, mixed.md.raw
    assert a.present["EQ_B"].all()
    for fld in FIELDS:
        own = m.field(fld)["EQ_B"][m.present["EQ_B"]]
        pd.testing.assert_series_equal(own, a.field(fld)["EQ_B"].loc[own.index[0]:], check_exact=True,
                                       check_freq=False)
    pd.testing.assert_series_equal(mixed.signals["EQ_B"][m.present["EQ_B"]], alone.signals["EQ_B"].loc[
        m.present.index[m.present["EQ_B"]][0]:], check_exact=True, check_freq=False)


def test_every_other_strategy_gets_the_plain_market_data_as_before(world, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("attach called for a strategy that is not a RawPanelStrategy")

    monkeypatch.setattr(RawMarketData, "attach", classmethod(boom))
    for code in ("BUY_AND_HOLD", "SMA_CROSSOVER", "MOMENTUM", "BREAKOUT"):
        runner = BacktestRunner(world.s, world.svc)
        p = runner.prepare(cfg(code), False, [])
        assert type(p.md) is MarketData, code
        for s, f in frames_of(runner, p).items():
            pd.testing.assert_frame_equal(p.md.bars[s], f.reindex(p.full_index).ffill(), check_exact=True)
        expected = MarketData({s: f.reindex(p.full_index).ffill() for s, f in frames_of(runner, p).items()}, p.ppy)
        pd.testing.assert_frame_equal(p.signals, p.strategy.generate_signals(expected), check_exact=True)
    # a strategy that only declares a flag (not a RawPanelStrategy) is not given raw panels either
    FlagOnly.seen.clear()
    BacktestRunner(world.s, world.svc).prepare(cfg(FLAG_CODE), False, [])
    assert FlagOnly.seen == [MarketData]


def test_full_run_snapshot_replay_gives_identical_panels_and_results(world, tmp_path):
    from lmf_quant.data.snapshots import RecordingMarketData, SnapshotData, SnapshotMarketData, write_snapshot

    rec = RecordingMarketData(world.s, world.registry, today=TODAY)
    r1 = BacktestRunner(world.s, rec)
    orig = r1.run(cfg(), persist=False)
    p1 = r1.prepare(cfg(), False, [])
    sid, _, _ = write_snapshot(rec.recording, tmp_path)
    replay_svc = SnapshotMarketData(SnapshotData(tmp_path, sid))
    r2 = BacktestRunner(world.s, replay_svc)
    rep = r2.run(cfg(), persist=False)
    p2 = r2.prepare(cfg(), False, [])
    assert type(p2.md) is RawMarketData
    assert_same_panels(p1.md.raw, p2.md.raw)
    pd.testing.assert_frame_equal(p1.signals, p2.signals, check_exact=True)
    pd.testing.assert_frame_equal(orig.engine.timeseries, rep.engine.timeseries, check_exact=True)
    assert orig.backtest.dataset_hash == rep.backtest.dataset_hash
    assert orig.backtest.config_hash == rep.backtest.config_hash == cfg().config_hash()
    assert len(orig.engine.trades) > 5                                    # it trades


def test_truncation_invariance_through_the_runner(world):
    p = BacktestRunner(world.s, world.svc).prepare(cfg(), False, [])
    strat = p.strategy
    for end in p.full_index[::17]:
        cut = p.md.truncate(end)
        assert type(cut) is RawMarketData and cut.raw.index.equals(cut.index)
        assert_same_panels(cut.raw, p.md.raw.truncate(end))
        pd.testing.assert_frame_equal(strat.generate_signals(cut), p.signals.loc[:end], check_exact=True)


def test_a_shorter_run_sees_a_prefix_of_the_panels(world):
    """The panels of a run ending earlier are the prefix of the longer run's (same frames, nothing from after its end)."""
    long = BacktestRunner(world.s, world.svc).prepare(cfg(), False, [])
    short = BacktestRunner(world.s, world.svc).prepare(cfg(end_date=date(2020, 10, 30)), False, [])
    end = short.full_index[-1]
    assert end <= pd.Timestamp("2020-10-30", tz="UTC")
    assert_same_panels(short.md.raw, long.md.raw.truncate(end))


def test_sensitivity_and_the_parallel_cell_use_the_raw_route(world):
    from lmf_quant.research.cache import CachedMarketData
    from lmf_quant.research.parallel import evaluate
    from lmf_quant.research.sensitivity import run_sensitivity

    res = run_sensitivity(world.s, cfg(), {"fast": [2, 4]}, data=world.svc, workers=1, prior=0)
    cells = res.cells if hasattr(res, "cells") else res["cells"]
    assert len(cells) == 2 and all(c["valid"] for c in cells), cells
    # the function a parallel child runs per cell (research.parallel.run_cell -> evaluate) on its own runner
    child = BacktestRunner(world.s, CachedMarketData(world.svc))
    for c, fast in zip(cells, (2, 4), strict=True):
        cell = evaluate(child, cfg(params={"fast": fast, "slow": 8}))
        assert cell["valid"] and cell["metrics"] == c["metrics"] and cell["config_hash"] == c["config_hash"]
        alone = BacktestRunner(world.s, world.svc).run(cfg(params={"fast": fast, "slow": 8}), persist=False)
        assert cell["dataset_hash"] == alone.backtest.dataset_hash


def test_paper_trading_uses_the_same_raw_route_and_reconciles(world):
    from lmf_quant.services import paper

    pcfg = cfg(price_adjustment="cash_income", end_date=date(2020, 9, 30), assets=["EQ_A", "EQ_C"])
    acct = paper.create_account(world.s, "raw panels", pcfg)
    d = MarketDataService(world.s, world.registry, today=date(2020, 10, 1))
    out = paper.advance(world.s, acct.id, None, d)
    assert out["bars"] > 50
    rec = paper.reconcile(world.s, acct.id, d)
    assert rec["status"] == "ok", rec["checks"]


# --- audit B4.1.1 M2: close-only volume (served as 0, NOT RECORDED) is NaN in the raw panels -------------------------------

from tests.integration.test_europe_rt9 import cw  # noqa: E402,F401  (fixture: NES on XSWX, close-only until 1999-03-31)


def _eu_cfg(**kw):
    return BacktestConfig(**{**dict(assets=["NES"], strategy=RAW_CODE, parameters={"fast": 3, "slow": 8},
                                    start_date=date(1998, 6, 1), end_date=date(1999, 9, 30), initial_capital=1_000_000,
                                    commission=0.001, slippage=0.0005, currency="CHF", risk_free=0.0,
                                    fractional_shares=True, execution="next_close"), **kw})


def test_close_only_volume_is_not_recorded_in_the_raw_panels_by_the_engines_own_rule(cw, monkeypatch):
    from lmf_quant.strategies.indicators.registry import compute
    from lmf_quant.universe.config import UniverseConfig

    monkeypatch.setitem(registry._REGISTRY, RAW_CODE, RawOwnBars)
    runner = BacktestRunner(cw.s, cw.svc)
    cfg = _eu_cfg()
    p = runner.prepare(cfg, False, [])
    idx, raw = p.full_index, p.md.raw
    co = idx[idx.strftime("%Y-%m-%d").isin(p.frames["NES"].attrs["close_only"]["dates"])]
    assert len(co) > 100
    assert raw.present.loc[co, "NES"].all() and raw.volume.loc[co, "NES"].isna().all()     # missing, not zero
    assert (p.md.bars["NES"]["volume"].loc[co] == 0.0).all()                               # MarketData: as served
    real = idx[raw.present["NES"].to_numpy() & ~idx.isin(co)]
    assert len(real) > 50 and (raw.volume.loc[real, "NES"] > 0).all()
    np.testing.assert_array_equal(raw.volume.loc[real, "NES"].to_numpy(),
                                  frames_of(runner, p)["NES"]["volume"].reindex(real).to_numpy())
    # the SAME signal as the engine's: universe_inputs' volume_unknown panel (pinned code) on the same run
    ucfg = UniverseConfig.model_validate({"rebalance": "M", "filters": [
        {"criterion": "adv", "op": ">=", "value": 0.0, "window": 20}]})
    inp = runner.universe_inputs(ucfg, cfg, p.assets, p.frames, p.local, p.adjusted, idx, p.no_data, [])
    np.testing.assert_array_equal(inp.volume_unknown["NES"].to_numpy(),
                                  idx.isin(runner._volume_not_recorded(p.frames, ["NES"])["NES"]))
    np.testing.assert_array_equal(raw.volume["NES"].isna().to_numpy() & raw.present["NES"].to_numpy(),
                                  inp.volume_unknown["NES"].to_numpy())
    # a volume indicator restarts after the stretch instead of averaging zeros
    vs = compute("VOLUME_SMA", raw, {"period": 5})["value"]["NES"]
    assert vs.loc[co].isna().all() and (vs.loc[real[4:]] > 0).all()
    out = runner.run(cfg, persist=False)
    assert "close_only_history" in {w["code"] for w in out.warnings}
